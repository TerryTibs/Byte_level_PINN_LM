"""
RawResonantPINNLM  Experimental Wave-to-PINN Implementation
=============================================================

Full, non-simplified implementation of (LM23 - Direct Cymatic-Wave -> PINN Coupling):
  1. Causal forced nonlinear oscillator head (sparse operator dictionary, byte and optional wave forcing)
  2. Hierarchical multi-scale resonant fields with cross-scale energy coupling
  3. Content-dependent adaptive physics (shared low-rank γ, ω, φ, regime gating)
  4. 1-step causal symplectic-Euler rollout consistency (multi-step term disabled)
  5. Sampled unforced energy-increase regularisation (not a global passivity guarantee)
  6. Quantum-inspired phase-space norm + Pearson corr² mode decorrelation
  7. Closed-loop [u_t, v_t*dt, surprise_t, hat_u_{t+1}] feedback into lm_head
  8. Exact O(1)-state IIR updates per resonant block, parallel prefill, and self-tests
     (causality, conv/FFT/scan equivalence, recurrent equivalence, synthetic Duffing identification)

The implementation retains the original model components and checkpoint parameter names;
experimental regularisers and system-identification tests are explicitly documented.
"""

import argparse
import hashlib
import math
import os
import re
import shutil
import subprocess
import sys
import time
from contextlib import nullcontext
from typing import Dict, List, Optional, Tuple

os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")


def _ensure_windows_msvc_env() -> None:
    skip_flags = {
        "--no-compile-scan", "--no-adaptive", "--sample-only",
        "--help", "-h", "--test-conv", "--test-pinn",
        "--test-causality", "--test-recurrent",
    }
    if os.name != "nt" or any(f in sys.argv for f in skip_flags) or shutil.which("cl") is not None:
        return
    candidates = [
        r"C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat",
        r"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat",
        r"C:\Program Files\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat",
        r"C:\Program Files\Microsoft Visual Studio\2022\Enterprise\VC\Auxiliary\Build\vcvars64.bat",
    ]
    vcvars = next((p for p in candidates if os.path.isfile(p)), None)
    if vcvars is None:
        return
    try:
        proc = subprocess.run(
            ["cmd.exe", "/d", "/s", "/c", f'call "{vcvars}" >nul && set'],
            capture_output=True,
            text=True,
            errors="replace",
            check=True,
        )
        for line in proc.stdout.splitlines():
            if "=" in line:
                k, v = line.split("=", 1)
                if k and not k.startswith("=") and k.upper() != "PROMPT":
                    os.environ[k] = v
    except Exception:
        pass


_ensure_windows_msvc_env()

import torch
import torch.nn as nn
import torch.nn.functional as F


DEFAULT_CORPUS = (
    "d^2x/dt^2 + 2*zeta*omega_0*dx/dt + omega_0^2*x = f(t). "
    "Resonance occurs when driving frequency approaches natural frequency omega_0 "
    "under low damping zeta. "
    "At position t, the damped oscillator balances inertia, damping resistance, "
    "restoring force, and external forcing. "
    "Raw bytes carry characters directly without subword vocabulary lookup. "
    "Causality requires that state at index t depends only on indices <= t. "
    "Hierarchical fields couple fast local motifs to slow semantic oscillators. "
    "Learned dynamics discover governing residuals that aid next-byte prediction. "
    "Content-dependent modulation lets the current context select underdamped or "
    "overdamped regimes and shift natural frequencies on the fly. "
    "Thermodynamic dissipation penalises non-physical energy increases while "
    "quantum-inspired terms keep latent trajectory norms and phase increments regular. "
) * 32


# ---------------------------------------------------------------------------
# Device & numeric helpers
# ---------------------------------------------------------------------------

def select_device(requested: str = "auto") -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _next_pow2(n: int) -> int:
    if n <= 1:
        return 1
    return 1 << (n - 1).bit_length()


def _sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps" and hasattr(torch.mps, "synchronize"):
        torch.mps.synchronize()


def _disable_autocast(device: torch.device):
    if device.type in ("cuda", "cpu"):
        return torch.amp.autocast(device_type=device.type, enabled=False)
    return nullcontext()


def _radix2_pow2_complex(
    A: torch.Tensor,
    B_seq: torch.Tensor,
    s0: Optional[torch.Tensor],
    base: int = 4,
) -> torch.Tensor:
    L = A.shape[-1]
    if L <= base:
        if L == 1:
            return A * s0.unsqueeze(-1) + B_seq if s0 is not None else B_seq
        s = A[:, :, 0] * s0 + B_seq[:, :, 0] if s0 is not None else B_seq[:, :, 0]
        outs = [s]
        for t in range(1, L):
            s = A[:, :, t] * s + B_seq[:, :, t]
            outs.append(s)
        return torch.stack(outs, dim=-1)
    A_even, A_odd = A[..., 0::2], A[..., 1::2]
    B_even, B_odd = B_seq[..., 0::2], B_seq[..., 1::2]
    s_odd = _radix2_pow2_complex(
        A_odd * A_even, A_odd * B_even + B_odd, s0, base=base
    )
    if s0 is None:
        s_prev = torch.cat([torch.zeros_like(s_odd[..., :1]), s_odd[..., :-1]], dim=-1)
    else:
        s_prev = torch.cat([s0.unsqueeze(-1), s_odd[..., :-1]], dim=-1)
    s_even = A_even * s_prev + B_even
    return torch.stack([s_even, s_odd], dim=-1).flatten(-2)


def _radix2_pow2_real(
    ar: torch.Tensor,
    ai: torch.Tensor,
    br: torch.Tensor,
    bi: torch.Tensor,
    sr0: Optional[torch.Tensor],
    si0: Optional[torch.Tensor],
    base: int = 4,
) -> Tuple[torch.Tensor, torch.Tensor]:
    L = ar.shape[-1]
    if L <= base:
        if L == 1:
            if sr0 is None:
                return br, bi
            assert si0 is not None
            sr = ar * sr0.unsqueeze(-1) - ai * si0.unsqueeze(-1) + br
            si = ar * si0.unsqueeze(-1) + ai * sr0.unsqueeze(-1) + bi
            return sr, si
        if sr0 is None:
            sr, si = br[:, :, 0], bi[:, :, 0]
        else:
            assert si0 is not None
            a0r, a0i = ar[:, :, 0], ai[:, :, 0]
            sr = a0r * sr0 - a0i * si0 + br[:, :, 0]
            si = a0r * si0 + a0i * sr0 + bi[:, :, 0]
        outr, outi = [sr], [si]
        for t in range(1, L):
            art, ait = ar[:, :, t], ai[:, :, t]
            nsr = art * sr - ait * si + br[:, :, t]
            nsi = art * si + ait * sr + bi[:, :, t]
            sr, si = nsr, nsi
            outr.append(sr)
            outi.append(si)
        return torch.stack(outr, dim=-1), torch.stack(outi, dim=-1)

    ar_e, ar_o = ar[..., 0::2], ar[..., 1::2]
    ai_e, ai_o = ai[..., 0::2], ai[..., 1::2]
    br_e, br_o = br[..., 0::2], br[..., 1::2]
    bi_e, bi_o = bi[..., 0::2], bi[..., 1::2]

    ar_red = ar_o * ar_e - ai_o * ai_e
    ai_red = ar_o * ai_e + ai_o * ar_e
    br_red = ar_o * br_e - ai_o * bi_e + br_o
    bi_red = ar_o * bi_e + ai_o * br_e + bi_o

    sr_o, si_o = _radix2_pow2_real(ar_red, ai_red, br_red, bi_red, sr0, si0, base=base)
    if sr0 is None:
        sr_p = torch.cat([torch.zeros_like(sr_o[..., :1]), sr_o[..., :-1]], dim=-1)
        si_p = torch.cat([torch.zeros_like(si_o[..., :1]), si_o[..., :-1]], dim=-1)
    else:
        assert si0 is not None
        sr_p = torch.cat([sr0.unsqueeze(-1), sr_o[..., :-1]], dim=-1)
        si_p = torch.cat([si0.unsqueeze(-1), si_o[..., :-1]], dim=-1)
    sr_e = ar_e * sr_p - ai_e * si_p + br_e
    si_e = ar_e * si_p + ai_e * sr_p + bi_e
    return (
        torch.stack([sr_e, sr_o], dim=-1).flatten(-2),
        torch.stack([si_e, si_o], dim=-1).flatten(-2),
    )


def _fused_scan_real_no_state(
    gamma: torch.Tensor,
    omega: torch.Tensor,
    phase: torch.Tensor,
    u_f: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    decay = torch.exp(-gamma)
    ar = decay * torch.cos(omega)
    ai = decay * torch.sin(omega)
    bi = torch.zeros_like(u_f)
    sr, si = _radix2_pow2_real(ar, ai, u_f, bi, None, None, base=4)
    y = torch.cos(phase) * sr - torch.sin(phase) * si
    return y, sr[:, :, -1], si[:, :, -1]

def _fused_scan_complex_no_state(
    gamma: torch.Tensor,
    omega: torch.Tensor,
    br: torch.Tensor,
    bi: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    decay = torch.exp(-gamma)
    ar = decay * torch.cos(omega)
    ai = decay * torch.sin(omega)
    return _radix2_pow2_real(ar, ai, br, bi, None, None, base=4)


_COMPILED_FUSED_SCAN = None
_COMPILED_FUSED_COMPLEX_SCAN = None
_COMPILE_SCAN_FAILED = False


def _get_compiled_fused_scan():
    global _COMPILED_FUSED_SCAN
    if _COMPILED_FUSED_SCAN is None:
        _COMPILED_FUSED_SCAN = torch.compile(_fused_scan_real_no_state)
    return _COMPILED_FUSED_SCAN


def _get_compiled_fused_complex_scan():
    global _COMPILED_FUSED_COMPLEX_SCAN
    if _COMPILED_FUSED_COMPLEX_SCAN is None:
        _COMPILED_FUSED_COMPLEX_SCAN = torch.compile(_fused_scan_complex_no_state)
    return _COMPILED_FUSED_COMPLEX_SCAN


def _strict_fp32(fn):
    def wrapper(*args, **kwargs):
        prev_matmul = torch.get_float32_matmul_precision()
        prev_cudnn = (
            torch.backends.cudnn.allow_tf32 if torch.cuda.is_available() else None
        )
        try:
            torch.set_float32_matmul_precision("highest")
            if prev_cudnn is not None:
                torch.backends.cudnn.allow_tf32 = False
            return fn(*args, **kwargs)
        finally:
            torch.set_float32_matmul_precision(prev_matmul)
            if prev_cudnn is not None:
                torch.backends.cudnn.allow_tf32 = prev_cudnn

    return wrapper


class TeeLogger:
    """Mirrors stdout/stderr writes in real time to a UTF-8 log file."""

    def __init__(self, stream, log_file):
        self.stream = stream
        self.log_file = log_file

    def write(self, message: str) -> int:
        written = self.stream.write(message)
        self.stream.flush()
        self.log_file.write(message)
        self.log_file.flush()
        return written if written is not None else len(message)

    def flush(self) -> None:
        self.stream.flush()
        self.log_file.flush()

    def isatty(self) -> bool:
        return bool(getattr(self.stream, "isatty", lambda: False)())

    def __getattr__(self, name: str):
        return getattr(self.stream, name)


def resolve_log_path(log_arg: str) -> str:
    if not log_arg:
        return ""
    if log_arg == "auto":
        if "__file__" in globals():
            return os.path.splitext(os.path.abspath(__file__))[0] + ".txt"
        return "run_log.txt"
    return log_arg


# ---------------------------------------------------------------------------
# Modern block primitives (RMSNorm + fused SwiGLU)
# ---------------------------------------------------------------------------

class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (y * self.weight.float()).to(dtype=x.dtype)


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, hidden_dim: int, dropout: float = 0.0):
        super().__init__()
        self.w_gate_up = nn.Linear(d_model, 2 * hidden_dim, bias=False)
        self.drop = nn.Dropout(dropout)
        self.w_down = nn.Linear(hidden_dim, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g, u = self.w_gate_up(x).chunk(2, dim=-1)
        return self.w_down(self.drop(F.silu(g) * u))


# ---------------------------------------------------------------------------
# Causal Byte Stem (single-scale k=4 or multi-scale k=(2,4,8))
# ---------------------------------------------------------------------------

class CausalByteStem(nn.Module):
    """
    Lightweight causal 1D convolution over raw byte embeddings so adjacent bytes
    form local character/symbol motifs before oscillatory sequence mixing.
    Supports parallel forward, chunked prefill with state, and exact O(1) step.
    """

    def __init__(self, d_model: int, kernel_size: int = 4, multiscale: bool = False):
        super().__init__()
        self.d_model = d_model
        self.kernel_size = kernel_size
        self.multiscale = bool(multiscale)
        if self.multiscale:
            self.kernel_sizes = (2, 4, 8)
            self.convs = nn.ModuleList([
                nn.Conv1d(
                    in_channels=d_model,
                    out_channels=d_model,
                    kernel_size=k,
                    groups=d_model,
                    bias=True,
                )
                for k in self.kernel_sizes
            ])
            self.conv = None
        else:
            self.kernel_sizes = (kernel_size,)
            self.convs = None
            self.conv = nn.Conv1d(
                in_channels=d_model,
                out_channels=d_model,
                kernel_size=kernel_size,
                groups=d_model,
                bias=True,
            )
        self.proj = nn.Linear(d_model, d_model)

    def init_state(
        self, batch_size: int, device: torch.device, dtype: torch.dtype
    ):
        if self.multiscale:
            return tuple(
                torch.zeros(batch_size, self.d_model, k - 1, device=device, dtype=dtype)
                for k in self.kernel_sizes
            )
        if self.kernel_size <= 1:
            return None
        return torch.zeros(
            batch_size, self.d_model, self.kernel_size - 1, device=device, dtype=dtype
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, D)
        if x.shape[1] == 0:
            return x
        if self.multiscale and self.convs is not None:
            x_bd_t = x.transpose(1, 2)
            h_sum = sum(
                c(F.pad(x_bd_t, (k - 1, 0)))
                for k, c in zip(self.kernel_sizes, self.convs)
            )
            h = (h_sum / float(len(self.convs))).transpose(1, 2)
            return x + self.proj(F.gelu(h))
        if self.kernel_size <= 1:
            return x
        h = x.transpose(1, 2)  # (B, D, T)
        h = F.pad(h, (self.kernel_size - 1, 0))
        h = self.conv(h).transpose(1, 2)  # (B, T, D)
        return x + self.proj(F.gelu(h))

    def forward_with_state(self, x: torch.Tensor, state=None):
        # x: (B, T, D)
        B, T, _ = x.shape
        if self.multiscale and self.convs is not None:
            if state is None:
                state = self.init_state(B, x.device, x.dtype)
            if T == 0:
                return x, state
            x_bd_t = x.transpose(1, 2)
            next_states = []
            h_sum = None
            for k, c, st in zip(self.kernel_sizes, self.convs, state):
                combined = torch.cat([st, x_bd_t], dim=-1)
                next_states.append(combined[:, :, -(k - 1):].contiguous())
                out = c(combined)
                h_sum = out if h_sum is None else (h_sum + out)
            h = (h_sum / float(len(self.convs))).transpose(1, 2)
            return x + self.proj(F.gelu(h)), tuple(next_states)
        if self.kernel_size <= 1:
            return x, None
        if state is None:
            state = self.init_state(B, x.device, x.dtype)
        if T == 0:
            return x, state
        x_bd_t = x.transpose(1, 2)  # (B, D, T)
        combined = torch.cat([state, x_bd_t], dim=-1)  # (B, D, K-1+T)
        next_state = combined[:, :, -(self.kernel_size - 1):].contiguous()
        h = self.conv(combined).transpose(1, 2)  # (B, T, D)
        return x + self.proj(F.gelu(h)), next_state

    def step(self, x_t: torch.Tensor, state=None):
        # x_t: (B, D)
        B, _ = x_t.shape
        if self.multiscale and self.convs is not None:
            if state is None:
                state = self.init_state(B, x_t.device, x_t.dtype)
            next_states = []
            h_sum = None
            for c, st in zip(self.convs, state):
                window = torch.cat([st, x_t.unsqueeze(-1)], dim=-1)
                next_states.append(window[:, :, 1:].contiguous())
                w = c.weight.squeeze(1).unsqueeze(0)
                co = (window * w).sum(dim=-1)
                if c.bias is not None:
                    co = co + c.bias.unsqueeze(0)
                h_sum = co if h_sum is None else (h_sum + co)
            h = h_sum / float(len(self.convs))
            return x_t + self.proj(F.gelu(h)), tuple(next_states)
        if self.kernel_size <= 1:
            return x_t, None
        if state is None:
            state = self.init_state(B, x_t.device, x_t.dtype)
        window = torch.cat([state, x_t.unsqueeze(-1)], dim=-1)  # (B, D, K)
        next_state = window[:, :, 1:].contiguous()  # (B, D, K-1)
        weight = self.conv.weight.squeeze(1).unsqueeze(0)  # (1, D, K)
        conv_out = (window * weight).sum(dim=-1)  # (B, D)
        if self.conv.bias is not None:
            conv_out = conv_out + self.conv.bias.unsqueeze(0)
        return x_t + self.proj(F.gelu(conv_out)), next_state


# ---------------------------------------------------------------------------
# Content-Dependent Adaptive Physics Controller (full)
# ---------------------------------------------------------------------------

class AdaptivePhysicsController(nn.Module):
    """
    Produces per-token, per-scale shared modulation of damping, frequency, phase,
    and (underdamped, overdamped) regime for the hierarchical resonant mixer.
    """

    def __init__(
        self,
        d_model: int,
        n_scales: int = 3,
        log_gamma_scale: float = 2.0,
        hidden_dim: Optional[int] = None,
    ):
        super().__init__()
        self.n_scales = n_scales
        self.log_gamma_scale = log_gamma_scale
        h_dim = d_model if (hidden_dim is None or hidden_dim <= 0) else int(hidden_dim)
        self.net = nn.Sequential(
            nn.Linear(d_model, h_dim),
            nn.GELU(),
            nn.Linear(h_dim, h_dim),
            nn.GELU(),
            nn.Linear(h_dim, n_scales * 5),
        )
        # 5 numbers per scale: delta_log_gamma, delta_omega, delta_phase,
        # regime_logit_under, regime_logit_over

    def forward(self, h: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        h: (B, T, D) or (B, D)
        returns dict with tensors of shape (B, T, S) or (B, S)
        """
        squeeze = False
        if h.dim() == 2:
            h = h.unsqueeze(1)
            squeeze = True
        raw = self.net(h).float()  # (B, T, S*5) in FP32 for stable physics modulation
        B, T, _ = raw.shape
        raw = raw.view(B, T, self.n_scales, 5)

        mod_tanh = torch.tanh(raw[..., :3])
        delta_log_gamma = mod_tanh[..., 0] * self.log_gamma_scale
        delta_omega = mod_tanh[..., 1] * 0.4
        delta_phase = mod_tanh[..., 2] * (math.pi / 4.0)
        regime_logits = raw[..., 3:5]
        regime = F.softmax(regime_logits, dim=-1)  # (B, T, S, 2)

        out = {
            "delta_log_gamma": delta_log_gamma,
            "delta_omega": delta_omega,
            "delta_phase": delta_phase,
            "regime": regime,
        }
        if squeeze:
            for k in out:
                out[k] = out[k].squeeze(1)
        return out

class HierarchicalCausalResonantMixer(nn.Module):
    """
    Multi-scale bank of damped oscillators.
    Scale 0 = fastest / local, higher indices = slower / longer memory.
    Supports:
      - Static LTI parallel conv1d / alias-free FFT paths
      - Per-token, per-sample content-dependent LTV dynamics (including regime switching)
      - Exact vectorized parallel associative scan for LTV sequences (O(T) work, O(log T) depth)
      - Exact O(1)-per-step 2-state real IIR recurrence without truncation
      - Cross-scale linear mixing of the real state
    """

    def __init__(
        self,
        d_model: int,
        n_scales: int = 3,
        max_kernel_len: Optional[int] = None,
        conv_mode: str = "auto",
        use_short_conv: bool = True,
        short_conv_size: int = 4,
        use_block_coupling: bool = False,
        u1_block_coupling: bool = False,
        compile_scan: bool = False,
    ):
        super().__init__()
        if d_model % n_scales != 0:
            raise ValueError("d_model must be divisible by n_scales")
        if conv_mode not in {"auto", "conv1d", "fft", "scan"}:
            raise ValueError(
                f"Unsupported conv_mode={conv_mode!r}; expected auto, conv1d, fft, or scan."
            )
        self.d_model = d_model
        self.n_scales = n_scales
        self.d_scale = d_model // n_scales
        self.max_kernel_len = (
            max_kernel_len if (max_kernel_len is not None and max_kernel_len > 0) else None
        )
        self.conv_mode = conv_mode
        self.use_short_conv = use_short_conv and short_conv_size > 1
        self.short_conv_size = short_conv_size
        self.use_block_coupling = bool(use_block_coupling) and (n_scales > 1)
        self.u1_block_coupling = bool(u1_block_coupling) and self.use_block_coupling
        self.compile_scan = compile_scan
        self.emit_wave_tap = False
        self._last_wave_tap: Optional[torch.Tensor] = None

        self.in_proj = nn.Linear(d_model, d_model)
        if self.use_short_conv:
            self.short_conv = nn.Conv1d(
                in_channels=d_model,
                out_channels=d_model,
                kernel_size=short_conv_size,
                groups=d_model,
                bias=True,
            )
        else:
            self.short_conv = None
        self.gate_proj = nn.Linear(d_model, d_model)
        # Positive bias (~1.0 -> silu(1.0) ~ 0.73) keeps initial gradient flow healthy across layers
        nn.init.constant_(self.gate_proj.bias, 1.0)
        self.out_proj = nn.Linear(d_model, d_model)

        # Per-scale base parameters
        gamma_init = []
        omega_init = []
        for s in range(n_scales):
            # Slower scales -> smaller gamma (longer memory) and lower frequencies (below Nyquist)
            g = torch.linspace(-4.0 - s * 0.8, 0.2 - s * 0.4, self.d_scale)
            o_low = 0.04 / (1.5 ** s)
            o_high = (0.65 * math.pi) / (1.5 ** s)
            o = torch.exp(
                torch.linspace(math.log(o_low), math.log(o_high), self.d_scale)
            )
            gamma_init.append(g)
            omega_init.append(o)
        self.raw_gamma = nn.Parameter(torch.cat(gamma_init))
        self.omega = nn.Parameter(torch.cat(omega_init))
        self.phase = nn.Parameter(torch.zeros(d_model))

        # Diagonal-biased cross-scale coupling preserves scale specialization at init
        self.cross_scale = nn.Parameter(
            torch.eye(n_scales) * 2.0 + 0.02 * torch.randn(n_scales, n_scales)
        )
        # Per-block step-by-step cross-scale wave coupling (spring Laplacian K + gyroscopic G)
        if self.use_block_coupling:
            self.raw_k_block = nn.Parameter(torch.full((n_scales, n_scales), -2.2))
            self.raw_g_block = nn.Parameter(torch.randn(n_scales, n_scales) * 0.08)
        else:
            self.raw_k_block = None
            self.raw_g_block = None

    def get_physical_params(
        self, modulation: Optional[Dict[str, torch.Tensor]] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Returns (gamma, omega, phase) with shape:
          - (D,) when modulation is None or 1D (S,)
          - (B, D) when modulation is 2D (B, S) [per-sample step]
          - (B, D, T) when modulation is 3D (B, T, S) [per-sample per-token LTV]
        Never averages across the batch dimension.
        """
        gamma = F.softplus(self.raw_gamma.float()) + 1e-4
        omega = self.omega.float()
        phase = self.phase.float()

        if modulation is None:
            omega = torch.remainder(omega + math.pi, 2.0 * math.pi) - math.pi
            return gamma, omega, phase

        is_log_mod = "delta_log_gamma" in modulation
        dg = (
            modulation["delta_log_gamma"] if is_log_mod else modulation["delta_gamma"]
        ).float()
        do = modulation["delta_omega"].float()
        dp = modulation.get("delta_phase", None)
        regime = modulation.get("regime", None)

        gamma_sd = gamma.view(self.n_scales, self.d_scale)
        omega_sd = omega.view(self.n_scales, self.d_scale)
        phase_sd = phase.view(self.n_scales, self.d_scale)

        if dg.dim() == 3:
            # Broadcast (1, S, d_scale, 1) with (B, S, 1, T) -> (B, D, T) without repeat_interleave
            B, T, _ = dg.shape
            dg_4d = dg.permute(0, 2, 1).unsqueeze(2)
            do_4d = do.permute(0, 2, 1).unsqueeze(2)
            omega_4d = omega_sd.view(1, self.n_scales, self.d_scale, 1) + do_4d
            if dp is not None:
                phase_4d = phase_sd.view(1, self.n_scales, self.d_scale, 1) + dp.float().permute(0, 2, 1).unsqueeze(2)
            else:
                phase_4d = phase_sd.view(1, self.n_scales, self.d_scale, 1).expand(B, self.n_scales, self.d_scale, T)
            if is_log_mod:
                log_shift = dg_4d
                if regime is not None:
                    p_under = regime[..., 0].float().permute(0, 2, 1).unsqueeze(2)
                    p_over = regime[..., 1].float().permute(0, 2, 1).unsqueeze(2)
                    log_shift = log_shift + 0.8 * p_over
                    omega_4d = omega_4d * p_under
                gamma_4d = gamma_sd.view(1, self.n_scales, self.d_scale, 1) * torch.exp(log_shift.clamp(-5.0, 5.0))
            else:
                gamma_4d = gamma_sd.view(1, self.n_scales, self.d_scale, 1) + dg_4d
                if regime is not None:
                    p_under = regime[..., 0].float().permute(0, 2, 1).unsqueeze(2)
                    p_over = regime[..., 1].float().permute(0, 2, 1).unsqueeze(2)
                    gamma_4d = gamma_4d + 0.5 * p_over
                    omega_4d = omega_4d * p_under
            gamma = gamma_4d.reshape(B, self.d_model, T)
            omega = omega_4d.reshape(B, self.d_model, T)
            phase = phase_4d.reshape(B, self.d_model, T)
        elif dg.dim() == 2:
            # Broadcast (1, S, d_scale) with (B, S, 1) -> (B, D)
            B = dg.shape[0]
            omega_3d = omega_sd.view(1, self.n_scales, self.d_scale) + do.unsqueeze(-1)
            if dp is not None:
                phase_3d = phase_sd.view(1, self.n_scales, self.d_scale) + dp.float().unsqueeze(-1)
            else:
                phase_3d = phase_sd.view(1, self.n_scales, self.d_scale).expand(B, self.n_scales, self.d_scale)
            if is_log_mod:
                log_shift = dg.unsqueeze(-1)
                if regime is not None:
                    p_under = regime[..., 0].float().unsqueeze(-1)
                    p_over = regime[..., 1].float().unsqueeze(-1)
                    log_shift = log_shift + 0.8 * p_over
                    omega_3d = omega_3d * p_under
                gamma_3d = gamma_sd.view(1, self.n_scales, self.d_scale) * torch.exp(log_shift.clamp(-5.0, 5.0))
            else:
                gamma_3d = gamma_sd.view(1, self.n_scales, self.d_scale) + dg.unsqueeze(-1)
                if regime is not None:
                    p_under = regime[..., 0].float().unsqueeze(-1)
                    p_over = regime[..., 1].float().unsqueeze(-1)
                    gamma_3d = gamma_3d + 0.5 * p_over
                    omega_3d = omega_3d * p_under
            gamma = gamma_3d.reshape(B, self.d_model)
            omega = omega_3d.reshape(B, self.d_model)
            phase = phase_3d.reshape(B, self.d_model)
        else:
            # Broadcast (S, d_scale) with (S, 1) -> (D,)
            omega_2d = omega_sd + do.unsqueeze(-1)
            phase_2d = phase_sd + dp.float().unsqueeze(-1) if dp is not None else phase_sd
            if is_log_mod:
                log_shift = dg.unsqueeze(-1)
                if regime is not None:
                    p_under = regime[..., 0].float().unsqueeze(-1)
                    p_over = regime[..., 1].float().unsqueeze(-1)
                    log_shift = log_shift + 0.8 * p_over
                    omega_2d = omega_2d * p_under
                gamma_2d = gamma_sd * torch.exp(log_shift.clamp(-5.0, 5.0))
            else:
                gamma_2d = gamma_sd + dg.unsqueeze(-1)
                if regime is not None:
                    p_under = regime[..., 0].float().unsqueeze(-1)
                    p_over = regime[..., 1].float().unsqueeze(-1)
                    gamma_2d = gamma_2d + 0.5 * p_over
                    omega_2d = omega_2d * p_under
            gamma = gamma_2d.reshape(self.d_model)
            omega = omega_2d.reshape(self.d_model)
            phase = phase_2d.reshape(self.d_model)

        gamma = gamma.clamp(min=1e-5)
        # Represent every effective discrete-time angular frequency in the
        # principal Nyquist interval [-pi, pi).  This does not alter the
        # represented sampled sinusoid (frequencies differing by 2*pi are
        # aliases), but prevents diagnostics from reporting an aliased value
        # as a distinct physical frequency.  Keep the trainable parameter
        # `omega` untouched so existing checkpoints remain load-compatible.
        omega = torch.remainder(omega + math.pi, 2.0 * math.pi) - math.pi
        return gamma, omega, phase

    def _transition_coeffs(
        self, modulation: Optional[Dict[str, torch.Tensor]] = None
    ) -> Tuple[
        torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor
    ]:
        gamma, omega, phase = self.get_physical_params(modulation)
        decay = torch.exp(-gamma)
        a = decay * torch.cos(omega)
        b = decay * torch.sin(omega)
        c_r = torch.cos(phase)
        c_i = torch.sin(phase)
        return a, b, c_r, c_i, gamma, omega

    def _init_conv_state(
        self, batch_size: int, device: torch.device, dtype: torch.dtype
    ) -> Optional[torch.Tensor]:
        if not self.use_short_conv:
            return None
        return torch.zeros(
            batch_size, self.d_model, self.short_conv_size - 1, device=device, dtype=dtype
        )

    def _block_coupling_matrices(self) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        if not self.use_block_coupling or self.raw_k_block is None or self.raw_g_block is None:
            return None, None
        S = self.n_scales
        eye = torch.eye(S, device=self.raw_k_block.device, dtype=torch.float32)
        s = (1.0 / S) * torch.sigmoid(self.raw_k_block.float())
        K = 0.5 * (s + s.T) * (1.0 - eye)  # symmetric >= 0, zero diagonal
        g_raw = self.raw_g_block.float()
        G = (1.0 / S) * torch.tanh(g_raw - g_raw.T)  # skew-symmetric, q^T G q == 0
        return K, G

    def _compute_block_wave_force(
        self,
        p1: torch.Tensor,
        q1: torch.Tensor,
        gamma_exp: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Couples the S scale states (p1, q1) via symmetric spring Laplacian K and
        skew-symmetric gyroscopic rotation G in variance-normalized coordinates,
        with smooth saturating wave bound (strictly BIBO stable for all inputs/T).
        p1, q1, gamma_exp: (B, D) or (B, D, T).
        """
        K, G = self._block_coupling_matrices()
        assert K is not None and G is not None
        beta = torch.sqrt((-torch.expm1(-2.0 * gamma_exp)).clamp(min=1e-6))
        p_norm = p1 * beta
        q_norm = q1 * beta
        S = self.n_scales
        if self.u1_block_coupling:
            if p1.dim() == 3:
                B, _, T = p1.shape
                pn = p_norm.view(B, S, self.d_scale, T)
                qn = q_norm.view(B, S, self.d_scale, T)
                deg = K.sum(dim=1).view(1, S, 1, 1)
                lp = torch.einsum("ij,bjdt->bidt", K, pn) - pn * deg
                lq = torch.einsum("ij,bjdt->bidt", K, qn) - qn * deg
                gq = torch.einsum("ij,bjdt->bidt", G, qn)
                gp = torch.einsum("ij,bjdt->bidt", G, pn)
            else:
                B, _ = p1.shape
                pn = p_norm.view(B, S, self.d_scale)
                qn = q_norm.view(B, S, self.d_scale)
                deg = K.sum(dim=1).view(1, S, 1)
                lp = torch.einsum("ij,bjd->bid", K, pn) - pn * deg
                lq = torch.einsum("ij,bjd->bid", K, qn) - qn * deg
                gq = torch.einsum("ij,bjd->bid", G, qn)
                gp = torch.einsum("ij,bjd->bid", G, pn)
            raw_fr = (lp - gq).reshape(p1.shape)
            raw_fi = (lq + gp).reshape(q1.shape)
            mag = torch.sqrt(raw_fr.pow(2) + raw_fi.pow(2) + 1e-12)
            gain = (0.5 * torch.tanh(2.0 * mag) / mag) * beta
            return raw_fr * gain, raw_fi * gain

        if p1.dim() == 3:
            B, _, T = p1.shape
            pn = p_norm.view(B, S, self.d_scale, T)
            qn = q_norm.view(B, S, self.d_scale, T)
            deg = K.sum(dim=1).view(1, S, 1, 1)
            raw_fr = torch.einsum("ij,bjdt->bidt", K, pn) - pn * deg
            raw_fi = torch.einsum("ji,bjdt->bidt", G, qn)
        else:
            B, _ = p1.shape
            pn = p_norm.view(B, S, self.d_scale)
            qn = q_norm.view(B, S, self.d_scale)
            deg = K.sum(dim=1).view(1, S, 1)
            raw_fr = torch.einsum("ij,bjd->bid", K, pn) - pn * deg
            raw_fi = torch.einsum("ji,bjd->bid", G, qn)
        f_r = (0.5 * torch.tanh(2.0 * raw_fr)).reshape(p1.shape)
        f_i = (0.5 * torch.tanh(2.0 * raw_fi)).reshape(q1.shape)
        return f_r, f_i

    def _summarize_wave_tap(
        self,
        p1: torch.Tensor,
        q1: torch.Tensor,
        f_r: torch.Tensor,
        f_i: torch.Tensor,
        wr: torch.Tensor,
        wi: torch.Tensor,
        gamma_exp: torch.Tensor,
    ) -> torch.Tensor:
        """
        Rotation/direction-free physical wave summary per scale:
          [log1p(normalized wave energy), signed instantaneous power flux].
        Returns (B, T, 2*S) for 3D inputs or (B, 2*S) for 2D step inputs.
        """
        beta = torch.sqrt((-torch.expm1(-2.0 * gamma_exp)).clamp(min=1e-6))
        S = self.n_scales
        if p1.dim() == 3:
            B, _, T = p1.shape
            b4 = beta.view(B, S, self.d_scale, T)
            wr4 = wr.view(B, S, self.d_scale, T)
            wi4 = wi.view(B, S, self.d_scale, T)
            p14 = p1.view(B, S, self.d_scale, T)
            q14 = q1.view(B, S, self.d_scale, T)
            fr4 = f_r.view(B, S, self.d_scale, T)
            fi4 = f_i.view(B, S, self.d_scale, T)
            e_wave = torch.log1p((b4.pow(2) * (wr4.pow(2) + wi4.pow(2))).mean(dim=2))
            p_flux = (b4 * (p14 * fr4 + q14 * fi4)).mean(dim=2)
            return torch.cat([e_wave, p_flux], dim=1).transpose(1, 2)
        B, _ = p1.shape
        b3 = beta.view(B, S, self.d_scale)
        wr3 = wr.view(B, S, self.d_scale)
        wi3 = wi.view(B, S, self.d_scale)
        p13 = p1.view(B, S, self.d_scale)
        q13 = q1.view(B, S, self.d_scale)
        fr3 = f_r.view(B, S, self.d_scale)
        fi3 = f_i.view(B, S, self.d_scale)
        e_wave = torch.log1p((b3.pow(2) * (wr3.pow(2) + wi3.pow(2))).mean(dim=2))
        p_flux = (b3 * (p13 * fr3 + q13 * fi3)).mean(dim=2)
        return torch.cat([e_wave, p_flux], dim=1)

    def _parallel_scan_complex_causal(
        self,
        br: torch.Tensor,
        bi: torch.Tensor,
        gamma_bdt: torch.Tensor,
        omega_bdt: torch.Tensor,
        state: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, _, T = br.shape
        br_f = br.float().contiguous()
        bi_f = bi.float().contiguous()
        is_pow2 = (T & (T - 1)) == 0
        global _COMPILE_SCAN_FAILED
        if (
            self.compile_scan
            and not _COMPILE_SCAN_FAILED
            and state is None
            and T >= 512
            and is_pow2
            and br.device.type == "cuda"
        ):
            try:
                compiled_fn = _get_compiled_fused_complex_scan()
                sr, si = compiled_fn(
                    gamma_bdt.contiguous(),
                    omega_bdt.contiguous(),
                    br_f,
                    bi_f,
                )
                return sr, si
            except Exception as exc:
                print(f"Notice: --compile-scan (complex) failed ({exc}); falling back to eager Radix-2.")
                _COMPILE_SCAN_FAILED = True
                self.compile_scan = False

        T_pad = _next_pow2(T)
        if br.device.type != "mps":
            A = torch.polar(torch.exp(-gamma_bdt), omega_bdt)
            B_seq = torch.complex(br_f, bi_f)
            s0 = (
                torch.complex(state[0].float(), state[1].float())
                if state is not None
                else None
            )
            if T_pad != T:
                pad = T_pad - T
                A = torch.cat([A, torch.ones(B, self.d_model, pad, device=A.device, dtype=A.dtype)], dim=-1)
                B_seq = torch.cat([B_seq, torch.zeros(B, self.d_model, pad, device=B_seq.device, dtype=B_seq.dtype)], dim=-1)
            s_seq = _radix2_pow2_complex(A, B_seq, s0, base=4)
            if T_pad != T:
                s_seq = s_seq[..., :T]
            return s_seq.real, s_seq.imag

        decay = torch.exp(-gamma_bdt)
        ar = decay * torch.cos(omega_bdt)
        ai = decay * torch.sin(omega_bdt)
        sr0 = state[0].float() if state is not None else None
        si0 = state[1].float() if state is not None else None
        if T_pad != T:
            pad = T_pad - T
            ar = torch.cat([ar, torch.ones(B, self.d_model, pad, device=ar.device, dtype=ar.dtype)], dim=-1)
            ai = torch.cat([ai, torch.zeros(B, self.d_model, pad, device=ai.device, dtype=ai.dtype)], dim=-1)
            br_f = torch.cat([br_f, torch.zeros(B, self.d_model, pad, device=br_f.device, dtype=br_f.dtype)], dim=-1)
            bi_f = torch.cat([bi_f, torch.zeros(B, self.d_model, pad, device=bi_f.device, dtype=bi_f.dtype)], dim=-1)
        sr_seq, si_seq = _radix2_pow2_real(ar, ai, br_f, bi_f, sr0, si0, base=4)
        if T_pad != T:
            sr_seq, si_seq = sr_seq[..., :T], si_seq[..., :T]
        return sr_seq, si_seq

    def init_state(
        self,
        batch_size: int,
        device: torch.device,
        dtype: Optional[torch.dtype] = None,
    ) -> Tuple[torch.Tensor, ...]:
        if dtype is None:
            dtype = self.in_proj.weight.dtype
        s_r = torch.zeros(batch_size, self.d_model, device=device, dtype=torch.float32)
        s_i = torch.zeros(batch_size, self.d_model, device=device, dtype=torch.float32)
        conv_state = self._init_conv_state(batch_size, device, dtype)
        if self.use_block_coupling:
            w_r = torch.zeros(batch_size, self.d_model, device=device, dtype=torch.float32)
            w_i = torch.zeros(batch_size, self.d_model, device=device, dtype=torch.float32)
            return s_r, s_i, w_r, w_i, conv_state
        return s_r, s_i, conv_state

    def _prepare_u(
        self, x: torch.Tensor, conv_state: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        # x: (B, T, D) -> returns u: (B, D, T) and next_conv_state
        B, T, _ = x.shape
        u = self.in_proj(x).transpose(1, 2)  # (B, D, T)
        if not self.use_short_conv or self.short_conv is None:
            return u, None
        if conv_state is None:
            conv_state = self._init_conv_state(B, x.device, u.dtype)
        if T == 0:
            return u, conv_state
        combined = torch.cat([conv_state, u], dim=-1)  # (B, D, K - 1 + T)
        next_conv = combined[:, :, -(self.short_conv_size - 1) :].contiguous()
        u = F.silu(self.short_conv(combined))
        return u, next_conv

    def _prepare_u_step(
        self, x_t: torch.Tensor, conv_state: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        # x_t: (B, D) -> returns u_t: (B, D) and next_conv_state
        B, _ = x_t.shape
        u_t = self.in_proj(x_t)  # (B, D)
        if not self.use_short_conv or self.short_conv is None:
            return u_t, None
        if conv_state is None:
            conv_state = self._init_conv_state(B, x_t.device, u_t.dtype)
        window = torch.cat([conv_state, u_t.unsqueeze(-1)], dim=-1)  # (B, D, K)
        next_conv = window[:, :, 1:].contiguous()  # (B, D, K - 1)
        weight = self.short_conv.weight.squeeze(1).unsqueeze(0)  # (1, D, K)
        conv_out = (window * weight).sum(dim=-1)  # (B, D)
        if self.short_conv.bias is not None:
            conv_out = conv_out + self.short_conv.bias.unsqueeze(0)
        return F.silu(conv_out), next_conv

    def build_impulse_response(
        self,
        length: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        tau = torch.arange(length, device=device, dtype=torch.float32).unsqueeze(0)
        gamma, omega, phase = self.get_physical_params(None)
        h = torch.exp(-gamma.unsqueeze(1) * tau) * torch.cos(
            omega.unsqueeze(1) * tau + phase.unsqueeze(1)
        )
        return h.to(dtype=dtype)

    def build_causal_kernel(
        self,
        length: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        h = self.build_impulse_response(length, device, dtype)
        return torch.flip(h, dims=[1]).unsqueeze(1)  # (D, 1, length)

    def _kernel_len(self, seq_len: int) -> int:
        if self.max_kernel_len is None:
            return seq_len
        return min(seq_len, self.max_kernel_len)

    def _resolve_mode(self, seq_len: int, k_len: int, has_modulation: bool) -> str:
        if has_modulation:
            return "scan"
        if self.conv_mode != "auto":
            return self.conv_mode
        return "fft" if (k_len >= 256 and seq_len >= 256) else "conv1d"

    def _apply_cross_scale(self, y: torch.Tensor) -> torch.Tensor:
        # y: (B, D) or (B, T, D)
        orig_dim = y.dim()
        if orig_dim == 2:
            y = y.unsqueeze(1)
        B, T, D = y.shape
        y_scales = y.view(B, T, self.n_scales, self.d_scale)
        coup = torch.softmax(self.cross_scale, dim=-1).to(dtype=y.dtype)  # (S, S)
        y_mixed = torch.einsum("ij,btjd->btid", coup, y_scales)
        y_mixed = y_mixed.reshape(B, T, D)
        if orig_dim == 2:
            y_mixed = y_mixed.squeeze(1)
        return y_mixed

    def _conv1d_causal(self, u: torch.Tensor, k_len: int) -> torch.Tensor:
        kernel = self.build_causal_kernel(k_len, u.device, u.dtype)
        u_padded = F.pad(u, (k_len - 1, 0))
        return F.conv1d(u_padded, kernel, groups=self.d_model)

    def _fft_causal(self, u: torch.Tensor, k_len: int) -> torch.Tensor:
        _, _, T = u.shape
        n_fft = max(2, _next_pow2(T + k_len - 1))
        with _disable_autocast(u.device):
            h = self.build_impulse_response(k_len, u.device, torch.float32)
            u_freq = torch.fft.rfft(u.float(), n=n_fft, dim=-1)
            h_freq = torch.fft.rfft(h, n=n_fft, dim=-1).unsqueeze(0)
            y = torch.fft.irfft(u_freq * h_freq, n=n_fft, dim=-1)[..., :T]
        return y.to(dtype=u.dtype)

    def _expand_coeffs(
        self,
        a: torch.Tensor,
        b: torch.Tensor,
        c_r: torch.Tensor,
        c_i: torch.Tensor,
        B: int,
        T: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        def _to_bdt(x: torch.Tensor) -> torch.Tensor:
            if x.dim() == 1:
                return x.view(1, -1, 1).expand(B, self.d_model, T)
            if x.dim() == 2:
                return x.unsqueeze(-1).expand(B, self.d_model, T)
            return x

        return _to_bdt(a), _to_bdt(b), _to_bdt(c_r), _to_bdt(c_i)

    def _parallel_scan_causal(
        self,
        u: torch.Tensor,
        state: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        modulation: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """
Work-efficient Radix-2 Blelloch associative parallel scan (O(T) work,
        O(log T) parallel depth)
        for both LTI and per-token content-modulated LTV recurrences:
            s[t] = z[t] * s[t-1] + u[t]
        u: (B, D, T)
        """
        B, _, T = u.shape
        if T == 0:
            out_state = self.init_state(B, u.device)[:2] if state is None else state
            return u, out_state

        with _disable_autocast(u.device):
            gamma, omega, phase = self.get_physical_params(modulation)

            def _to_bdt(x: torch.Tensor) -> torch.Tensor:
                if x.dim() == 1:
                    return x.view(1, -1, 1).expand(B, self.d_model, T)
                if x.dim() == 2:
                    return x.unsqueeze(-1).expand(B, self.d_model, T)
                return x

            gamma_bdt = _to_bdt(gamma)
            omega_bdt = _to_bdt(omega)
            phase_bdt = _to_bdt(phase)
            u_f = u.float().contiguous()
            is_pow2 = (T & (T - 1)) == 0

            global _COMPILE_SCAN_FAILED
            if (
                self.compile_scan
                and not _COMPILE_SCAN_FAILED
                and state is None
                and T >= 512
                and is_pow2
                and u.device.type == "cuda"
            ):
                try:
                    compiled_fn = _get_compiled_fused_scan()
                    y_f, sr_last, si_last = compiled_fn(
                        gamma_bdt.contiguous(),
                        omega_bdt.contiguous(),
                        phase_bdt.contiguous(),
                        u_f,
                    )
                    return y_f.to(dtype=u.dtype), (sr_last.contiguous(), si_last.contiguous())
                except Exception as exc:
                    print(f"Notice: --compile-scan failed ({exc}); falling back to eager Radix-2.")
                    _COMPILE_SCAN_FAILED = True
                    self.compile_scan = False

            T_pad = _next_pow2(T)
            if u.device.type != "mps":
                A = torch.polar(torch.exp(-gamma_bdt), omega_bdt)
                B_seq = torch.complex(u_f, torch.zeros_like(u_f))
                s0 = (
                    torch.complex(state[0].float(), state[1].float())
                    if state is not None
                    else None
                )
                if T_pad != T:
                    pad = T_pad - T
                    A = torch.cat([A, torch.ones(B, self.d_model, pad, device=A.device, dtype=A.dtype)], dim=-1)
                    B_seq = torch.cat([B_seq, torch.zeros(B, self.d_model, pad, device=B_seq.device, dtype=B_seq.dtype)], dim=-1)
                s_seq = _radix2_pow2_complex(A, B_seq, s0, base=4)
                if T_pad != T:
                    s_seq = s_seq[..., :T]
                y = (torch.cos(phase_bdt) * s_seq.real - torch.sin(phase_bdt) * s_seq.imag).to(dtype=u.dtype)
                next_state = (s_seq.real[:, :, -1].contiguous(), s_seq.imag[:, :, -1].contiguous())
                return y, next_state

            decay = torch.exp(-gamma_bdt)
            ar = decay * torch.cos(omega_bdt)
            ai = decay * torch.sin(omega_bdt)
            br = u_f
            bi = torch.zeros_like(u_f)
            sr0 = state[0].float() if state is not None else None
            si0 = state[1].float() if state is not None else None
            if T_pad != T:
                pad = T_pad - T
                ar = torch.cat([ar, torch.ones(B, self.d_model, pad, device=ar.device, dtype=ar.dtype)], dim=-1)
                ai = torch.cat([ai, torch.zeros(B, self.d_model, pad, device=ai.device, dtype=ai.dtype)], dim=-1)
                br = torch.cat([br, torch.zeros(B, self.d_model, pad, device=br.device, dtype=br.dtype)], dim=-1)
                bi = torch.cat([bi, torch.zeros(B, self.d_model, pad, device=bi.device, dtype=bi.dtype)], dim=-1)
            s_r_seq, s_i_seq = _radix2_pow2_real(ar, ai, br, bi, sr0, si0, base=4)
            if T_pad != T:
                s_r_seq, s_i_seq = s_r_seq[..., :T], s_i_seq[..., :T]
            y = (torch.cos(phase_bdt) * s_r_seq - torch.sin(phase_bdt) * s_i_seq).to(dtype=u.dtype)
            next_state = (s_r_seq[:, :, -1].contiguous(), s_i_seq[:, :, -1].contiguous())
            return y, next_state

    def _scan_causal(
        self,
        u: torch.Tensor,
        state: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        modulation: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        # Reference sequential scan over (B, D, T) matching step() identically
        B, _, T = u.shape
        if state is None:
            s_r, s_i = self.init_state(B, u.device)[:2]
        else:
            s_r, s_i = state[0].float(), state[1].float()
        if T == 0:
            return u, (s_r, s_i)

        with _disable_autocast(u.device):
            a, b, c_r, c_i, _, _ = self._transition_coeffs(modulation)
            a_bdt, b_bdt, cr_bdt, ci_bdt = self._expand_coeffs(a, b, c_r, c_i, B, T)

            u_f = u.float()
            ys = []
            for t in range(T):
                at = a_bdt[:, :, t]
                bt = b_bdt[:, :, t]
                s_r_next = at * s_r - bt * s_i + u_f[:, :, t]
                s_i_next = bt * s_r + at * s_i
                s_r, s_i = s_r_next, s_i_next
                ys.append(cr_bdt[:, :, t] * s_r - ci_bdt[:, :, t] * s_i)

            y = torch.stack(ys, dim=-1).to(dtype=u.dtype)
            return y, (s_r, s_i)

    def _finalize_output(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        y_mixed = self._apply_cross_scale(y)
        gate = F.silu(self.gate_proj(x))
        return self.out_proj(y_mixed * gate)

    def _unpack_state(
        self,
        state: Optional[Tuple[torch.Tensor, ...]],
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tuple[
        Optional[Tuple[torch.Tensor, torch.Tensor]],
        Optional[Tuple[torch.Tensor, torch.Tensor]],
        Optional[torch.Tensor],
    ]:
        if state is None:
            return None, None, self._init_conv_state(batch_size, device, dtype)
        if len(state) == 2:
            return (state[0], state[1]), None, self._init_conv_state(batch_size, device, dtype)
        if len(state) == 5:
            return (state[0], state[1]), (state[2], state[3]), state[4]
        return (state[0], state[1]), None, state[2]

    def step(
        self,
        x_t: torch.Tensor,
        state: Optional[Tuple[torch.Tensor, ...]] = None,
        modulation: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, ...]]:
        B, _ = x_t.shape
        if state is None:
            init = self.init_state(B, x_t.device, x_t.dtype)
            s_pair, w_pair, conv_prev = self._unpack_state(init, B, x_t.device, x_t.dtype)
        else:
            s_pair, w_pair, conv_prev = self._unpack_state(state, B, x_t.device, x_t.dtype)
        assert s_pair is not None
        s_r_prev, s_i_prev = s_pair

        u_t, next_conv = self._prepare_u_step(x_t, conv_prev)
        u_t_f = u_t.float()
        a, b, c_r, c_i, gamma, _ = self._transition_coeffs(modulation)
        if a.dim() == 1:
            a = a.unsqueeze(0)
            b = b.unsqueeze(0)
            c_r = c_r.unsqueeze(0)
            c_i = c_i.unsqueeze(0)
            gamma = gamma.unsqueeze(0)
        # Static (non-adaptive) physics parameters are shared across the
        # batch. The oscillator recurrence broadcasts them naturally, but
        # wave-tap summaries reshape per-sample tensors and require an
        # explicit batch dimension matching the latent states.
        if gamma.shape[0] == 1 and B > 1:
            gamma = gamma.expand(B, -1)

        s_r = a * s_r_prev - b * s_i_prev + u_t_f
        s_i = b * s_r_prev + a * s_i_prev

        if self.use_block_coupling:
            if w_pair is None:
                w_r_prev = torch.zeros_like(s_r)
                w_i_prev = torch.zeros_like(s_i)
            else:
                w_r_prev, w_i_prev = w_pair
            f_r, f_i = self._compute_block_wave_force(s_r, s_i, gamma)
            w_r = a * w_r_prev - b * w_i_prev + f_r
            w_i = b * w_r_prev + a * w_i_prev + f_i
            if self.emit_wave_tap:
                self._last_wave_tap = self._summarize_wave_tap(s_r, s_i, f_r, f_i, w_r, w_i, gamma)
            tot_r = s_r + w_r
            tot_i = s_i + w_i
            y_t = c_r * tot_r - c_i * tot_i
            out_t = self._finalize_output(x_t, y_t.to(dtype=x_t.dtype))
            return out_t, (s_r, s_i, w_r, w_i, next_conv)

        y_t = c_r * s_r - c_i * s_i
        out_t = self._finalize_output(x_t, y_t.to(dtype=x_t.dtype))
        return out_t, (s_r, s_i, next_conv)

    def forward_with_state(
        self,
        x: torch.Tensor,
        state: Optional[Tuple[torch.Tensor, ...]] = None,
        modulation: Optional[Dict[str, torch.Tensor]] = None,
        force_scan: bool = False,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, ...]]:
        B, T, _ = x.shape
        if T == 0:
            if state is None:
                return x, self.init_state(B, x.device, x.dtype)
            s_pair, w_pair, conv_state = self._unpack_state(state, B, x.device, x.dtype)
            if s_pair is None:
                s_pair = (
                    torch.zeros(B, self.d_model, device=x.device, dtype=torch.float32),
                    torch.zeros(B, self.d_model, device=x.device, dtype=torch.float32),
                )
            if self.use_block_coupling:
                if w_pair is None:
                    w_pair = (
                        torch.zeros(B, self.d_model, device=x.device, dtype=torch.float32),
                        torch.zeros(B, self.d_model, device=x.device, dtype=torch.float32),
                    )
                return x, (s_pair[0], s_pair[1], w_pair[0], w_pair[1], conv_state)
            return x, (s_pair[0], s_pair[1], conv_state)

        s_pair, w_pair, conv_prev = self._unpack_state(state, B, x.device, x.dtype)
        u, next_conv = self._prepare_u(x, conv_prev)  # (B, D, T)

        if self.use_block_coupling:
            with _disable_autocast(x.device):
                gamma, omega, phase = self.get_physical_params(modulation)

                def _to_bdt(t: torch.Tensor) -> torch.Tensor:
                    if t.dim() == 1:
                        return t.view(1, -1, 1).expand(B, self.d_model, T)
                    if t.dim() == 2:
                        return t.unsqueeze(-1).expand(B, self.d_model, T)
                    return t

                gamma_bdt = _to_bdt(gamma)
                omega_bdt = _to_bdt(omega)
                phase_bdt = _to_bdt(phase)
                u_f = u.float()

                sr1, si1 = self._parallel_scan_complex_causal(
                    u_f, torch.zeros_like(u_f), gamma_bdt, omega_bdt, state=s_pair
                )
                f_r, f_i = self._compute_block_wave_force(sr1, si1, gamma_bdt)
                wr, wi = self._parallel_scan_complex_causal(
                    f_r, f_i, gamma_bdt, omega_bdt, state=w_pair
                )
                if self.emit_wave_tap:
                    self._last_wave_tap = self._summarize_wave_tap(sr1, si1, f_r, f_i, wr, wi, gamma_bdt)
                tot_r = sr1 + wr
                tot_i = si1 + wi
                y = (torch.cos(phase_bdt) * tot_r - torch.sin(phase_bdt) * tot_i).to(dtype=u.dtype)
                next_state = (
                    sr1[:, :, -1].contiguous(),
                    si1[:, :, -1].contiguous(),
                    wr[:, :, -1].contiguous(),
                    wi[:, :, -1].contiguous(),
                    next_conv,
                )
            return self._finalize_output(x, y.transpose(1, 2)), next_state

        has_modulation = modulation is not None
        mode = "scan" if (force_scan or has_modulation) else self._resolve_mode(T, T, False)

        if mode == "scan":
            y, (s_r_final, s_i_final) = self._parallel_scan_causal(
                u, state=s_pair, modulation=modulation
            )
            return self._finalize_output(x, y.transpose(1, 2)), (s_r_final, s_i_final, next_conv)

        # LTI parallel paths (modulation is None)
        y_u = self._fft_causal(u, T) if mode == "fft" else self._conv1d_causal(u, T)

        with _disable_autocast(x.device):
            gamma, omega, phase = self.get_physical_params(None)
            gamma_col = gamma.unsqueeze(1)
            omega_col = omega.unsqueeze(1)

            tau_rev = torch.arange(T - 1, -1, -1, device=x.device, dtype=torch.float32).unsqueeze(0)
            decay_rev = torch.exp(-gamma_col * tau_rev)
            u_f = u.float()
            s_r_u = (u_f * (decay_rev * torch.cos(omega_col * tau_rev)).unsqueeze(0)).sum(dim=-1)
            s_i_u = (u_f * (decay_rev * torch.sin(omega_col * tau_rev)).unsqueeze(0)).sum(dim=-1)

            if s_pair is None:
                y_out = y_u
                final_pair = (s_r_u, s_i_u)
            else:
                s_r0, s_i0 = s_pair[0].float(), s_pair[1].float()
                tau_fwd = torch.arange(1, T + 1, device=x.device, dtype=torch.float32).unsqueeze(0)
                decay_fwd = torch.exp(-gamma_col * tau_fwd)
                a_fwd = (decay_fwd * torch.cos(omega_col * tau_fwd)).unsqueeze(0)
                b_fwd = (decay_fwd * torch.sin(omega_col * tau_fwd)).unsqueeze(0)

                s_r_init = a_fwd * s_r0.unsqueeze(-1) - b_fwd * s_i0.unsqueeze(-1)
                s_i_init = b_fwd * s_r0.unsqueeze(-1) + a_fwd * s_i0.unsqueeze(-1)

                c_r = torch.cos(phase).view(1, -1, 1)
                c_i = torch.sin(phase).view(1, -1, 1)
                y_init = (c_r * s_r_init - c_i * s_i_init).to(dtype=y_u.dtype)
                y_out = y_u + y_init
                final_pair = (s_r_u + s_r_init[:, :, -1], s_i_u + s_i_init[:, :, -1])

        return (
            self._finalize_output(x, y_out.transpose(1, 2)),
            (final_pair[0], final_pair[1], next_conv),
        )

    def forward(
        self, x: torch.Tensor, modulation: Optional[Dict[str, torch.Tensor]] = None
    ) -> torch.Tensor:
        _, T, _ = x.shape
        if T == 0:
            return x
        # Always use the exact causal IIR recurrence. The former optional
        # max_kernel_len FIR truncation made full-sequence forward differ from
        # prefill()/step() generation. max_kernel_len remains in the
        # constructor/config solely so older checkpoints still load.
        y, _ = self.forward_with_state(x, state=None, modulation=modulation)
        return y


# ---------------------------------------------------------------------------
# Learned Governing Equations Head (full)
# ---------------------------------------------------------------------------

class LearnedDynamicsHead(nn.Module):
    """
    Causal forced nonlinear oscillator head (predictive-coding physics, v2):
        d²u/dt² + 2*zeta*omega_0*du/dt + omega_0²*u + Σ_k c_k * op_k(u, du/dt) = f(x_t)
    Key anti-collapse properties:
      - Byte-embedding forcing plus optional direct resonant-wave-tap forcing
      - Fixed log-spaced omega_0 bands & bounded zeta in [0.05, 0.90]: cannot collapse to 1 EMA mode
      - Causal semi-implicit (symplectic) Euler one-step rollout with bounded mode parameters;
        this is not a global stability proof for the nonlinear coupled system
      - Closed-loop feedback of [u_t, v_t*dt, surprise_t, hat_u_{t+1}] directly into lm_head
      - Sampled unforced energy-increase regulariser (not a proof of passivity) + variance & decorrelation
    """

    def __init__(
        self,
        d_model: int,
        hidden_dim: int = 64,
        n_operators: int = 8,
        n_modes: int = 1,
        dyn_dt: float = 0.25,
        use_mode_coupling: bool = True,
        wave_tap_dim: int = 0,
        n_scales: int = 0,
        norm_wave_tap: bool = False,
        delta_feedback: bool = False,
        free_bounds: bool = False,
        ortho_ops: bool = False,
    ):
        super().__init__()
        if not (0 <= n_operators <= 8):
            raise ValueError(f"n_operators must be in [0, 8], got {n_operators}.")
        self.d_model = d_model
        self.n_operators = n_operators
        self.n_modes = n_modes
        self.dyn_dt = dyn_dt
        self.use_mode_coupling = bool(use_mode_coupling) and (n_modes > 1)
        self.wave_tap_dim = int(wave_tap_dim)
        self.n_scales = int(n_scales)
        self.norm_wave_tap = bool(norm_wave_tap)
        self.delta_feedback = bool(delta_feedback)
        self.free_bounds = bool(free_bounds)
        self.ortho_ops = bool(ortho_ops)

        # Keep 8 slots even for n_operators=0 (frozen at 0.0) to avoid empty-tensor NaN in mean()
        self.raw_coeffs = nn.Parameter(torch.zeros(8), requires_grad=(n_operators > 0))

        # Coupled bubble-cymatic matrices (symmetric spring K + skew-symmetric gyroscopic G)
        if self.use_mode_coupling:
            self.raw_k_sym = nn.Parameter(torch.full((n_modes, n_modes), -2.2))
            self.raw_g = nn.Parameter(torch.randn(n_modes, n_modes) * 0.1)
        else:
            self.raw_k_sym = None
            self.raw_g = None
        # Detached tensor stats for zero-sync periodic logging (never saved in checkpoints)
        self._last_u_std: Optional[torch.Tensor] = None
        self._last_off_corr: Optional[torch.Tensor] = None
        self._last_persist_mse: Optional[torch.Tensor] = None

        self.state_proj = nn.Linear(d_model, n_modes)
        # Forcing is the byte embedding plus optional direction-free per-block cymatic wave taps.
        self.input_force = nn.Linear(d_model, n_modes)
        nn.init.normal_(self.input_force.weight, std=0.05 / math.sqrt(d_model))
        nn.init.zeros_(self.input_force.bias)
        if self.wave_tap_dim > 0:
            self.wave_force = nn.Linear(self.wave_tap_dim, n_modes, bias=False)
            nn.init.normal_(self.wave_force.weight, std=0.05 / math.sqrt(self.wave_tap_dim))
        else:
            self.wave_force = None
        self._last_fw_ratio: Optional[torch.Tensor] = None

        # Closed-loop feedback: [u_t, v_t * dyn_dt, err_u_t, hat_u_{t+1}]
        self.field_feedback = nn.Linear(4 * n_modes, d_model)
        nn.init.normal_(self.field_feedback.weight, std=0.05 / math.sqrt(n_modes))
        nn.init.zeros_(self.field_feedback.bias)

        # Mode-band anchors discourage collapse to a single EMA frequency and
        # keep the nominal linear oscillator timestep conservative.
        if n_modes == 1:
            anchors = torch.tensor([1.625], dtype=torch.float32)
            self.raw_zeta = nn.Parameter(torch.tensor(0.0))
            self.raw_omega0 = nn.Parameter(torch.tensor(0.0))
        else:
            anchors = torch.exp(
                torch.linspace(math.log(0.30), math.log(2.40), n_modes, dtype=torch.float32)
            )
            self.raw_zeta = nn.Parameter(torch.linspace(-1.5, 0.5, n_modes))
            self.raw_omega0 = nn.Parameter(torch.zeros(n_modes))
        self.register_buffer("omega0_anchors", anchors, persistent=True)

    def physical_params(self) -> Tuple[torch.Tensor, torch.Tensor]:
        zeta_span = 0.92 if self.free_bounds else 0.90
        zeta = 0.05 + zeta_span * torch.sigmoid(self.raw_zeta.float())
        if self.n_modes == 1:
            omega0_raw = 0.25 + 2.75 * torch.sigmoid(self.raw_omega0.float())
        elif self.free_bounds:
            omega0_raw = (
                self.omega0_anchors.float() * torch.exp(0.60 * torch.tanh(self.raw_omega0.float()))
            ).clamp(0.15, 4.0)
        else:
            omega0_raw = self.omega0_anchors.float() * torch.exp(0.25 * torch.tanh(self.raw_omega0.float()))
        # Conservative linear symplectic-Euler Schur/Jury stability cap
        h_limit = 2.0 * (torch.sqrt(1.0 + zeta.square()) - zeta)
        omega0_cap = (0.90 * h_limit / self.dyn_dt).clamp_min(1e-6)
        omega0 = torch.minimum(omega0_raw, omega0_cap)
        return zeta, omega0

    def coeffs(self) -> torch.Tensor:
        if self.n_operators == 0:
            return self.raw_coeffs.float().new_zeros(8)
        raw = 1.0 * torch.tanh(self.raw_coeffs.float())
        if self.n_operators < 8:
            mask = raw.new_zeros(8)
            mask[: self.n_operators] = 1.0
            raw = raw * mask
        return raw

    def _coupling_matrices(self) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        if not self.use_mode_coupling or self.raw_k_sym is None or self.raw_g is None:
            return None, None
        M = self.n_modes
        eye = torch.eye(M, device=self.raw_k_sym.device, dtype=torch.float32)
        k_scale = (3.0 / M) if self.free_bounds else (1.0 / M)
        s = k_scale * torch.sigmoid(self.raw_k_sym.float())
        K = 0.5 * (s + s.T) * (1.0 - eye)  # symmetric >= 0, zero diagonal, row_sum <= (M-1)/M
        g_raw = self.raw_g.float()
        G = (1.0 / M) * torch.tanh(g_raw - g_raw.T)  # skew-symmetric, zero net work (v^T G v == 0)
        return K, G

    def _compute_accel(
        self,
        u: torch.Tensor,
        v: torch.Tensor,
        forcing: torch.Tensor,
        zeta: torch.Tensor,
        omega0: torch.Tensor,
        c: torch.Tensor,
        K: Optional[torch.Tensor] = None,
        G: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        view_shape = (1,) * (u.dim() - 1) + (-1,)
        zeta_b = zeta.view(*view_shape)
        omega0_b = omega0.view(*view_shape)
        core = -2.0 * zeta_b * omega0_b * v - (omega0_b ** 2) * u

        if K is not None:
            deg = K.sum(dim=1).view(*view_shape)
            core = core + ((u @ K) - u * deg)
        if G is not None:
            core = core + (v @ G)

        if self.n_operators > 0:
            u_c = u.clamp(-2.0, 2.0)
            v_c = v.clamp(-4.0, 4.0)
            ops = (
                u_c ** 3,                  # 0: Duffing cubic restoring
                (u_c ** 2) * v_c,          # 1: Van der Pol nonlinear damping
                u_c * v_c,                 # 2: parametric damping
                u_c.abs() * v_c,           # 3: state-dependent friction
                v_c ** 3,                  # 4: Rayleigh cubic damping
                (u_c.clamp(-1.5, 1.5) ** 5) if self.ortho_ops else (torch.sin(u_c) - u_c),  # 5: quintic u^5 or pendulum
                u_c ** 2,                  # 6: asymmetric quadratic restoring
                v_c.abs() * v_c,           # 7: quadratic aerodynamic drag
            )
            nl = sum(c[i] * ops[i] for i in range(self.n_operators))
            core = core - nl
        return core + forcing

    def rollout_step(
        self,
        u: torch.Tensor,
        v: torch.Tensor,
        forcing: torch.Tensor,
        dt: Optional[float] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        step_dt = self.dyn_dt if dt is None else dt
        zeta, omega0 = self.physical_params()
        c = self.coeffs()
        K, G = self._coupling_matrices()
        a = self._compute_accel(u, v, forcing, zeta, omega0, c, K, G)
        v_next = v + step_dt * a
        u_next = u + step_dt * v_next
        return u_next, v_next

    def _normalize_wave_taps(self, wave_taps: torch.Tensor) -> torch.Tensor:
        if not self.norm_wave_tap or self.n_scales <= 0:
            return wave_taps
        # wave_taps: (..., n_coupled_blocks * 2 * n_scales) ordered [e_wave(S), p_flux(S)] per block
        if wave_taps.shape[-1] % (2 * self.n_scales) != 0:
            raise ValueError(
                f"wave_taps width {wave_taps.shape[-1]} is not divisible by 2*n_scales={2 * self.n_scales}."
            )
        wt = wave_taps.float().view(*wave_taps.shape[:-1], -1, 2, self.n_scales)
        e_wave = wt[..., 0, :]
        p_flux = wt[..., 1, :]
        # Damped RMS norm (eps=1e-4) keeps taps O(1), preserves p_flux sign and inter-block/scale ratios, and leaves zero near zero
        e_norm = e_wave / torch.sqrt(e_wave.pow(2).mean(dim=(-2, -1), keepdim=True) + 1e-4)
        p_norm = p_flux / torch.sqrt(p_flux.pow(2).mean(dim=(-2, -1), keepdim=True) + 1e-4)
        return torch.stack([e_norm, p_norm], dim=-2).reshape_as(wave_taps)

    def _combine_forcing(
        self, x_in: torch.Tensor, wave_taps: Optional[torch.Tensor]
    ) -> torch.Tensor:
        f_byte = self.input_force(x_in.to(dtype=self.input_force.weight.dtype)).float()
        if self.wave_force is not None and wave_taps is not None:
            wt = self._normalize_wave_taps(wave_taps)
            f_wave = self.wave_force(wt.to(dtype=self.wave_force.weight.dtype)).float()
            if self.training:
                self._last_fw_ratio = (
                    f_wave.detach().pow(2).mean().sqrt()
                    / (f_byte.detach().pow(2).mean().sqrt() + 1e-6)
                )
            return f_byte + f_wave
        if self.training:
            self._last_fw_ratio = None
        return f_byte

    def compute_phase_space_rollout(
        self,
        h: torch.Tensor,
        x_raw: torch.Tensor,
        initial_u_state: Optional[torch.Tensor] = None,
        initial_hat_u: Optional[torch.Tensor] = None,
        wave_taps: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Strictly causal rollout over (B, T, D):
        returns (u_state, v_state, err_u, hat_u_next), all (B, T, M) in FP32.
        """
        with _disable_autocast(h.device):
            u_state = torch.tanh(self.state_proj(h.to(dtype=self.state_proj.weight.dtype)).float())
            B, T, _ = u_state.shape
            if T == 0:
                z = torch.zeros_like(u_state)
                return u_state, z, z, z
            if initial_u_state is None:
                first_prev = torch.zeros(B, 1, self.n_modes, device=u_state.device, dtype=torch.float32)
            else:
                first_prev = initial_u_state.float().unsqueeze(1)
            if initial_hat_u is None:
                first_hat = torch.zeros(B, 1, self.n_modes, device=u_state.device, dtype=torch.float32)
            else:
                first_hat = initial_hat_u.float().unsqueeze(1)

            u_prev = first_prev if T == 1 else torch.cat([first_prev, u_state[:, :-1, :]], dim=1)
            v_state = (u_state - u_prev) / self.dyn_dt
            f = self._combine_forcing(x_raw, wave_taps)
            hat_u_next, _ = self.rollout_step(u_state, v_state, f, dt=self.dyn_dt)
            hat_u_prev = first_hat if T == 1 else torch.cat([first_hat, hat_u_next[:, :-1, :]], dim=1)
            err_u = u_state - hat_u_prev
        return u_state, v_state, err_u, hat_u_next

    def step_phase_space_rollout(
        self,
        h_t: torch.Tensor,
        x_t: torch.Tensor,
        prev_u_state: Optional[torch.Tensor],
        prev_hat_u: Optional[torch.Tensor],
        wave_taps_t: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Exact O(1) recurrent step matching compute_phase_space_rollout."""
        with _disable_autocast(h_t.device):
            u_t = torch.tanh(self.state_proj(h_t.to(dtype=self.state_proj.weight.dtype)).float())
            prev_u_f = torch.zeros_like(u_t) if prev_u_state is None else prev_u_state.float()
            prev_hat_f = torch.zeros_like(u_t) if prev_hat_u is None else prev_hat_u.float()
            v_t = (u_t - prev_u_f) / self.dyn_dt
            f_t = self._combine_forcing(x_t, wave_taps_t)
            hat_u_next, _ = self.rollout_step(u_t, v_t, f_t, dt=self.dyn_dt)
            err_u_t = u_t - prev_hat_f
        return u_t, v_t, err_u_t, hat_u_next, u_t, hat_u_next

    def couple_hidden(
        self,
        h: torch.Tensor,
        u_state: torch.Tensor,
        v_state: torch.Tensor,
        err_u: torch.Tensor,
        hat_u_next: torch.Tensor,
    ) -> torch.Tensor:
        if self.delta_feedback:
            # Per-group damped RMS norm + forecast delta (hat_u - u) breaks u_t/hat_u copy redundancy
            def _gn(t: torch.Tensor) -> torch.Tensor:
                tf = t.float()
                return tf / torch.sqrt(tf.pow(2).mean(dim=-1, keepdim=True) + 1e-4)

            features = torch.cat([
                _gn(u_state),
                _gn(v_state * self.dyn_dt),
                _gn(err_u),
                _gn(hat_u_next - u_state),
            ], dim=-1)
        else:
            features = torch.cat([u_state, v_state * self.dyn_dt, err_u, hat_u_next], dim=-1)
        fb = self.field_feedback(features.to(dtype=h.dtype))
        return h + fb.to(dtype=h.dtype)

    def forward_with_residual(
        self,
        h: torch.Tensor,
        t_coord: Optional[torch.Tensor] = None,
        dt: float = 0.05,
        compute_residual: bool = True,
        bidirectional: bool = True,
        u_state: Optional[torch.Tensor] = None,
        v_state: Optional[torch.Tensor] = None,
        x_raw: Optional[torch.Tensor] = None,
        hat_u_next: Optional[torch.Tensor] = None,
        external_forcing: Optional[torch.Tensor] = None,
        external_target: Optional[torch.Tensor] = None,
        coeff_sparsity: float = 0.0002,
        wave_taps: Optional[torch.Tensor] = None,
    ) -> Tuple[
        torch.Tensor,
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
    ]:
        """
        Returns:
            u_field (hat_u_next), residual (causal 1-step surprise), aux_loss, thermo_loss, quantum_loss
        """
        with _disable_autocast(h.device):
            # Pure nonlinear system-ID mode when external target & forcing are supplied
            if external_target is not None:
                if external_forcing is None:
                    raise ValueError("external_forcing must be provided with external_target.")
                u_t = external_target.float()
                f_t = external_forcing.float()
                B, T, _ = u_t.shape
                u_prev = torch.cat(
                    [torch.zeros(B, 1, self.n_modes, device=u_t.device, dtype=u_t.dtype), u_t[:, :-1, :]],
                    dim=1,
                )
                v_t = (u_t - u_prev) / dt
                u_pred_next, _ = self.rollout_step(u_t[:, :-1, :], v_t[:, :-1, :], f_t[:, :-1, :], dt=dt)
                residual = u_pred_next - u_t[:, 1:, :]
                sparsity = self.raw_coeffs.abs().mean() * 0.002
                zero = u_t.new_zeros(())
                return u_pred_next, residual, sparsity, zero, zero

            if u_state is None or v_state is None or hat_u_next is None:
                if x_raw is None:
                    raise ValueError("x_raw must be provided when rollout tensors are not passed.")
                u_state_f, v_state_f, _, hat_u_f = self.compute_phase_space_rollout(h, x_raw, wave_taps=wave_taps)
            else:
                u_state_f = u_state.float()
                v_state_f = v_state.float()
                hat_u_f = hat_u_next.float()

            if not compute_residual:
                return hat_u_f, None, None, None, None

            B, T, _ = u_state_f.shape
            # Causal 1-step ODE forecasting residual (detached target prevents u -> 0 collapse)
            if T >= 2:
                err_forecast = u_state_f[:, 1:, :].detach() - hat_u_f[:, :-1, :]
                residual = torch.cat([torch.zeros_like(u_state_f[:, :1, :]), err_forecast], dim=1)
            else:
                residual = torch.zeros_like(u_state_f)

            # Variance band keeps every mode active AND prevents tanh corner saturation (std > 0.80)
            if B * T >= 4:
                u_std = torch.sqrt(u_state_f.var(dim=(0, 1), unbiased=False) + 1e-6)
                self._last_u_std = u_std.detach()
                var_loss = (
                    F.relu(0.30 - u_std).pow(2).mean()
                    + 0.5 * F.relu(u_std - 0.80).pow(2).mean()
                )
            else:
                self._last_u_std = None
                var_loss = u_state_f.new_zeros(())
            self._last_persist_mse = (
                (u_state_f[:, 1:, :] - u_state_f[:, :-1, :]).pow(2).mean().detach()
                if T >= 2
                else None
            )

            if self.n_operators > 0:
                c_act = self.coeffs()[: self.n_operators].abs().mean()
                r_act = self.raw_coeffs[: self.n_operators].abs().mean()
                sparsity = (c_act + 0.1 * r_act) * coeff_sparsity
            else:
                sparsity = u_state_f.new_zeros(())
            aux_loss = var_loss + sparsity

            # Multi-step causal rollout consistency (k=2,4 inside scalar aux_loss; k=1 stays in residual)
            if False and x_raw is not None and T >= 3:
                f_all = self.input_force(x_raw.float())
                hu1, hv1 = self.rollout_step(u_state_f, v_state_f, f_all, dt=self.dyn_dt)
                hu2, hv2 = self.rollout_step(hu1[:, :-1, :], hv1[:, :-1, :], f_all[:, 1:, :], dt=self.dyn_dt)
                ms_loss = 0.5 * F.mse_loss(hu2[:, :-1, :], u_state_f[:, 2:, :].detach())
                if T >= 5:
                    hu3, hv3 = self.rollout_step(hu2[:, :-1, :], hv2[:, :-1, :], f_all[:, 2:, :], dt=self.dyn_dt)
                    hu4, _ = self.rollout_step(hu3[:, :-1, :], hv3[:, :-1, :], f_all[:, 3:, :], dt=self.dyn_dt)
                    ms_loss = ms_loss + 0.25 * F.mse_loss(hu4[:, :-1, :], u_state_f[:, 4:, :].detach())
                aux_loss = aux_loss + ms_loss

            # Sampled unforced energy-increase regulariser. This is not a global passivity proof.
            zeta, omega0 = self.physical_params()
            c = self.coeffs()
            K, G = self._coupling_matrices()
            omega0_b = omega0.view(1, 1, -1)
            a_free = self._compute_accel(
                u_state_f, v_state_f, torch.zeros_like(u_state_f), zeta, omega0, c, K, G
            )
            v_free_next = v_state_f + self.dyn_dt * a_free
            u_free_next = u_state_f + self.dyn_dt * v_free_next

            e_quad_now = 0.5 * ((omega0_b ** 2) * u_state_f.pow(2) + v_state_f.pow(2))
            e_quad_nxt = 0.5 * ((omega0_b ** 2) * u_free_next.pow(2) + v_free_next.pow(2))
            # Include exact conservative potentials for Duffing (u^3) and pendulum (sin(u)-u)
            e_nl_now = u_state_f.new_zeros(())
            e_nl_nxt = u_state_f.new_zeros(())
            u_free_c = u_free_next.clamp(-2.0, 2.0)
            if self.n_operators > 0:
                e_nl_now = e_nl_now + 0.25 * c[0] * u_state_f.pow(4)
                e_nl_nxt = e_nl_nxt + 0.25 * c[0] * u_free_c.pow(4)
            if self.n_operators > 5:
                if self.ortho_ops:
                    u_now_5 = u_state_f.clamp(-1.5, 1.5)
                    u_nxt_5 = u_free_next.clamp(-1.5, 1.5)
                    e_nl_now = e_nl_now + (1.0 / 6.0) * c[5] * u_now_5.pow(6)
                    e_nl_nxt = e_nl_nxt + (1.0 / 6.0) * c[5] * u_nxt_5.pow(6)
                else:
                    e_nl_now = e_nl_now + c[5] * (1.0 - torch.cos(u_state_f) - 0.5 * u_state_f.pow(2))
                    e_nl_nxt = e_nl_nxt + c[5] * (1.0 - torch.cos(u_free_c) - 0.5 * u_free_c.pow(2))
            if K is not None:
                # Sum across modes so inter-mode wave energy transfer isn't penalized; add exact 1/2 u^T L u
                deg = K.sum(dim=1).view(1, 1, -1)
                e_coup_now = 0.5 * (u_state_f * (u_state_f * deg - (u_state_f @ K))).sum(dim=-1)
                e_coup_nxt = 0.5 * (u_free_next * (u_free_next * deg - (u_free_next @ K))).sum(dim=-1)
                e_now_tot = (e_quad_now + e_nl_now).sum(dim=-1) + e_coup_now
                e_free_tot = (e_quad_nxt + e_nl_nxt).sum(dim=-1) + e_coup_nxt
                denom = e_quad_now.detach().sum(dim=-1) + 0.05 * self.n_modes
                thermo_loss = (F.relu(e_free_tot - e_now_tot) / denom).mean()
            else:
                e_now = e_quad_now + e_nl_now
                e_free = e_quad_nxt + e_nl_nxt
                thermo_loss = (F.relu(e_free - e_now) / (e_quad_now.detach() + 0.05)).mean()

            # Quantum-inspired phase-space norm + scale-invariant Pearson corr² mode decorrelation
            if self.n_modes > 1 and B * T >= 8:
                u_flat = u_state_f.reshape(-1, self.n_modes)
                u_centered = u_flat - u_flat.mean(dim=0, keepdim=True)
                u_std_flat = torch.sqrt(u_centered.pow(2).mean(dim=0, keepdim=True) + 1e-4)
                u_normed = u_centered / u_std_flat
                corr = (u_normed.T @ u_normed) / float(u_flat.shape[0])
                off_diag = corr - torch.diag(torch.diag(corr))
                self._last_off_corr = off_diag.abs().detach()
                decorr_loss = off_diag.pow(2).sum() / float(self.n_modes * (self.n_modes - 1))
            else:
                self._last_off_corr = None
                decorr_loss = u_state_f.new_zeros(())

            v_step = v_state_f * self.dyn_dt
            radius = torch.sqrt(u_state_f.pow(2) + v_step.pow(2) + 1e-6)
            norm_loss = F.relu(radius - 1.2).pow(2).mean() + 0.1 * (radius - 0.70).pow(2).mean()
            quantum_loss = decorr_loss + norm_loss

        return hat_u_f, residual, aux_loss, thermo_loss, quantum_loss


# ---------------------------------------------------------------------------
# Hierarchical Resonant Block
# ---------------------------------------------------------------------------

class HierarchicalResonantBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_scales: int = 3,
        max_kernel_len: Optional[int] = None,
        mlp_mult: int = 4,
        conv_mode: str = "auto",
        dropout: float = 0.1,
        use_adaptive: bool = True,
        use_short_conv: bool = True,
        log_gamma_scale: float = 2.0,
        use_block_coupling: bool = False,
        u1_block_coupling: bool = False,
        modern_blocks: bool = False,
        controller_bottleneck: bool = False,
        compile_scan: bool = False,
    ):
        super().__init__()
        norm_cls = RMSNorm if modern_blocks else nn.LayerNorm
        self.norm1 = norm_cls(d_model)
        self.mixer = HierarchicalCausalResonantMixer(
            d_model=d_model,
            n_scales=n_scales,
            max_kernel_len=max_kernel_len,
            conv_mode=conv_mode,
            use_short_conv=use_short_conv,
            use_block_coupling=use_block_coupling,
            u1_block_coupling=u1_block_coupling,
            compile_scan=compile_scan,
        )
        self.resid_drop = nn.Dropout(dropout)
        self.norm2 = norm_cls(d_model)
        if modern_blocks:
            sw_hidden = max(64, int(round((2.0 * d_model * mlp_mult / 3.0) / 64.0)) * 64)
            self.mlp = SwiGLU(d_model, sw_hidden, dropout=dropout)
        else:
            self.mlp = nn.Sequential(
                nn.Linear(d_model, d_model * mlp_mult),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_model * mlp_mult, d_model),
            )
        ctrl_hidden = max(64, d_model // 4) if controller_bottleneck else None
        self.adapt = (
            AdaptivePhysicsController(
                d_model, n_scales=n_scales, log_gamma_scale=log_gamma_scale,
                hidden_dim=ctrl_hidden,
            )
            if use_adaptive
            else None
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h_norm = self.norm1(x)
        mod = self.adapt(h_norm) if self.adapt is not None else None
        x = x + self.resid_drop(self.mixer(h_norm, modulation=mod))
        x = x + self.resid_drop(self.mlp(self.norm2(x)))
        return x

    def forward_with_state(
        self,
        x: torch.Tensor,
        state: Optional[Tuple[torch.Tensor, ...]] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]]:
        h_norm = self.norm1(x)
        mod = self.adapt(h_norm) if self.adapt is not None else None
        m_out, next_state = self.mixer.forward_with_state(
            h_norm, state=state, modulation=mod
        )
        x = x + self.resid_drop(m_out)
        x = x + self.resid_drop(self.mlp(self.norm2(x)))
        return x, next_state

    def init_state(
        self,
        batch_size: int,
        device: torch.device,
        dtype: Optional[torch.dtype] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        return self.mixer.init_state(batch_size, device, dtype)

    def step(
        self,
        x_t: torch.Tensor,
        state: Optional[Tuple[torch.Tensor, ...]] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]]:
        h_norm = self.norm1(x_t)
        mod = self.adapt(h_norm) if self.adapt is not None else None
        m_out, next_state = self.mixer.step(h_norm, state=state, modulation=mod)
        x_t = x_t + self.resid_drop(m_out)
        x_t = x_t + self.resid_drop(self.mlp(self.norm2(x_t)))
        return x_t, next_state


class CausalAttentionBlock(nn.Module):
    """
    Hybrid causal self-attention block with QK-LayerNorm, Rotary Position Embeddings (RoPE),
    PyTorch SDPA, and KV-cache support for exact prefill and incremental step generation.
    Pairs with HierarchicalResonantBlock to add exact in-context associative recall.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int = 4,
        mlp_mult: int = 4,
        dropout: float = 0.1,
        modern_blocks: bool = False,
    ):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads}).")
        head_dim = d_model // n_heads
        if head_dim % 2 != 0:
            raise ValueError(f"head_dim ({head_dim}) must be even for RoPE.")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.attn_drop_p = dropout

        norm_cls = RMSNorm if modern_blocks else nn.LayerNorm
        self.norm1 = norm_cls(d_model)
        self.qkv_proj = nn.Linear(d_model, 3 * d_model)
        self.q_norm = norm_cls(head_dim)
        self.k_norm = norm_cls(head_dim)
        self.out_proj = nn.Linear(d_model, d_model)
        self.resid_drop = nn.Dropout(dropout)

        inv_freq = 1.0 / (
            10000.0 ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

        self.norm2 = norm_cls(d_model)
        if modern_blocks:
            sw_hidden = max(64, int(round((2.0 * d_model * mlp_mult / 3.0) / 64.0)) * 64)
            self.mlp = SwiGLU(d_model, sw_hidden, dropout=dropout)
        else:
            self.mlp = nn.Sequential(
                nn.Linear(d_model, d_model * mlp_mult),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_model * mlp_mult, d_model),
            )

    def init_state(
        self,
        batch_size: int,
        device: torch.device,
        dtype: Optional[torch.dtype] = None,
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        return None

    def _apply_rope(self, x: torch.Tensor, pos_offset: int = 0) -> torch.Tensor:
        # x: (B, H, T, head_dim)
        T = x.shape[2]
        pos = torch.arange(pos_offset, pos_offset + T, device=x.device, dtype=torch.float32)
        freqs = torch.outer(pos, self.inv_freq.to(device=x.device, dtype=torch.float32))
        cos = freqs.cos().view(1, 1, T, self.head_dim // 2).to(dtype=x.dtype)
        sin = freqs.sin().view(1, 1, T, self.head_dim // 2).to(dtype=x.dtype)
        half = self.head_dim // 2
        x1 = x[..., :half]
        x2 = x[..., half:]
        return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)

    def _project_qkv(
        self, h_norm: torch.Tensor, pos_offset: int = 0
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, _ = h_norm.shape
        qkv = self.qkv_proj(h_norm).view(B, T, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        v = v.transpose(1, 2)
        q = self._apply_rope(self.q_norm(q.transpose(1, 2)), pos_offset=pos_offset).to(v.dtype)
        k = self._apply_rope(self.k_norm(k.transpose(1, 2)), pos_offset=pos_offset).to(v.dtype)
        return q, k, v

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        if T == 0:
            return x
        q, k, v = self._project_qkv(self.norm1(x), pos_offset=0)
        drop_p = self.attn_drop_p if self.training else 0.0
        attn_out = F.scaled_dot_product_attention(q, k, v, dropout_p=drop_p, is_causal=True)
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, T, self.d_model)
        x = x + self.resid_drop(self.out_proj(attn_out))
        x = x + self.resid_drop(self.mlp(self.norm2(x)))
        return x

    def forward_with_state(
        self,
        x: torch.Tensor,
        state: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        B, T, _ = x.shape
        if T == 0:
            return x, state
        pos_offset = 0 if state is None else state[0].shape[2]
        q, k, v = self._project_qkv(self.norm1(x), pos_offset=pos_offset)
        drop_p = self.attn_drop_p if self.training else 0.0

        if state is not None:
            k = torch.cat([state[0], k], dim=2)
            v = torch.cat([state[1], v], dim=2)
            if T == 1:
                attn_out = F.scaled_dot_product_attention(
                    q, k, v, dropout_p=drop_p, is_causal=False
                )
            else:
                mask = torch.tril(
                    torch.ones(T, pos_offset + T, device=x.device, dtype=torch.bool),
                    diagonal=pos_offset,
                )
                attn_out = F.scaled_dot_product_attention(
                    q, k, v, attn_mask=mask, dropout_p=drop_p, is_causal=False
                )
        else:
            attn_out = F.scaled_dot_product_attention(q, k, v, dropout_p=drop_p, is_causal=True)

        attn_out = attn_out.transpose(1, 2).contiguous().view(B, T, self.d_model)
        x = x + self.resid_drop(self.out_proj(attn_out))
        x = x + self.resid_drop(self.mlp(self.norm2(x)))
        return x, (k, v)

    def step(
        self,
        x_t: torch.Tensor,
        state: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        B, _ = x_t.shape
        pos_offset = 0 if state is None else state[0].shape[2]
        q, k, v = self._project_qkv(self.norm1(x_t).unsqueeze(1), pos_offset=pos_offset)
        if state is not None:
            k = torch.cat([state[0], k], dim=2)
            v = torch.cat([state[1], v], dim=2)
        drop_p = self.attn_drop_p if self.training else 0.0
        attn_out = F.scaled_dot_product_attention(q, k, v, dropout_p=drop_p, is_causal=False)
        attn_out = attn_out.squeeze(1).contiguous().view(B, self.d_model)
        x_t = x_t + self.resid_drop(self.out_proj(attn_out))
        x_t = x_t + self.resid_drop(self.mlp(self.norm2(x_t)))
        return x_t, (k, v)


# ---------------------------------------------------------------------------
# Full Model
# ---------------------------------------------------------------------------

class RawResonantPINNLM(nn.Module):
    """
    Byte-level language model combining:
      - CausalByteStem
      - Stacked HierarchicalResonantBlock (multi-scale adaptive IIR)
      - LearnedDynamicsHead (equation discovery + PINN + thermo + quantum)
      - Closed-loop trajectory feedback
      - Exact recurrent generation
    """

    def __init__(
        self,
        d_model: int = 192,
        n_layers: int = 4,
        n_scales: int = 3,
        max_kernel_len: Optional[int] = None,
        pinn_hidden: int = 64,
        dt: float = 0.05,
        conv_mode: str = "auto",
        dropout: float = 0.1,
        use_adaptive: bool = True,
        use_short_conv: bool = True,
        attn_every: int = 3,
        attn_heads: int = 4,
        use_feedback: bool = True,
        adaptive_every: int = 1,
        log_gamma_scale: float = 2.0,
        pinn_modes: int = 1,
        n_operators: int = 8,
        use_mode_coupling: bool = True,
        use_block_coupling: bool = True,
        u1_block_coupling: bool = False,
        use_wave_tap: bool = True,
        norm_wave_tap: bool = False,
        modern_blocks: bool = False,
        multiscale_stem: bool = False,
        controller_bottleneck: bool = False,
        delta_feedback: bool = False,
        free_dynamics_bounds: bool = False,
        ortho_ops: bool = False,
        compile_scan: bool = False,
    ):
        super().__init__()
        self.vocab_size = 256
        self.dt = dt
        self.n_scales = n_scales
        self.use_adaptive = use_adaptive
        self.use_short_conv = use_short_conv
        self.attn_every = attn_every
        self.attn_heads = attn_heads
        self.use_feedback = use_feedback
        self.adaptive_every = adaptive_every
        self.log_gamma_scale = log_gamma_scale
        self.pinn_modes = pinn_modes
        self.n_operators = n_operators
        self.use_mode_coupling = use_mode_coupling
        self.use_block_coupling = bool(use_block_coupling) and (n_scales > 1)
        self.u1_block_coupling = bool(u1_block_coupling) and self.use_block_coupling
        self.use_wave_tap = bool(use_wave_tap) and self.use_block_coupling
        self.norm_wave_tap = bool(norm_wave_tap) and self.use_wave_tap
        self.modern_blocks = bool(modern_blocks)
        self.multiscale_stem = bool(multiscale_stem)
        self.controller_bottleneck = bool(controller_bottleneck)
        self.delta_feedback = bool(delta_feedback)
        self.free_dynamics_bounds = bool(free_dynamics_bounds)
        self.ortho_ops = bool(ortho_ops)
        self.byte_embed = nn.Embedding(self.vocab_size, d_model)
        self.stem = CausalByteStem(d_model=d_model, kernel_size=4, multiscale=self.multiscale_stem)
        self.embed_drop = nn.Dropout(dropout)

        blocks: List[nn.Module] = []
        res_idx = 0
        for i in range(n_layers):
            is_attn = attn_every > 0 and (
                ((i + 1) % attn_every == 0)
                or (n_layers < attn_every and i == n_layers - 1)
            )
            if is_attn:
                blocks.append(
                    CausalAttentionBlock(
                        d_model=d_model,
                        n_heads=attn_heads,
                        dropout=dropout,
                        modern_blocks=self.modern_blocks,
                    )
                )
            else:
                block_adaptive = use_adaptive and (
                    adaptive_every <= 1 or (res_idx % adaptive_every == 0)
                )
                blocks.append(
                    HierarchicalResonantBlock(
                        d_model=d_model,
                        n_scales=n_scales,
                        max_kernel_len=max_kernel_len,
                        conv_mode=conv_mode,
                        dropout=dropout,
                        use_adaptive=block_adaptive,
                        use_short_conv=use_short_conv,
                        log_gamma_scale=log_gamma_scale,
                        use_block_coupling=self.use_block_coupling,
                        u1_block_coupling=self.u1_block_coupling,
                        modern_blocks=self.modern_blocks,
                        controller_bottleneck=self.controller_bottleneck,
                        compile_scan=compile_scan,
                    )
                )
                res_idx += 1
        self.blocks = nn.ModuleList(blocks)
        self.norm_out = RMSNorm(d_model) if self.modern_blocks else nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, self.vocab_size)
        n_res_coupled = sum(
            1 for b in self.blocks
            if isinstance(b, HierarchicalResonantBlock) and b.mixer.use_block_coupling
        )
        self.wave_tap_dim = (n_res_coupled * 2 * n_scales) if self.use_wave_tap else 0
        for b in self.blocks:
            if isinstance(b, HierarchicalResonantBlock) and b.mixer.use_block_coupling:
                b.mixer.emit_wave_tap = self.wave_tap_dim > 0

        self.dynamics = LearnedDynamicsHead(
            d_model=d_model,
            hidden_dim=pinn_hidden,
            n_operators=n_operators,
            n_modes=pinn_modes,
            use_mode_coupling=use_mode_coupling,
            wave_tap_dim=self.wave_tap_dim,
            n_scales=n_scales,
            norm_wave_tap=self.norm_wave_tap,
            delta_feedback=self.delta_feedback,
            free_bounds=self.free_dynamics_bounds,
            ortho_ops=self.ortho_ops,
        )

    def _collect_wave_taps(self) -> Optional[torch.Tensor]:
        if self.wave_tap_dim <= 0:
            return None
        taps: List[torch.Tensor] = []
        for block in self.blocks:
            if isinstance(block, HierarchicalResonantBlock) and block.mixer.emit_wave_tap:
                tap = block.mixer._last_wave_tap
                block.mixer._last_wave_tap = None
                if tap is not None:
                    taps.append(tap)
        return torch.cat(taps, dim=-1) if taps else None

    def make_t_coord(
        self,
        batch_size: int,
        seq_len: int,
        device: torch.device,
        requires_grad: bool = True,
    ) -> torch.Tensor:
        t_1d = torch.arange(seq_len, device=device, dtype=torch.float32) * self.dt
        coord = t_1d.view(1, seq_len, 1).expand(batch_size, seq_len, 1).clone()
        return coord.requires_grad_(requires_grad)

    def compute_oscillator_coupling_loss(self) -> torch.Tensor:
        zeta_head, omega0_head = self.dynamics.physical_params()
        # Detach head targets so Scale-0 EMA drift can never drag dynamics modes to zeta=1
        zh = zeta_head.detach().reshape(-1, 1)
        wh = omega0_head.detach().reshape(-1, 1)
        dyn_dt = self.dynamics.dyn_dt
        layer_losses: List[torch.Tensor] = []
        for block in self.blocks:
            if not isinstance(block, HierarchicalResonantBlock):
                continue
            gamma, omega, _ = block.mixer.get_physical_params()
            # Couple only fast Scale 0 so slow scales (s >= 1) preserve long-range memory
            couple_dim = block.mixer.d_scale if self.n_scales > 1 else block.mixer.d_model
            gamma_c = gamma[:couple_dim]
            omega_c = omega[:couple_dim]
            mag = torch.sqrt(gamma_c.pow(2) + omega_c.pow(2) + 1e-8)
            omega0_bank = (mag / dyn_dt).reshape(1, -1)
            zeta_bank = (gamma_c / mag).reshape(1, -1)
            d2 = (zeta_bank - zh).pow(2) + ((omega0_bank - wh) / (wh + 1.0)).pow(2)
            w = F.softmax(-d2.detach() / 0.1, dim=-1)
            layer_losses.append((w * d2).sum(dim=-1).mean())
        if not layer_losses:
            return zeta_head.new_zeros(())
        return torch.stack(layer_losses).mean()

    def forward(
        self,
        raw_bytes: torch.Tensor,
        t_coord: Optional[torch.Tensor] = None,
        compute_residual: bool = True,
        bidirectional_physics: bool = True,
        coeff_sparsity: float = 0.0002,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
    ]:
        # t_coord is unused by the discrete symplectic-Euler head; kept in signature for compatibility

        x_raw = self.byte_embed(raw_bytes)
        h = self.embed_drop(self.stem(x_raw))
        for block in self.blocks:
            h = block(h)
        wave_taps = self._collect_wave_taps()
        h = self.norm_out(h)

        u_state, v_state, err_u, hat_u_next = self.dynamics.compute_phase_space_rollout(
            h, x_raw, wave_taps=wave_taps
        )
        h_coupled = (
            self.dynamics.couple_hidden(h, u_state, v_state, err_u, hat_u_next)
            if self.use_feedback
            else h
        )
        logits = self.lm_head(h_coupled)

        u_field, residual, aux_loss, thermo_loss, quantum_loss = (
            self.dynamics.forward_with_residual(
                h,
                t_coord,
                dt=self.dt,
                compute_residual=compute_residual,
                bidirectional=bidirectional_physics,
                u_state=u_state,
                v_state=v_state,
                x_raw=x_raw,
                hat_u_next=hat_u_next,
                coeff_sparsity=coeff_sparsity,
            )
        )
        return logits, u_field, residual, aux_loss, thermo_loss, quantum_loss

    def init_state(
        self,
        batch_size: int,
        device: torch.device,
        dtype: Optional[torch.dtype] = None,
    ) -> Dict[str, object]:
        if dtype is None:
            dtype = self.byte_embed.weight.dtype
        return {
            "stem": self.stem.init_state(batch_size, device, dtype),
            "blocks": [block.init_state(batch_size, device, dtype) for block in self.blocks],
            "prev_u_state": torch.zeros(batch_size, self.dynamics.n_modes, device=device, dtype=torch.float32),
            "prev_hat_u": torch.zeros(batch_size, self.dynamics.n_modes, device=device, dtype=torch.float32),
        }

    def prefill(
        self,
        raw_bytes: torch.Tensor,
        state: Optional[Dict[str, object]] = None,
    ) -> Tuple[torch.Tensor, Dict[str, object]]:
        B, T = raw_bytes.shape
        if state is None:
            state = self.init_state(B, raw_bytes.device)
        if T == 0:
            empty_logits = torch.empty(
                B, 0, self.vocab_size,
                device=raw_bytes.device,
                dtype=self.lm_head.weight.dtype,
            )
            return empty_logits, state

        x = self.byte_embed(raw_bytes)
        h, next_stem = self.stem.forward_with_state(x, state=state["stem"])
        h = self.embed_drop(h)
        next_blocks: List[object] = []
        for block, b_state in zip(self.blocks, state["blocks"]):
            h, next_b = block.forward_with_state(h, state=b_state)
            next_blocks.append(next_b)
        wave_taps = self._collect_wave_taps()
        h = self.norm_out(h)

        u_state, v_state, err_u, hat_u_next = self.dynamics.compute_phase_space_rollout(
            h, x, initial_u_state=state["prev_u_state"], initial_hat_u=state["prev_hat_u"],
            wave_taps=wave_taps,
        )
        h_coupled = (
            self.dynamics.couple_hidden(h, u_state, v_state, err_u, hat_u_next)
            if self.use_feedback
            else h
        )
        logits = self.lm_head(h_coupled)

        next_state: Dict[str, object] = {
            "stem": next_stem,
            "blocks": next_blocks,
            "prev_u_state": u_state[:, -1, :],
            "prev_hat_u": hat_u_next[:, -1, :],
        }
        return logits, next_state

    def step(
        self,
        byte_token: torch.Tensor,
        state: Optional[Dict[str, object]] = None,
    ) -> Tuple[torch.Tensor, Dict[str, object]]:
        if byte_token.dim() == 2 and byte_token.shape[1] == 1:
            byte_token = byte_token.squeeze(1)
        B = byte_token.shape[0]
        if state is None:
            state = self.init_state(B, byte_token.device)

        x_t = self.byte_embed(byte_token)
        h_t, next_stem = self.stem.step(x_t, state=state["stem"])
        h_t = self.embed_drop(h_t)
        next_blocks: List[object] = []
        for block, b_state in zip(self.blocks, state["blocks"]):
            h_t, next_b = block.step(h_t, state=b_state)
            next_blocks.append(next_b)
        wave_taps_t = self._collect_wave_taps()
        h_t = self.norm_out(h_t)

        u_t, v_t, err_u_t, hat_u_next, next_prev_u, next_prev_hat = (
            self.dynamics.step_phase_space_rollout(
                h_t, x_t, state["prev_u_state"], state["prev_hat_u"],
                wave_taps_t=wave_taps_t,
            )
        )
        h_coupled = (
            self.dynamics.couple_hidden(h_t, u_t, v_t, err_u_t, hat_u_next)
            if self.use_feedback
            else h_t
        )
        logits_t = self.lm_head(h_coupled)

        next_state: Dict[str, object] = {
            "stem": next_stem,
            "blocks": next_blocks,
            "prev_u_state": next_prev_u,
            "prev_hat_u": next_prev_hat,
        }
        return logits_t, next_state

    @staticmethod
    def _sample_next_token(
        logits: torch.Tensor,
        temperature: float,
        top_k: int,
        top_p: float,
        repetition_penalty: float,
        recent_tokens: Optional[torch.Tensor],
        max_ws_run: int = 2,
    ) -> torch.Tensor:
        logits = logits.float()
        if max_ws_run > 0 and recent_tokens is not None and recent_tokens.numel() >= max_ws_run:
            tail = recent_tokens[-max_ws_run:]
            run_32 = (tail == 32).all()
            run_10 = (tail == 10).all()
            run_13 = (tail == 13).all()
            any_ws_run = run_32 | run_10 | run_13
            neg_inf = logits.new_full((), float("-inf"))
            logits = logits.clone()
            logits[32] = torch.where(run_32, neg_inf, logits[32])
            logits[10] = torch.where(run_10, neg_inf, logits[10])
            logits[13] = torch.where(any_ws_run, neg_inf, logits[13])

        if repetition_penalty > 1.0 and recent_tokens is not None and recent_tokens.numel() > 0:
            seen = torch.zeros_like(logits, dtype=torch.bool)
            seen.scatter_(0, recent_tokens, True)
            penalized = torch.where(
                logits < 0, logits * repetition_penalty, logits / repetition_penalty
            )
            logits = torch.where(seen, penalized, logits)

        if temperature <= 1e-6:
            return torch.argmax(logits).unsqueeze(0)

        scaled = logits / temperature
        if top_k > 0 and top_k < scaled.numel():
            kth = torch.topk(scaled, top_k).values[-1]
            scaled = scaled.masked_fill(scaled < kth, float("-inf"))

        if 0.0 < top_p < 1.0:
            sorted_logits, sorted_idx = torch.sort(scaled, descending=True)
            probs_sorted = F.softmax(sorted_logits, dim=-1)
            cum_probs = torch.cumsum(probs_sorted, dim=-1)
            remove_sorted = (cum_probs - probs_sorted) > top_p
            remove_sorted[0] = False
            sorted_logits = sorted_logits.masked_fill(remove_sorted, float("-inf"))
            scaled = torch.empty_like(scaled).scatter_(0, sorted_idx, sorted_logits)

        probs = F.softmax(scaled, dim=-1)
        return torch.multinomial(probs, num_samples=1)

    @staticmethod
    def _apply_ngram_penalty(
        logits: torch.Tensor,
        history: bytearray,
        ngram_penalty: float,
    ) -> torch.Tensor:
        if ngram_penalty <= 0.0 or len(history) < 6:
            return logits
        recent = bytes(history[-512:])
        pen: Optional[List[float]] = None
        end_limit = len(recent) - 1
        for n, mult in ((11, 1.0), (15, 2.0), (21, 4.0)):
            if len(recent) < n:
                continue
            prefix = recent[-(n - 1) :]
            start = 0
            while True:
                idx = recent.find(prefix, start, end_limit)
                if idx == -1:
                    break
                if pen is None:
                    pen = [0.0] * 256
                b = recent[idx + n - 1]
                pen[b] = min(pen[b] + ngram_penalty * mult, 16.0 * mult)
                start = idx + 1
        short_win = recent[-48:]
        short_end = len(short_win) - 1
        for n, mult in ((6, 0.75), (8, 1.0)):
            if len(short_win) < n:
                continue
            prefix = short_win[-(n - 1) :]
            if prefix[:1] not in b" \n\t-":
                continue
            start = 0
            while True:
                idx = short_win.find(prefix, start, short_end)
                if idx == -1:
                    break
                if pen is None:
                    pen = [0.0] * 256
                b = short_win[idx + n - 1]
                pen[b] = min(pen[b] + ngram_penalty * mult, 8.0 * mult)
                start = idx + 1
        if pen is None:
            return logits
        return logits - torch.tensor(pen, device=logits.device, dtype=logits.dtype)

    @torch.inference_mode()
    def generate_bytes(
        self,
        prompt_bytes: bytes,
        max_new_bytes: int = 120,
        temperature: float = 0.8,
        top_k: int = 0,
        top_p: float = 0.92,
        repetition_penalty: float = 1.0,
        max_ws_run: int = 2,
        ngram_penalty: float = 2.0,
        device: Optional[torch.device] = None,
    ) -> bytes:
        self.eval()
        if device is None:
            device = next(self.parameters()).device
        seq = list(prompt_bytes)
        if not seq:
            seq = [ord("a")]
        if max_new_bytes <= 0:
            return bytes(seq)

        prompt_tensor = torch.tensor(seq, dtype=torch.long, device=device).unsqueeze(0)
        logits, state = self.prefill(prompt_tensor)
        next_logits = logits[0, -1]

        keep_tail = max(256, max_ws_run)
        recent_buf = prompt_tensor[0, -keep_tail:]
        history_bytes = bytearray(seq[-512:])
        generated_tokens: List[torch.Tensor] = []
        for idx in range(max_new_bytes):
            step_cand = self._apply_ngram_penalty(next_logits, history_bytes, ngram_penalty)
            tok = self._sample_next_token(
                step_cand,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
                recent_tokens=recent_buf,
                max_ws_run=max_ws_run,
            )
            generated_tokens.append(tok)
            if idx + 1 < max_new_bytes:
                if ngram_penalty > 0.0:
                    history_bytes.append(int(tok.item()))
                    if len(history_bytes) > 512:
                        del history_bytes[:-512]
                if repetition_penalty > 1.0 or max_ws_run > 0:
                    recent_buf = torch.cat([recent_buf, tok])[-keep_tail:]
                step_logits, state = self.step(tok, state=state)
                next_logits = step_logits[0]
        if generated_tokens:
            seq.extend(torch.cat(generated_tokens).cpu().tolist())
        return bytes(seq)


# ---------------------------------------------------------------------------
# Data utilities (full original)
# ---------------------------------------------------------------------------

def split_corpus_blocks(
    tensor_data: torch.Tensor,
    seq_len: int,
    val_fraction: float = 0.1,
    seed: int = 42,
) -> Tuple[torch.Tensor, torch.Tensor]:
    total = tensor_data.numel()
    if not (0.0 < val_fraction < 1.0):
        raise ValueError(f"val_fraction must be in (0, 1), got {val_fraction}.")
    if seq_len < 1:
        raise ValueError(f"seq_len must be >= 1, got {seq_len}.")
    min_block = seq_len + 1
    if total < 2 * min_block:
        raise ValueError(
            f"Corpus too short ({total} bytes) for an independent train/validation split "
            f"with seq_len={seq_len}; need at least {2 * min_block} bytes. "
            "Increase the corpus or reduce --seq-len. Training and validation are never aliased."
        )
    block_size = min(total // 2, max(min_block, total // 20))
    n_blocks = total // block_size
    usable = tensor_data[: n_blocks * block_size].view(n_blocks, block_size)
    gen = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n_blocks, generator=gen)
    n_val = max(1, int(round(n_blocks * val_fraction)))
    n_val = min(n_val, n_blocks - 1)
    val_blocks = usable[perm[:n_val]].contiguous()
    train_blocks = usable[perm[n_val:]].contiguous()
    return train_blocks, val_blocks


def get_batch(
    data: torch.Tensor, batch_size: int, seq_len: int, device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor]:
    data_2d = data.unsqueeze(0) if data.dim() == 1 else data
    n_blocks, block_len = data_2d.shape
    n_starts = block_len - seq_len
    if n_starts <= 0:
        raise ValueError(
            f"Block length too short ({block_len}) for seq_len={seq_len}."
        )
    data_dev = data_2d.device
    block_ids = torch.randint(0, n_blocks, (batch_size,), device=data_dev)
    starts = torch.randint(0, n_starts, (batch_size,), device=data_dev)
    offsets = torch.arange(seq_len + 1, device=data_dev).unsqueeze(0)
    batch = data_2d[block_ids.unsqueeze(1), starts.unsqueeze(1) + offsets].to(
        device=device, dtype=torch.long
    )
    return batch[:, :-1], batch[:, 1:]


@torch.no_grad()
def estimate_val_bpc(
    model: RawResonantPINNLM,
    val_data: torch.Tensor,
    batch_size: int,
    seq_len: int,
    device: torch.device,
    eval_windows: int = 128,
    use_amp: bool = False,
) -> float:
    was_training = model.training
    model.eval()
    val_2d = val_data.unsqueeze(0) if val_data.dim() == 1 else val_data
    n_blocks, block_len = val_2d.shape
    n_starts = block_len - seq_len
    if n_starts <= 0:
        raise ValueError("Validation block too short")

    data_dev = val_2d.device
    total_windows = n_blocks * n_starts
    target_windows = min(total_windows, eval_windows)
    if target_windows == total_windows:
        indices = torch.arange(total_windows, device=data_dev, dtype=torch.long)
    else:
        indices = (
            torch.arange(target_windows, device=data_dev, dtype=torch.long)
            * total_windows
            // target_windows
        )

    offsets = torch.arange(seq_len + 1, device=data_dev).unsqueeze(0)
    total_nats = 0.0
    total_samples = 0
    for offset in range(0, indices.numel(), batch_size):
        flat_idx = indices[offset : offset + batch_size]
        b = torch.div(flat_idx, n_starts, rounding_mode="floor")
        s = flat_idx % n_starts
        batch = val_2d[b.unsqueeze(1), s.unsqueeze(1) + offsets].to(
            device=device, dtype=torch.long
        )
        x, y = batch[:, :-1], batch[:, 1:]
        amp_ctx = (
            torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
            if use_amp
            else nullcontext()
        )
        with amp_ctx:
            logits, *_ = model(x, t_coord=None, compute_residual=False)
        ce = F.cross_entropy(logits.float().reshape(-1, 256), y.reshape(-1))
        n_cur = flat_idx.numel()
        total_nats += ce.item() * n_cur
        total_samples += n_cur

    if was_training:
        model.train()
    mean_nats = total_nats / max(1, total_samples)
    return mean_nats / math.log(2.0)


def get_lr_multiplier(step: int, total_steps: int, warmup_steps: int) -> float:
    if warmup_steps > 0 and step <= warmup_steps:
        return step / float(warmup_steps)
    if total_steps <= warmup_steps:
        return 1.0
    progress = (step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    progress = min(max(progress, 0.0), 1.0)
    return 0.5 * (1.0 + math.cos(math.pi * progress))


def resumed_lr_multiplier(local_step: int, additional_steps: int) -> float:
    """Cosine continuation that preserves the checkpoint LR on its first step."""
    if additional_steps <= 1:
        return 1.0
    progress = (local_step - 1) / float(additional_steps - 1)
    progress = min(max(progress, 0.0), 1.0)
    return 0.5 * (1.0 + math.cos(math.pi * progress))


def clip_grad_norm_or_raise(
    parameters, max_norm: float, step: Optional[int] = None
) -> torch.Tensor:
    """Clip gradients, refusing to continue if their global norm is non-finite."""
    try:
        norm = torch.nn.utils.clip_grad_norm_(
            parameters, max_norm, error_if_nonfinite=True
        )
    except RuntimeError as exc:
        where = f" at training step {step}" if step is not None else ""
        raise FloatingPointError(
            f"Non-finite gradient norm{where}; optimizer update was not applied."
        ) from exc
    if not bool(torch.isfinite(norm).item()):
        where = f" at training step {step}" if step is not None else ""
        raise FloatingPointError(
            f"Non-finite gradient norm{where}; optimizer update was not applied."
        )
    return norm


@torch.no_grad()
def project_resonant_frequencies_(model: nn.Module) -> None:
    """Keep stored resonator angular frequencies in the principal Nyquist band."""
    for module in model.modules():
        if isinstance(module, HierarchicalCausalResonantMixer):
            module.omega.copy_(
                torch.remainder(module.omega + math.pi, 2.0 * math.pi) - math.pi
            )


def _atomic_torch_save(payload: dict, path: str) -> None:
    """Write a checkpoint via a sibling temporary file to avoid partial saves."""
    if not path:
        return
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    temporary = path + f".tmp.{os.getpid()}"
    try:
        torch.save(payload, temporary)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            try:
                os.remove(temporary)
            except OSError:
                pass


def _clean_pdf_whitespace(raw_bytes: bytes) -> bytes:
    raw_bytes = re.sub(rb"[ \t]{3,}", b" ", raw_bytes)
    raw_bytes = re.sub(rb"(?:\r?\n){3,}", b"\n\n", raw_bytes)
    return raw_bytes


def load_training_bytes(
    data_arg: str, clean_whitespace: bool = True
) -> Tuple[bytes, str]:
    if not data_arg:
        return DEFAULT_CORPUS.encode("utf-8"), "DEFAULT_CORPUS"

    raw_bytes: Optional[bytes] = None
    source = data_arg
    if os.path.isfile(data_arg):
        with open(data_arg, "rb") as f:
            raw_bytes = f.read()
    elif data_arg == "data.txt":
        script_dir = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else ""
        script_data = os.path.join(script_dir, "data.txt") if script_dir else ""
        if script_data and os.path.isfile(script_data):
            with open(script_data, "rb") as f:
                raw_bytes = f.read()
            source = script_data
        else:
            print("Notice: 'data.txt' not found; falling back to DEFAULT_CORPUS.")
            return DEFAULT_CORPUS.encode("utf-8"), "DEFAULT_CORPUS"
    else:
        raise FileNotFoundError(f"Training data file not found: {data_arg!r}")

    if clean_whitespace and raw_bytes:
        raw_bytes = _clean_pdf_whitespace(raw_bytes)
    return raw_bytes, source


def build_optimizer_param_groups(
    model: nn.Module, weight_decay: float
) -> Tuple[List[Dict[str, object]], int, int]:
    no_decay_names = {
        "raw_gamma", "omega", "phase", "raw_zeta", "raw_omega0",
        "raw_coeffs", "cross_scale", "raw_k_sym", "raw_g", "raw_k_block", "raw_g_block",
    }
    decay_params: List[nn.Parameter] = []
    no_decay_params: List[nn.Parameter] = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        leaf = name.rsplit(".", 1)[-1]
        if (
            param.ndim < 2
            or name.endswith(".bias")
            or "norm" in name.lower()
            or leaf in no_decay_names
        ):
            no_decay_params.append(param)
        else:
            decay_params.append(param)
    param_groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    n_decay = sum(p.numel() for p in decay_params)
    n_no_decay = sum(p.numel() for p in no_decay_params)
    return param_groups, n_decay, n_no_decay


# ---------------------------------------------------------------------------
# Self-tests (full suite adapted to)
# ---------------------------------------------------------------------------

def test_pinn_system_identification(
    zeta_true: float = 0.25,
    omega0_true: float = 2.0,
    c_duff_true: float = 0.30,
    steps: int = 1500,
    lr: float = 2e-2,
    seed: int = 42,
    device_str: str = "auto",
) -> None:
    device = select_device(device_str)
    torch.manual_seed(seed)
    T = 400
    dt = 0.05
    t_grid = torch.arange(T, device=device, dtype=torch.float32) * dt
    f_true = 2.5 * torch.sin(1.3 * t_grid) + 1.0 * torch.cos(2.9 * t_grid)

    # Generate true forced damped Duffing trajectory via exact symplectic Euler
    u_list: List[float] = []
    u_cur, v_cur = 0.0, 0.0
    f_cpu = f_true.cpu().tolist()
    for t in range(T):
        u_list.append(u_cur)
        a = (
            -2.0 * zeta_true * omega0_true * v_cur
            - (omega0_true ** 2) * u_cur
            - c_duff_true * (u_cur ** 3)
            + f_cpu[t]
        )
        v_cur = v_cur + dt * a
        u_cur = u_cur + dt * v_cur
    target_u = torch.tensor(u_list, device=device, dtype=torch.float32).view(1, T, 1)
    target_f = f_true.view(1, T, 1)
    dummy_h = torch.zeros(1, T, 3, device=device, dtype=torch.float32)

    head = LearnedDynamicsHead(d_model=3, n_operators=8, n_modes=1).to(device)
    opt = torch.optim.Adam([head.raw_zeta, head.raw_omega0, head.raw_coeffs], lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)

    def eval_pde() -> float:
        with torch.no_grad():
            _, res, _, _, _ = head.forward_with_residual(
                dummy_h, None, dt=dt, compute_residual=True,
                external_forcing=target_f, external_target=target_u,
            )
            assert res is not None
            return (res / (dt ** 2)).pow(2).mean().item()

    initial_pde = eval_pde()
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        _, res, sparsity, _, _ = head.forward_with_residual(
            dummy_h, None, dt=dt, compute_residual=True,
            external_forcing=target_f, external_target=target_u,
        )
        assert res is not None and sparsity is not None
        loss = (res / (dt ** 2)).pow(2).mean() + 20.0 * sparsity
        loss.backward()
        opt.step()
        sched.step()

    # Stage 2: threshold operator support, then refit selected terms with Adam (not STLSQ).
    with torch.no_grad():
        support = (head.coeffs().abs() >= 0.08).float()
        head.raw_coeffs.mul_(support)
    opt2 = torch.optim.Adam([head.raw_zeta, head.raw_omega0, head.raw_coeffs], lr=lr)
    sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=500)
    for _ in range(500):
        opt2.zero_grad(set_to_none=True)
        _, res, _, _, _ = head.forward_with_residual(
            dummy_h, None, dt=dt, compute_residual=True,
            external_forcing=target_f, external_target=target_u,
        )
        assert res is not None
        loss = (res / (dt ** 2)).pow(2).mean()
        loss.backward()
        if head.raw_coeffs.grad is not None:
            head.raw_coeffs.grad.mul_(support)
        opt2.step()
        sched2.step()

    final_pde = eval_pde()
    zeta_est, omega0_est = [p.item() for p in head.physical_params()]
    c_est = head.coeffs().detach().cpu().tolist()
    max_other = max(abs(v) for v in c_est[1:])
    assert final_pde < initial_pde * 1e-3, (
        f"PDE rollout residual did not drop enough: {initial_pde:.4e} -> {final_pde:.4e}"
    )
    assert abs(zeta_est - zeta_true) < 0.03, (
        f"zeta estimate out of tolerance: est={zeta_est:.4f}, true={zeta_true:.4f}"
    )
    assert abs(omega0_est - omega0_true) < 0.06, (
        f"omega0 estimate out of tolerance: est={omega0_est:.4f}, true={omega0_true:.4f}"
    )
    assert abs(c_est[0] - c_duff_true) < 0.06, (
        f"Duffing u^3 coeff out of tolerance: est={c_est[0]:.4f}, true={c_duff_true:.4f}"
    )
    assert max_other < 0.06, (
        f"Unused operator coeffs not pruned: {c_est}"
    )
    print(
        f"PASS: PINN Duffing system ID on {device} | "
        f"zeta {zeta_est:.4f} (true {zeta_true}) | "
        f"omega0 {omega0_est:.4f} (true {omega0_true}) | "
        f"c_u3 {c_est[0]:+.4f} (true {c_duff_true:+.2f}, max_other={max_other:.4f}) | "
        f"pde {initial_pde:.3e} -> {final_pde:.3e}"
    )


@_strict_fp32
def test_conv_equivalence(
    d_model: int = 96,
    n_scales: int = 3,
    batch_size: int = 3,
    seq_lengths: Tuple[int, ...] = (1, 7, 64, 256, 320),
    seeds: Tuple[int, ...] = (0, 42),
    device_str: str = "auto",
    compile_scan: bool = False,
    rtol: float = 1e-4,
    atol: float = 1e-4,
) -> None:
    """
    Verifies LTI conv1d == fft == parallel_scan == sequential_scan, AND verifies
    content-modulated LTV parallel_scan == sequential_scan with zero batch mixing.
    """
    device = select_device(device_str)
    max_diff = 0.0
    checked = 0

    for seed in seeds:
        torch.manual_seed(seed)
        ctrl = AdaptivePhysicsController(d_model, n_scales=n_scales).to(device)
        ctrl.eval()

        for T in seq_lengths:
            m_conv = HierarchicalCausalResonantMixer(
                d_model=d_model, n_scales=n_scales, conv_mode="conv1d"
            ).to(device)
            m_fft = HierarchicalCausalResonantMixer(
                d_model=d_model, n_scales=n_scales, conv_mode="fft"
            ).to(device)
            m_scan = HierarchicalCausalResonantMixer(
                d_model=d_model, n_scales=n_scales, conv_mode="scan"
            ).to(device)
            m_fft.load_state_dict(m_conv.state_dict())
            m_scan.load_state_dict(m_conv.state_dict())
            m_conv.eval()
            m_fft.eval()
            m_scan.eval()

            x = torch.randn(batch_size, T, d_model, device=device)
            with torch.no_grad():
                # 1) LTI parity (with per-block causal short_conv)
                y_conv = m_conv(x, modulation=None)
                y_fft = m_fft(x, modulation=None)
                y_pscan = m_scan(x, modulation=None)
                u, _ = m_scan._prepare_u(x, conv_state=None)
                y_seq, _ = m_scan._scan_causal(u, state=None, modulation=None)
                y_seq = m_scan._finalize_output(x, y_seq.transpose(1, 2))

                d_fft = (y_conv - y_fft).abs().max().item()
                d_pscan = (y_conv - y_pscan).abs().max().item()
                d_seq = (y_conv - y_seq).abs().max().item()
                max_diff = max(max_diff, d_fft, d_pscan, d_seq)
                checked += 3
                assert torch.allclose(y_conv, y_fft, rtol=rtol, atol=atol), f"LTI fft diff {d_fft:.3e}"
                assert torch.allclose(y_conv, y_pscan, rtol=rtol, atol=atol), f"LTI pscan diff {d_pscan:.3e}"
                assert torch.allclose(y_conv, y_seq, rtol=rtol, atol=atol), f"LTI seq diff {d_seq:.3e}"

                # 2) LTV parity: parallel associative scan vs reference sequential scan
                mod = ctrl(x)
                y_ltv_par, st_par = m_scan.forward_with_state(x, modulation=mod)
                y_ltv_seq, st_seq = m_scan._scan_causal(u, state=None, modulation=mod)
                y_ltv_seq = m_scan._finalize_output(x, y_ltv_seq.transpose(1, 2))

                d_ltv = (y_ltv_par - y_ltv_seq).abs().max().item()
                d_st = max(
                    (st_par[0] - st_seq[0]).abs().max().item(),
                    (st_par[1] - st_seq[1]).abs().max().item(),
                )
                max_diff = max(max_diff, d_ltv, d_st)
                checked += 2
                assert torch.allclose(y_ltv_par, y_ltv_seq, rtol=rtol, atol=atol), (
                    f"LTV parallel/seq mismatch (T={T}): diff={d_ltv:.3e}"
                )
                assert torch.allclose(st_par[0], st_seq[0], rtol=rtol, atol=atol) and torch.allclose(
                    st_par[1], st_seq[1], rtol=rtol, atol=atol
                ), f"LTV state mismatch (T={T}): diff={d_st:.3e}"

    if compile_scan and device.type == "cuda":
        torch.manual_seed(seeds[0])
        ctrl_c = AdaptivePhysicsController(d_model, n_scales=n_scales).to(device).eval()
        m_cscan = HierarchicalCausalResonantMixer(
            d_model=d_model, n_scales=n_scales, conv_mode="scan", compile_scan=True
        ).to(device).eval()
        x_c = torch.randn(batch_size, 512, d_model, device=device)
        with torch.no_grad():
            mod_c = ctrl_c(x_c)
            u_c, _ = m_cscan._prepare_u(x_c, conv_state=None)
            y_cpar, st_cpar = m_cscan.forward_with_state(x_c, modulation=mod_c)
            y_cseq, st_cseq = m_cscan._scan_causal(u_c, state=None, modulation=mod_c)
            y_cseq = m_cscan._finalize_output(x_c, y_cseq.transpose(1, 2))
        d_cy = (y_cpar - y_cseq).abs().max().item()
        d_cs = max(
            (st_cpar[0] - st_cseq[0]).abs().max().item(),
            (st_cpar[1] - st_cseq[1]).abs().max().item(),
        )
        max_diff = max(max_diff, d_cy, d_cs)
        checked += 2
        assert torch.allclose(y_cpar, y_cseq, rtol=rtol, atol=atol), (
            f"compiled scan y mismatch (T=512): diff={d_cy:.3e}"
        )
        assert torch.allclose(st_cpar[0], st_cseq[0], rtol=rtol, atol=atol) and torch.allclose(
            st_cpar[1], st_cseq[1], rtol=rtol, atol=atol
        ), f"compiled scan state mismatch (T=512): diff={d_cs:.3e}"

    # Verify per-block coupled complex wave scan == sequential step() loop (and compiled T=512 on CUDA)
    for use_cs in ([False, True] if (compile_scan and device.type == "cuda") else [False]):
        T_blk = 512 if use_cs else 64
        torch.manual_seed(seeds[0])
        ctrl_b = AdaptivePhysicsController(d_model, n_scales=n_scales).to(device).eval()
        m_blk = HierarchicalCausalResonantMixer(
            d_model=d_model, n_scales=n_scales, conv_mode="scan",
            use_block_coupling=True, compile_scan=use_cs,
        ).to(device).eval()
        x_b = torch.randn(batch_size, T_blk, d_model, device=device)
        with torch.no_grad():
            mod_b = ctrl_b(x_b)
            y_bpar, st_bpar = m_blk.forward_with_state(x_b, modulation=mod_b)
            st_bseq = m_blk.init_state(batch_size, device, x_b.dtype)
            ys_b = []
            for t in range(T_blk):
                mt = {k: v[:, t, ...] for k, v in mod_b.items()}
                yt, st_bseq = m_blk.step(x_b[:, t, :], state=st_bseq, modulation=mt)
                ys_b.append(yt)
            y_bseq = torch.stack(ys_b, dim=1)
        d_by = (y_bpar - y_bseq).abs().max().item()
        d_bs = max((st_bpar[i] - st_bseq[i]).abs().max().item() for i in range(4))
        max_diff = max(max_diff, d_by, d_bs)
        checked += 2
        assert torch.allclose(y_bpar, y_bseq, rtol=rtol, atol=atol), (
            f"coupled block scan y mismatch (compile={use_cs}, T={T_blk}): diff={d_by:.3e}"
        )
        assert all(torch.allclose(st_bpar[i], st_bseq[i], rtol=rtol, atol=atol) for i in range(4)), (
            f"coupled block scan state mismatch (compile={use_cs}, T={T_blk}): diff={d_bs:.3e}"
        )

    print(
        f"PASS: {checked} conv/FFT/associative-scan checks on {device} | "
        f"max_abs_diff={max_diff:.2e}"
    )


@_strict_fp32
def test_causality(
    d_model: int = 96,
    n_layers: int = 2,
    n_scales: int = 3,
    seq_len: int = 96,
    batch_size: int = 2,
    cutoffs: Tuple[int, ...] = (1, 16, 48, 80),
    seeds: Tuple[int, ...] = (0, 42),
    device_str: str = "auto",
    attn_every: int = 3,
    attn_heads: int = 4,
    log_gamma_scale: float = 2.0,
    pinn_modes: int = 1,
    use_block_coupling: bool = True,
    u1_block_coupling: bool = False,
    use_wave_tap: bool = True,
    norm_wave_tap: bool = False,
    modern_blocks: bool = False,
    multiscale_stem: bool = False,
    controller_bottleneck: bool = False,
    delta_feedback: bool = False,
    free_dynamics_bounds: bool = False,
    ortho_ops: bool = False,
    rtol: float = 1e-4,
    atol: float = 1e-5,
) -> None:
    device = select_device(device_str)
    checked = 0
    max_diff_seen = 0.0
    for mode in ("auto", "scan"):
        for seed in seeds:
            torch.manual_seed(seed)
            model = RawResonantPINNLM(
                d_model=d_model,
                n_layers=n_layers,
                n_scales=n_scales,
                conv_mode=mode,
                attn_every=attn_every,
                attn_heads=attn_heads,
                log_gamma_scale=log_gamma_scale,
                pinn_modes=pinn_modes,
                use_block_coupling=use_block_coupling,
                u1_block_coupling=u1_block_coupling,
                use_wave_tap=use_wave_tap,
                norm_wave_tap=norm_wave_tap,
                modern_blocks=modern_blocks,
                multiscale_stem=multiscale_stem,
                controller_bottleneck=controller_bottleneck,
                delta_feedback=delta_feedback,
                free_dynamics_bounds=free_dynamics_bounds,
                ortho_ops=ortho_ops,
            ).to(device)
            model.eval()
            x_orig = torch.randint(0, 256, (batch_size, seq_len), device=device, dtype=torch.long)
            logits_orig, u_orig, res_orig, _, _, _ = model(
                x_orig, t_coord=None, compute_residual=True
            )
            assert res_orig is not None
            for cutoff in cutoffs:
                if cutoff >= seq_len:
                    continue
                x_mut = x_orig.clone()
                future = torch.randint(0, 256, (batch_size, seq_len - cutoff), device=device)
                future = torch.where(future == x_mut[:, cutoff:], (future + 1) % 256, future)
                x_mut[:, cutoff:] = future
                logits_mut, u_mut, res_mut, _, _, _ = model(
                    x_mut, t_coord=None, compute_residual=True
                )
                assert res_mut is not None
                l_diff = (logits_orig[:, :cutoff] - logits_mut[:, :cutoff]).abs().max().item()
                u_diff = (u_orig[:, :cutoff] - u_mut[:, :cutoff]).abs().max().item()
                r_diff = (res_orig[:, :cutoff] - res_mut[:, :cutoff]).abs().max().item()
                max_diff_seen = max(max_diff_seen, l_diff, u_diff, r_diff)
                checked += 1
                assert torch.allclose(
                    logits_orig[:, :cutoff], logits_mut[:, :cutoff], rtol=rtol, atol=atol
                ), f"logits leak at cutoff={cutoff} (mode={mode}), diff={l_diff:.3e}"
                assert torch.allclose(
                    u_orig[:, :cutoff], u_mut[:, :cutoff], rtol=rtol, atol=atol
                ), f"u_field leak at cutoff={cutoff} (mode={mode}), diff={u_diff:.3e}"
                assert torch.allclose(
                    res_orig[:, :cutoff], res_mut[:, :cutoff], rtol=rtol, atol=atol
                ), f"residual leak at cutoff={cutoff} (mode={mode}), diff={r_diff:.3e}"
    print(
        f"PASS: {checked} causality checks on {device} | max_prefix_diff={max_diff_seen:.2e}"
    )


@_strict_fp32
def test_recurrent_equivalence(
    d_model: int = 96,
    n_layers: int = 2,
    n_scales: int = 3,
    seq_len: int = 320,
    batch_size: int = 2,
    seeds: Tuple[int, ...] = (0, 42),
    device_str: str = "auto",
    attn_every: int = 3,
    attn_heads: int = 4,
    log_gamma_scale: float = 2.0,
    pinn_modes: int = 1,
    use_block_coupling: bool = True,
    u1_block_coupling: bool = False,
    use_wave_tap: bool = True,
    norm_wave_tap: bool = False,
    modern_blocks: bool = False,
    multiscale_stem: bool = False,
    controller_bottleneck: bool = False,
    delta_feedback: bool = False,
    free_dynamics_bounds: bool = False,
    ortho_ops: bool = False,
    rtol: float = 1e-4,
    atol: float = 1e-4,
) -> None:
    if seq_len < 1:
        raise ValueError(f"seq_len must be >= 1, got {seq_len}.")
    device = select_device(device_str)
    max_diff = 0.0
    checked = 0
    for use_adaptive in (True, False):
        for seed in seeds:
            torch.manual_seed(seed)
            model = RawResonantPINNLM(
                d_model=d_model,
                n_layers=n_layers,
                n_scales=n_scales,
                max_kernel_len=32,
                conv_mode="auto",
                use_adaptive=use_adaptive,
                attn_every=attn_every,
                attn_heads=attn_heads,
                log_gamma_scale=log_gamma_scale,
                pinn_modes=pinn_modes,
                use_block_coupling=use_block_coupling,
                u1_block_coupling=u1_block_coupling,
                use_wave_tap=use_wave_tap,
                norm_wave_tap=norm_wave_tap,
                modern_blocks=modern_blocks,
                multiscale_stem=multiscale_stem,
                controller_bottleneck=controller_bottleneck,
                delta_feedback=delta_feedback,
                free_dynamics_bounds=free_dynamics_bounds,
                ortho_ops=ortho_ops,
            ).to(device)
            model.eval()
            tokens = torch.randint(0, 256, (batch_size, seq_len), device=device, dtype=torch.long)
            with torch.no_grad():
                logits_par, *_ = model(tokens, t_coord=None, compute_residual=False)
                prefill_len = min(150, max(1, seq_len // 2))
                l_pre, st = model.prefill(tokens[:, :prefill_len])
                steps = []
                for t in range(prefill_len, seq_len):
                    lt, st = model.step(tokens[:, t], state=st)
                    steps.append(lt)
                logits_hyb = (
                    torch.cat([l_pre, torch.stack(steps, dim=1)], dim=1)
                    if steps
                    else l_pre
                )

                st_pure = model.init_state(batch_size, device)
                pure = []
                for t in range(seq_len):
                    lt, st_pure = model.step(tokens[:, t], state=st_pure)
                    pure.append(lt)
                logits_pure = torch.stack(pure, dim=1)

                # Verify zero cross-batch contamination (B=1 vs B>1 slice 0)
                logits_single, _ = model.prefill(tokens[:1])

            d1 = (logits_par - logits_hyb).abs().max().item()
            d2 = (logits_par - logits_pure).abs().max().item()
            d_batch = (logits_par[:1] - logits_single).abs().max().item()
            max_diff = max(max_diff, d1, d2, d_batch)
            checked += 3
            tag = "adaptive" if use_adaptive else "lti_fft/conv1d"
            assert torch.allclose(logits_par, logits_hyb, rtol=rtol, atol=atol), f"{tag} hybrid diff {d1:.3e}"
            assert torch.allclose(logits_par, logits_pure, rtol=rtol, atol=atol), f"{tag} pure diff {d2:.3e}"
            assert torch.allclose(logits_par[:1], logits_single, rtol=rtol, atol=atol), (
                f"{tag} batch contamination detected: B=1 vs B={batch_size} diff={d_batch:.3e}"
            )
    print(
        f"PASS: {checked} recurrent & batch-independence checks (T={seq_len}) on {device} | "
        f"max_abs_diff={max_diff:.2e}"
    )


def test_training_safety_and_data_edges() -> None:
    """Small CPU tests for data separation, gradient guards, LR continuation and Nyquist wrapping."""
    # A corpus must be long enough to make two independent partitions.
    too_short = torch.arange(19, dtype=torch.uint8)
    try:
        split_corpus_blocks(too_short, seq_len=9, val_fraction=0.1, seed=43)
    except ValueError:
        pass
    else:
        raise AssertionError("short corpus was incorrectly accepted for train/validation")

    # Use unique values so that disjoint byte ranges can be checked directly.
    unique_corpus = torch.arange(400, dtype=torch.int64)
    train_unique, val_unique = split_corpus_blocks(
        unique_corpus, seq_len=9, val_fraction=0.2, seed=43
    )
    assert train_unique.data_ptr() != val_unique.data_ptr()
    assert set(train_unique.flatten().tolist()).isdisjoint(
        set(val_unique.flatten().tolist())
    ), "train/validation blocks overlap"

    # Resumption starts at the saved LR and reaches zero at the final extension step.
    assert abs(resumed_lr_multiplier(1, 5) - 1.0) < 1e-12
    assert abs(resumed_lr_multiplier(5, 5) - 0.0) < 1e-12
    assert abs(resumed_lr_multiplier(1, 1) - 1.0) < 1e-12

    # A non-finite gradient must raise before an optimizer can be stepped.
    param = nn.Parameter(torch.tensor([1.0]))
    param.grad = torch.tensor([float("inf")])
    try:
        clip_grad_norm_or_raise([param], max_norm=1.0, step=7)
    except FloatingPointError:
        pass
    else:
        raise AssertionError("non-finite gradient was not rejected")
    assert param.item() == 1.0, "gradient guard unexpectedly modified parameters"

    # Effective learned frequencies must always be in the principal Nyquist band.
    mixer = HierarchicalCausalResonantMixer(
        d_model=12, n_scales=3, use_short_conv=False
    )
    with torch.no_grad():
        mixer.omega.copy_(torch.tensor([
            -9.0 * math.pi, -3.0 * math.pi, -math.pi, -0.1,
            0.0, 0.1, math.pi, 3.0 * math.pi, 9.0 * math.pi,
            8.0, -8.0, 12.0,
        ]))
    _, effective_omega, _ = mixer.get_physical_params()
    assert bool((effective_omega >= -math.pi - 1e-6).all())
    assert bool((effective_omega < math.pi + 1e-6).all())
    project_resonant_frequencies_(mixer)
    assert bool((mixer.omega >= -math.pi - 1e-6).all())
    assert bool((mixer.omega < math.pi + 1e-6).all())

    # Stress the complete wave-tap -> PINN forcing path and its gradients.
    torch.manual_seed(43)
    model = RawResonantPINNLM(
        d_model=24,
        n_layers=2,
        n_scales=3,
        attn_every=0,
        dropout=0.0,
        pinn_modes=4,
        n_operators=8,
        use_block_coupling=True,
        use_wave_tap=True,
        norm_wave_tap=True,
    )
    model.train()
    x = torch.randint(0, 256, (2, 256), dtype=torch.long)
    y = torch.randint(0, 256, (2, 256), dtype=torch.long)
    logits, _, residual, aux, thermo, quantum = model(
        x, compute_residual=True, coeff_sparsity=2e-4
    )
    assert model.wave_tap_dim > 0 and model.dynamics.wave_force is not None
    assert residual is not None and aux is not None and thermo is not None and quantum is not None
    stress_loss = (
        F.cross_entropy(logits.float().reshape(-1, 256), y.reshape(-1))
        + 0.01 * residual.pow(2).mean()
        + 0.001 * aux
        + 0.001 * thermo
        + 0.001 * quantum
    )
    assert bool(torch.isfinite(stress_loss).item())
    stress_loss.backward()
    assert model.dynamics.wave_force.weight.grad is not None
    assert bool(torch.isfinite(model.dynamics.wave_force.weight.grad).all().item())
    stress_norm = clip_grad_norm_or_raise(model.parameters(), max_norm=1.0, step=1)
    assert bool(torch.isfinite(stress_norm).item())

    print(
        "PASS: training safety/data edge tests "
        "(independent split, short-corpus rejection, finite-gradient guard, "
        "resume LR boundary, Nyquist wrapping, coupled wave-to-PINN forward/backward)"
    )


def run_all_self_tests(args: argparse.Namespace) -> None:
    print("=== Running Full Self-Test Suite ===")
    test_device = select_device(args.device)
    # Streaming recurrent-equivalence checks execute many Python-level steps.
    # Keep the default CPU suite practical while retaining larger GPU coverage.
    recurrent_test_len = 64 if test_device.type == "cpu" else 320
    recurrent_test_batch = 2
    recurrent_test_seeds = (0, 42)
    causality_test_len = 64 if test_device.type == "cpu" else 96
    d_test = min(args.d_model, 96)
    s_test = args.n_scales if (d_test % args.n_scales == 0) else min(args.n_scales, 3)
    h_test = (
        args.attn_heads
        if (d_test % args.attn_heads == 0 and (d_test // args.attn_heads) % 2 == 0)
        else 4
    )
    l_test = min(args.layers, 2)
    test_conv_equivalence(
        d_model=d_test,
        n_scales=s_test,
        device_str=args.device,
        compile_scan=args.compile_scan,
    )
    test_pinn_system_identification(device_str=args.device)
    test_causality(
        d_model=d_test,
        n_layers=l_test,
        n_scales=s_test,
        seq_len=causality_test_len,
        batch_size=2,
        cutoffs=(1, 16, 32, 56) if causality_test_len == 64 else (1, 16, 48, 80),
        seeds=(0, 42),
        device_str=args.device,
        attn_every=args.attn_every,
        attn_heads=h_test,
        log_gamma_scale=args.log_gamma_scale,
        pinn_modes=args.pinn_modes,
        use_block_coupling=not args.no_block_coupling,
        u1_block_coupling=args.u1_block_coupling,
        use_wave_tap=not args.no_wave_tap,
        norm_wave_tap=args.norm_wave_tap,
        modern_blocks=args.modern_blocks,
        multiscale_stem=args.multiscale_stem,
        controller_bottleneck=args.controller_bottleneck,
        delta_feedback=args.delta_feedback,
        free_dynamics_bounds=args.free_dynamics_bounds,
        ortho_ops=args.ortho_ops,
    )
    test_recurrent_equivalence(
        d_model=d_test,
        n_layers=l_test,
        n_scales=s_test,
        seq_len=recurrent_test_len,
        batch_size=recurrent_test_batch,
        seeds=recurrent_test_seeds,
        device_str=args.device,
        attn_every=args.attn_every,
        attn_heads=h_test,
        log_gamma_scale=args.log_gamma_scale,
        pinn_modes=args.pinn_modes,
        use_block_coupling=not args.no_block_coupling,
        u1_block_coupling=args.u1_block_coupling,
        use_wave_tap=not args.no_wave_tap,
        norm_wave_tap=args.norm_wave_tap,
        modern_blocks=args.modern_blocks,
        multiscale_stem=args.multiscale_stem,
        controller_bottleneck=args.controller_bottleneck,
        delta_feedback=args.delta_feedback,
        free_dynamics_bounds=args.free_dynamics_bounds,
        ortho_ops=args.ortho_ops,
    )
    test_training_safety_and_data_edges()
    print("=== All Self-Tests Passed ===\n")


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def _format_duration(seconds: float) -> str:
    s = max(0, int(round(seconds)))
    d, rem = divmod(s, 86400)
    h, rem = divmod(rem, 3600)
    m, sec = divmod(rem, 60)
    return f"{d}d {h:02d}h {m:02d}m {sec:02d}s"


def decode_prompt_arg(prompt: str) -> bytes:
    # Converts literal '\n', '\r\n', '\t' from Windows shells into real whitespace bytes
    return (
        prompt.replace("\\r\\n", "\n")
        .replace("\\n", "\n")
        .replace("\\t", "\t")
        .encode("utf-8")
    )


@torch.no_grad()
def print_training_and_physics_report(
    model: RawResonantPINNLM,
    sample_bytes: bytes,
    best_val_bpb: float,
    best_step: int,
    total_elapsed: float,
    total_tokens: int,
    gen_seconds: float,
    gen_bytes: int,
    device: torch.device,
) -> None:
    model.eval()
    print("\n=== Training & Physics Summary ===")
    if total_elapsed > 0.0 and total_tokens > 0:
        print(
            f"Best val_bpb: {best_val_bpb:.3f} (step {best_step}) | "
            f"Total time: {_format_duration(total_elapsed)} | Avg throughput: {total_tokens / total_elapsed:,.0f} tok/s"
        )
    print(
        f"Generation: {gen_bytes} bytes in {gen_seconds * 1000.0:.1f} ms "
        f"({gen_bytes / max(1e-6, gen_seconds):,.0f} bytes/s)"
    )

    zeta_t, omega0_t = model.dynamics.physical_params()
    damp_coeff = (2.0 * zeta_t * omega0_t).mean().item()
    stiff_coeff = (omega0_t.pow(2)).mean().item()
    if model.dynamics.n_modes > 1:
        print(
            f"Dynamics modes ({model.dynamics.n_modes}): "
            f"zeta [{zeta_t.min().item():.4f}..{zeta_t.max().item():.4f}] | "
            f"omega0 [{omega0_t.min().item():.4f}..{omega0_t.max().item():.4f}]"
        )
    coeffs = model.dynamics.coeffs().detach().cpu().tolist()
    op_names = [
        "u^3", "u^2*du/dt", "u*du/dt", "|u|*du/dt",
        "(du/dt)^3", "u^5" if model.dynamics.ortho_ops else "sin(u)-u",
        "u^2", "|du/dt|*du/dt",
    ]
    active_terms = [
        f"{c:+.4f}*{name}" for c, name in zip(coeffs, op_names) if abs(c) >= 1e-3
    ]
    extra_eq = " ".join(active_terms) if active_terms else "(all pruned < 1e-3)"
    print(
        f"Governing ODE (mode-mean): d^2u/dt^2 + ({damp_coeff:.4f})*du/dt "
        f"+ ({stiff_coeff:.4f})*u {extra_eq} = f(x_t)"
    )
    print("Operator coeffs: " + ", ".join(f"{n}={c:+.4f}" for n, c in zip(op_names, coeffs)))
    K_mat, G_mat = model.dynamics._coupling_matrices()
    if K_mat is not None and G_mat is not None:
        M = K_mat.shape[0]
        pairs = [(K_mat[i, j].item(), i, j) for i in range(M) for j in range(i + 1, M)]
        pairs.sort(reverse=True)
        top_k = ", ".join(f"m{i}<->m{j}={v:.4f}" for v, i, j in pairs[:3])
        g_pairs = [(G_mat[i, j].item(), i, j) for i in range(M) for j in range(i + 1, M)]
        g_pairs.sort(key=lambda t: abs(t[0]), reverse=True)
        top_g = ", ".join(f"m{i}->m{j}={v:+.4f}" for v, i, j in g_pairs[:3])
        print(
            f"Cymatic coupling: K max={pairs[0][0]:.4f} [{top_k}] | "
            f"|G| max={abs(g_pairs[0][0]):.4f} [{top_g}]"
        )

    # Per-scale oscillator half-life and frequency spectrum across resonant layers
    resonant_blocks = [b for b in model.blocks if isinstance(b, HierarchicalResonantBlock)]
    n_attn = sum(1 for b in model.blocks if isinstance(b, CausalAttentionBlock))
    n_adapt_blocks = sum(1 for b in resonant_blocks if b.adapt is not None)
    n_blk_coup = sum(1 for b in resonant_blocks if b.mixer.use_block_coupling)
    print(
        f"Architecture mix: {len(resonant_blocks)} resonant blocks ({n_adapt_blocks} adaptive, "
        f"{n_blk_coup} block-coupled, log_gamma_scale={model.log_gamma_scale}) + {n_attn} causal attention blocks | "
        f"feedback={model.use_feedback} | pinn_modes={model.pinn_modes}"
    )
    if n_blk_coup > 0:
        bk_maxs, bg_maxs = [], []
        for b in resonant_blocks:
            Kb, Gb = b.mixer._block_coupling_matrices()
            if Kb is not None and Gb is not None:
                bk_maxs.append(Kb.max().item())
                bg_maxs.append(Gb.abs().max().item())
        print(
            f"Block cymatic coupling ({n_blk_coup} blocks): "
            f"K max [{min(bk_maxs):.4f}..{max(bk_maxs):.4f}] | "
            f"|G| max [{min(bg_maxs):.4f}..{max(bg_maxs):.4f}]"
        )
        if model.dynamics.wave_force is not None:
            W = model.dynamics.wave_force.weight.detach().float()
            stride = 2 * model.n_scales
            norms = [
                f"b{idx}={W[:, idx*stride:(idx+1)*stride].norm().item():.3f}"
                for idx in range(n_blk_coup)
            ]
            print(f"Wave->PINN force norm per block ({model.wave_tap_dim}D): [{', '.join(norms)}]")
    if resonant_blocks:
        d_scale = resonant_blocks[0].mixer.d_scale
        for s in range(model.n_scales):
            gammas = []
            omegas = []
            for block in resonant_blocks:
                g, w, _ = block.mixer.get_physical_params(None)
                sl = slice(s * d_scale, (s + 1) * d_scale)
                gammas.append(g[sl])
                omegas.append(w[sl].abs())
            g_all = torch.cat(gammas)
            w_all = torch.cat(omegas)
            hl_all = math.log(2.0) / g_all
            n_ema = int((w_all < 0.01).sum().item())
            print(
                f"Scale {s} spectrum: gamma [{g_all.min().item():.4f}..{g_all.max().item():.4f}] | "
                f"half-life [{hl_all.min().item():.1f}..{hl_all.max().item():.1f}] bytes | "
                f"|omega| [{w_all.min().item():.3f}..{w_all.max().item():.3f}] rad/byte | "
                f"ema_ch {n_ema}/{w_all.numel()}"
            )

    # Adaptive regime breakdown across byte categories on generated sample
    if model.use_adaptive and resonant_blocks and len(sample_bytes) > 0:
        toks = torch.tensor(list(sample_bytes), dtype=torch.long, device=device).unsqueeze(0)
        h = model.embed_drop(model.stem(model.byte_embed(toks)))
        p_under_layers = []
        dg_layers = []
        for block in model.blocks:
            if isinstance(block, HierarchicalResonantBlock):
                h_norm = block.norm1(h)
                if block.adapt is not None:
                    mod = block.adapt(h_norm)
                    p_under_layers.append(mod["regime"][0, :, :, 0])  # (L, S)
                    dg_tensor = mod.get("delta_log_gamma", mod.get("delta_gamma"))
                    dg_layers.append(dg_tensor[0])                    # (L, S)
                    h = h + block.resid_drop(block.mixer(h_norm, modulation=mod))
                else:
                    h = h + block.resid_drop(block.mixer(h_norm, modulation=None))
                h = h + block.resid_drop(block.mlp(block.norm2(h)))
            else:
                h = block(h)

        if p_under_layers:
            p_under = torch.stack(p_under_layers, dim=0).mean(dim=0)  # (L, S)
            dg_all = torch.stack(dg_layers, dim=0)                    # (n_adapt_layers, L, S)
            dg_mean = dg_all.mean(dim=0)                              # (L, S)
            b_arr = toks[0]
            ws_mask = (b_arr == 9) | (b_arr == 10) | (b_arr == 13) | (b_arr == 32)
            alnum_mask = (
                ((b_arr >= 48) & (b_arr <= 57))
                | ((b_arr >= 65) & (b_arr <= 90))
                | ((b_arr >= 97) & (b_arr <= 122))
            )
            punct_mask = (~ws_mask) & (~alnum_mask) & (b_arr >= 33) & (b_arr <= 126)

            sat_pct = (dg_all.abs() >= 0.95 * max(1e-6, model.log_gamma_scale)).float().mean().item() * 100.0
            print(f"Adaptive physics regime by token type (mean across layers, lg_sat={sat_pct:.1f}%):")
            for label, mask in (
                ("alphanumeric", alnum_mask),
                ("whitespace  ", ws_mask),
                ("punctuation ", punct_mask),
            ):
                n_tok = int(mask.sum().item())
                if n_tok > 0:
                    pu = p_under[mask].mean(dim=0).cpu().tolist()
                    dg = dg_mean[mask].mean(dim=0).cpu().tolist()
                    pu_str = ", ".join(f"{v:.3f}" for v in pu)
                    dg_str = ", ".join(f"{v:+.3f}" for v in dg)
                    print(
                        f"  {label} (n={n_tok:3d}): p_under=[{pu_str}] | delta_log_gamma=[{dg_str}]"
                    )


def validate_training_args(args: argparse.Namespace) -> None:
    """Fail early on invalid training and sampling settings."""
    if args.steps < 1:
        raise ValueError(f"--steps must be >= 1, got {args.steps}.")
    if args.batch_size < 1 or args.seq_len < 1:
        raise ValueError("--batch-size and --seq-len must both be >= 1.")
    if args.log_every < 1:
        raise ValueError(f"--log-every must be >= 1, got {args.log_every}.")
    if args.d_model < 1 or args.n_scales < 1 or args.d_model % args.n_scales != 0:
        raise ValueError("--d-model must be positive and divisible by --n-scales.")
    if args.layers < 1:
        raise ValueError(f"--layers must be >= 1, got {args.layers}.")
    if args.pinn_modes < 1:
        raise ValueError(f"--pinn-modes must be >= 1, got {args.pinn_modes}.")
    if not (0 <= args.n_operators <= 8):
        raise ValueError(f"--n-operators must be in [0, 8], got {args.n_operators}.")
    finite_positive = {
        "lr": args.lr,
        "grad-clip": args.grad_clip,
        "dt": args.dt,
        "temperature": args.temperature,
    }
    for name, value in finite_positive.items():
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"--{name} must be finite and > 0, got {value}.")
    finite_nonnegative = {
        "weight-decay": args.weight_decay,
        "pinn-weight": args.pinn_weight,
        "thermo-weight": args.thermo_weight,
        "quantum-weight": args.quantum_weight,
        "coeff-sparsity": args.coeff_sparsity,
    }
    for name, value in finite_nonnegative.items():
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"--{name} must be finite and >= 0, got {value}.")
    if not (0.0 <= args.dropout < 1.0):
        raise ValueError(f"--dropout must be in [0, 1), got {args.dropout}.")
    if args.kernel_len < 0:
        raise ValueError(f"--kernel-len must be >= 0, got {args.kernel_len}.")
    if args.top_k < 0:
        raise ValueError(f"--top-k must be >= 0, got {args.top_k}.")
    if not (0.0 < args.top_p <= 1.0):
        raise ValueError(f"--top-p must be in (0, 1], got {args.top_p}.")
    if args.repetition_penalty < 1.0 or not math.isfinite(args.repetition_penalty):
        raise ValueError("--repetition-penalty must be finite and >= 1.0.")
    if args.gen_bytes < 0:
        raise ValueError(f"--gen-bytes must be >= 0, got {args.gen_bytes}.")


def train(args: argparse.Namespace) -> None:
    if args.test_pinn:
        test_pinn_system_identification(device_str=args.device)
        return
    if args.test_conv:
        test_conv_equivalence(
            d_model=args.d_model, n_scales=args.n_scales,
            device_str=args.device, compile_scan=args.compile_scan,
        )
        return
    if args.test_causality:
        test_causality(
            d_model=args.d_model, n_layers=args.layers, n_scales=args.n_scales,
            device_str=args.device,
        )
        return
    if args.test_recurrent:
        test_recurrent_equivalence(
            d_model=args.d_model, n_layers=args.layers, n_scales=args.n_scales,
            device_str=args.device,
        )
        return
    if args.test_safety:
        test_training_safety_and_data_edges()
        return

    device = select_device(args.device)
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")

    if args.sample_only:
        if not args.save_path or not os.path.isfile(args.save_path):
            raise FileNotFoundError(
                f"--sample-only requires an existing checkpoint at --save-path ({args.save_path!r})."
            )
        ckpt = torch.load(args.save_path, map_location=device, weights_only=True)
        cfg = ckpt.get("config", None)
        if cfg is not None:
            cfg = dict(cfg)
            # Older saved checkpoints predating hybrid attention / feedback / multi-mode toggles
            cfg.setdefault("attn_every", 0)
            cfg.setdefault("use_feedback", True)
            cfg.setdefault("adaptive_every", 1)
            cfg.setdefault("log_gamma_scale", 2.0)
            cfg.setdefault("pinn_modes", 1)
            cfg.setdefault("n_operators", 8)
            cfg.setdefault("use_mode_coupling", False)
            cfg.setdefault("use_block_coupling", False)
            cfg.setdefault("u1_block_coupling", False)
            cfg.setdefault("use_wave_tap", False)
            cfg.setdefault("norm_wave_tap", False)
            cfg.setdefault("modern_blocks", False)
            cfg.setdefault("multiscale_stem", False)
            cfg.setdefault("controller_bottleneck", False)
            cfg.setdefault("delta_feedback", False)
            cfg.setdefault("free_dynamics_bounds", False)
            cfg.setdefault("ortho_ops", False)
            model = RawResonantPINNLM(**cfg).to(device)
        else:
            model = RawResonantPINNLM(
                d_model=args.d_model,
                n_layers=args.layers,
                n_scales=args.n_scales,
                max_kernel_len=args.kernel_len if args.kernel_len > 0 else None,
                pinn_hidden=args.pinn_hidden,
                dt=args.dt,
                conv_mode=args.conv_mode,
                dropout=args.dropout,
                use_adaptive=not args.no_adaptive,
                use_short_conv=not args.no_short_conv,
                attn_every=args.attn_every,
                attn_heads=args.attn_heads,
                use_feedback=not args.no_feedback,
                adaptive_every=args.adaptive_every,
                log_gamma_scale=args.log_gamma_scale,
                pinn_modes=args.pinn_modes,
                n_operators=args.n_operators,
                use_mode_coupling=not args.no_mode_coupling,
                use_block_coupling=not args.no_block_coupling,
                u1_block_coupling=args.u1_block_coupling,
                use_wave_tap=not args.no_wave_tap,
                norm_wave_tap=args.norm_wave_tap,
                modern_blocks=args.modern_blocks,
                multiscale_stem=args.multiscale_stem,
                controller_bottleneck=args.controller_bottleneck,
                delta_feedback=args.delta_feedback,
                free_dynamics_bounds=args.free_dynamics_bounds,
                ortho_ops=args.ortho_ops,
            ).to(device)
        model.load_state_dict(ckpt["model_state_dict"])
        print(
            f"Loaded checkpoint: {args.save_path} | step={ckpt.get('step', '?')} | "
            f"val_bpb={ckpt.get('val_bpb', float('nan')):.3f} | "
            f"adaptive={model.use_adaptive} | short_conv={model.use_short_conv} | "
            f"feedback={model.use_feedback}"
        )
        t_gen = time.perf_counter()
        sample = model.generate_bytes(
            prompt_bytes=decode_prompt_arg(args.prompt),
            max_new_bytes=args.gen_bytes,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            repetition_penalty=args.repetition_penalty,
            max_ws_run=args.max_ws_run,
            ngram_penalty=args.ngram_penalty,
            device=device,
        )
        _sync_device(device)
        gen_s = time.perf_counter() - t_gen
        print_training_and_physics_report(
            model=model,
            sample_bytes=sample,
            best_val_bpb=float(ckpt.get("val_bpb", float("nan"))),
            best_step=int(ckpt.get("step", 0)) if isinstance(ckpt.get("step"), int) else 0,
            total_elapsed=0.0,
            total_tokens=0,
            gen_seconds=gen_s,
            gen_bytes=args.gen_bytes,
            device=device,
        )
        print("\n--- Generated Output (decoded UTF-8, errors replaced) ---")
        print(sample.decode("utf-8", errors="replace"))
        return

    validate_training_args(args)

    if not args.skip_tests:
        run_all_self_tests(args)

    torch.manual_seed(args.seed)

    clean_whitespace = not args.keep_raw_whitespace
    raw_bytes, data_source = load_training_bytes(
        args.data, clean_whitespace=clean_whitespace
    )
    data_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    # 1 byte per character (8x less RAM than int64 and avoids Python int list overhead)
    if raw_bytes:
        tensor_data = torch.frombuffer(bytearray(raw_bytes), dtype=torch.uint8)
    else:
        tensor_data = torch.empty(0, dtype=torch.uint8)
    corpus_bytes_count = tensor_data.numel()
    train_data, val_data = split_corpus_blocks(
        tensor_data, seq_len=args.seq_len, val_fraction=0.1, seed=args.seed
    )
    del raw_bytes, tensor_data
    if device.type != "cpu" and not args.cpu_data:
        try:
            train_data = train_data.to(device)
            val_data = val_data.to(device)
        except RuntimeError:
            # Fallback to CPU uint8 if dataset exceeds GPU VRAM
            pass

    use_amp = (not args.no_amp) and (device.type == "cuda") and torch.cuda.is_bf16_supported()
    if (not args.no_amp) and device.type == "cuda" and not use_amp:
        print("Notice: CUDA device does not report bfloat16 support; using FP32.")

    start_step = 0
    best_val_bpb = float("inf")
    best_step = 0
    resume_ckpt = None

    if args.resume:
        if not os.path.isfile(args.resume):
            raise FileNotFoundError(f"--resume checkpoint not found: {args.resume!r}")
        resume_ckpt = torch.load(args.resume, map_location=device, weights_only=True)
        ckpt_cfg = resume_ckpt.get("config", None)
        if ckpt_cfg is not None:
            model_cfg = dict(ckpt_cfg)
            model_cfg.setdefault("attn_every", 0)
            model_cfg.setdefault("use_feedback", True)
            model_cfg.setdefault("adaptive_every", 1)
            model_cfg.setdefault("log_gamma_scale", 2.0)
            model_cfg.setdefault("pinn_modes", 1)
            model_cfg.setdefault("n_operators", 8)
            model_cfg.setdefault("use_mode_coupling", False)
            model_cfg.setdefault("use_block_coupling", False)
            model_cfg.setdefault("u1_block_coupling", False)
            model_cfg.setdefault("use_wave_tap", False)
            model_cfg.setdefault("norm_wave_tap", False)
            model_cfg.setdefault("modern_blocks", False)
            model_cfg.setdefault("multiscale_stem", False)
            model_cfg.setdefault("controller_bottleneck", False)
            model_cfg.setdefault("delta_feedback", False)
            model_cfg.setdefault("free_dynamics_bounds", False)
            model_cfg.setdefault("ortho_ops", False)
        else:
            model_cfg = {
                "d_model": args.d_model,
                "n_layers": args.layers,
                "n_scales": args.n_scales,
                "max_kernel_len": args.kernel_len if args.kernel_len > 0 else None,
                "pinn_hidden": args.pinn_hidden,
                "dt": args.dt,
                "conv_mode": args.conv_mode,
                "dropout": args.dropout,
                "use_adaptive": not args.no_adaptive,
                "use_short_conv": not args.no_short_conv,
                "attn_every": args.attn_every,
                "attn_heads": args.attn_heads,
                "use_feedback": not args.no_feedback,
                "adaptive_every": args.adaptive_every,
                "log_gamma_scale": args.log_gamma_scale,
                "pinn_modes": args.pinn_modes,
                "n_operators": args.n_operators,
                "use_mode_coupling": not args.no_mode_coupling,
                "use_block_coupling": not args.no_block_coupling,
                "u1_block_coupling": args.u1_block_coupling,
                "use_wave_tap": not args.no_wave_tap,
                "norm_wave_tap": args.norm_wave_tap,
                "modern_blocks": args.modern_blocks,
                "multiscale_stem": args.multiscale_stem,
                "controller_bottleneck": args.controller_bottleneck,
                "delta_feedback": args.delta_feedback,
                "free_dynamics_bounds": args.free_dynamics_bounds,
                "ortho_ops": args.ortho_ops,
            }
        model = RawResonantPINNLM(**model_cfg, compile_scan=args.compile_scan).to(device)
        model.load_state_dict(resume_ckpt["model_state_dict"])
        if isinstance(resume_ckpt.get("step"), int):
            start_step = int(resume_ckpt["step"])
        if isinstance(resume_ckpt.get("best_step"), int):
            best_step = int(resume_ckpt["best_step"])
        else:
            best_step = start_step
        saved_best_bpb = resume_ckpt.get("best_val_bpb", resume_ckpt.get("val_bpb"))
        if saved_best_bpb is not None:
            best_val_bpb = float(saved_best_bpb)
        train_meta = resume_ckpt.get("train_meta", {})
        if train_meta:
            mismatches = []
            if train_meta.get("seq_len") not in (None, args.seq_len):
                mismatches.append(
                    f"seq_len checkpoint={train_meta.get('seq_len')} current={args.seq_len}"
                )
            if train_meta.get("seed") not in (None, args.seed):
                mismatches.append(
                    f"split seed checkpoint={train_meta.get('seed')} current={args.seed}"
                )
            saved_hash = train_meta.get("data_sha256")
            if saved_hash is not None and saved_hash != data_sha256:
                mismatches.append("corpus SHA-256 differs")
            saved_clean = train_meta.get("clean_whitespace")
            if saved_clean is not None and bool(saved_clean) != clean_whitespace:
                mismatches.append("whitespace-cleaning setting differs")
            if mismatches and not args.allow_resume_data_mismatch:
                raise ValueError(
                    "Refusing to resume on a different training/validation setup: "
                    + "; ".join(mismatches)
                    + ". Use --allow-resume-data-mismatch only when this change is intentional."
                )
            if mismatches:
                print("WARNING: explicit resume data mismatch override: " + "; ".join(mismatches))
            if saved_hash is None:
                print(
                    "Notice: this older checkpoint has no corpus hash; exact training-data "
                    "identity cannot be verified."
                )
    else:
        model_cfg = {
            "d_model": args.d_model,
            "n_layers": args.layers,
            "n_scales": args.n_scales,
            "max_kernel_len": args.kernel_len if args.kernel_len > 0 else None,
            "pinn_hidden": args.pinn_hidden,
            "dt": args.dt,
            "conv_mode": args.conv_mode,
            "dropout": args.dropout,
            "use_adaptive": not args.no_adaptive,
            "use_short_conv": not args.no_short_conv,
            "attn_every": args.attn_every,
            "attn_heads": args.attn_heads,
            "use_feedback": not args.no_feedback,
            "adaptive_every": args.adaptive_every,
            "log_gamma_scale": args.log_gamma_scale,
            "pinn_modes": args.pinn_modes,
            "n_operators": args.n_operators,
            "use_mode_coupling": not args.no_mode_coupling,
            "use_block_coupling": not args.no_block_coupling,
            "u1_block_coupling": args.u1_block_coupling,
            "use_wave_tap": not args.no_wave_tap,
            "norm_wave_tap": args.norm_wave_tap,
            "modern_blocks": args.modern_blocks,
            "multiscale_stem": args.multiscale_stem,
            "controller_bottleneck": args.controller_bottleneck,
            "delta_feedback": args.delta_feedback,
            "free_dynamics_bounds": args.free_dynamics_bounds,
            "ortho_ops": args.ortho_ops,
        }
        model = RawResonantPINNLM(**model_cfg, compile_scan=args.compile_scan).to(device)

    param_groups, n_decay, n_no_decay = build_optimizer_param_groups(
        model, weight_decay=args.weight_decay
    )
    optimizer = torch.optim.AdamW(param_groups, lr=args.lr)
    opt_loaded = False
    if resume_ckpt is not None and "optimizer_state_dict" in resume_ckpt and not args.reset_optimizer:
        optimizer.load_state_dict(resume_ckpt["optimizer_state_dict"])
        opt_loaded = True

    resume_lrs: List[float] = []
    if resume_ckpt is not None and opt_loaded:
        # Preserve the optimiser's checkpoint LR at the resume boundary, then
        # cosine-decay that LR across the requested additional steps.
        resume_lrs = [float(group["lr"]) for group in optimizer.param_groups]
        warmup_steps = 0
        cpu_rng_state = resume_ckpt.get("cpu_rng_state")
        cuda_rng_states = resume_ckpt.get("cuda_rng_states")
        if isinstance(cpu_rng_state, torch.Tensor):
            torch.set_rng_state(cpu_rng_state.cpu())
            if device.type == "cuda" and isinstance(cuda_rng_states, list):
                try:
                    torch.cuda.set_rng_state_all([state.cpu() for state in cuda_rng_states])
                except Exception as exc:
                    print(f"Notice: could not restore all CUDA RNG states: {exc}")
        elif start_step > 0:
            # Compatibility path for checkpoints written before RNG state was saved.
            torch.manual_seed(args.seed + start_step)
    elif resume_ckpt is not None:
        # --reset-optimizer intentionally starts a fresh optimiser and warm-up.
        warmup_steps = min(max(20, args.steps // 20), 400, args.steps)
    else:
        warmup_steps = min(max(10, args.steps // 10), 6000, args.steps)

    if device.type == "cuda":
        gprop = torch.cuda.get_device_properties(device)
        hw_info = f"{gprop.name} ({gprop.total_memory / (1024**3):.1f} GB) | torch {torch.__version__} | cuda {torch.version.cuda}"
    else:
        hw_info = f"{device.type} | torch {torch.__version__}"
    scan_backend = (
        "lti_fft/conv1d"
        if not model_cfg["use_adaptive"]
        else ("triton_compiled" if args.compile_scan and device.type == "cuda" else "radix2_eager")
    )
    planned_epochs = (args.steps * args.batch_size * args.seq_len) / max(1, train_data.numel())
    print(f"HW: {hw_info} | scan_backend: {scan_backend} | raw_ws: {args.keep_raw_whitespace} | lr: {args.lr:.2e} | wd: {args.weight_decay} | warmup: {warmup_steps} | planned: {planned_epochs:.2f} ep")
    print(
        f"Device: {device} | amp: {'bf16' if use_amp else 'off'} | "
        f"data: {data_source} ({train_data.device}) | scales: {model_cfg['n_scales']} | "
        f"conv_mode: {model_cfg['conv_mode']} | adaptive: {model_cfg['use_adaptive']} "
        f"(every={model_cfg['adaptive_every']}, lg_scale={model_cfg['log_gamma_scale']}) | "
        f"short_conv: {model_cfg['use_short_conv']} | feedback: {model_cfg['use_feedback']} "
        f"(modes={model_cfg['pinn_modes']}) | attn_every: {model_cfg['attn_every']} (h={model_cfg['attn_heads']}) | "
        f"dropout: {model_cfg['dropout']} | seq_len: {args.seq_len} | batch: {args.batch_size} | "
        f"Corpus bytes: {corpus_bytes_count} "
        f"(train {train_data.numel()}, val {val_data.numel()}) | "
        f"Params: {n_decay + n_no_decay:,} (decay {n_decay:,}, no_decay {n_no_decay:,})"
    )
    if resume_ckpt is not None:
        print(
            f"Resumed from {args.resume} | start_step={start_step} | "
            f"prev_best_val_bpb={best_val_bpb:.3f} | "
            f"opt_state={'loaded' if opt_loaded else 'fresh'} | "
            f"target_steps={start_step + args.steps} (+{args.steps})"
        )
    if data_source == "DEFAULT_CORPUS" and planned_epochs > 100:
        print(
            f"Warning: running on tiny fallback DEFAULT_CORPUS for {planned_epochs:,.0f} epochs; "
            "pass --data <file> for real training or lower --steps for a quick test."
        )
    if args.save_path:
        save_dir = os.path.dirname(os.path.abspath(args.save_path))
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
    if model_cfg["max_kernel_len"] is not None:
        print(
            f"Notice: legacy max_kernel_len={model_cfg['max_kernel_len']} is retained in the "
            "checkpoint config but FIR truncation is disabled; full forward, prefill and step "
            "all use the exact causal IIR recurrence."
        )

    model.train()
    tokens_per_step = args.batch_size * args.seq_len
    total_target_steps = start_step + args.steps
    saved_best_this_run = False
    t0 = time.time()
    interval_t0 = t0
    interval_steps = 0
    interval_ce_sum = torch.zeros((), device=device, dtype=torch.float32)
    interval_gnorm_max = 0.0
    interval_clip_hits = 0
    interval_nonfin_grads = 0
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    use_physics_loss = (
        args.pinn_weight > 0.0
        or args.thermo_weight > 0.0
        or args.quantum_weight > 0.0
    )

    for local_step in range(1, args.steps + 1):
        global_step = start_step + local_step
        if resume_lrs:
            lr_mult = resumed_lr_multiplier(local_step, args.steps)
            if len(resume_lrs) != len(optimizer.param_groups):
                raise RuntimeError(
                    "Checkpoint optimiser parameter-group count changed; refusing unsafe LR continuation."
                )
            for group, start_lr in zip(optimizer.param_groups, resume_lrs):
                group["lr"] = start_lr * lr_mult
        else:
            lr_mult = get_lr_multiplier(local_step, args.steps, warmup_steps)
            for group in optimizer.param_groups:
                group["lr"] = args.lr * lr_mult

        x, y = get_batch(train_data, args.batch_size, args.seq_len, device)
        t_coord = None

        global _COMPILE_SCAN_FAILED
        amp_ctx = (
            torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
            if use_amp
            else nullcontext()
        )
        for _attempt in range(2):
            optimizer.zero_grad(set_to_none=True)
            try:
                with amp_ctx:
                    logits, _, residual, aux_loss, thermo_loss, quantum_loss = model(
                        x,
                        t_coord=t_coord,
                        compute_residual=use_physics_loss,
                        bidirectional_physics=True,
                        coeff_sparsity=args.coeff_sparsity,
                    )

                ce_loss = F.cross_entropy(logits.float().reshape(-1, 256), y.reshape(-1))
                if use_physics_loss:
                    assert residual is not None and aux_loss is not None
                    assert thermo_loss is not None and quantum_loss is not None
                    pde_loss = residual.pow(2).mean()
                    osc_loss = model.compute_oscillator_coupling_loss()
                    loss = (
                        ce_loss
                        + args.pinn_weight * (pde_loss + aux_loss + osc_loss)
                        + args.thermo_weight * thermo_loss
                        + args.quantum_weight * quantum_loss
                    )
                else:
                    pde_loss = ce_loss.new_zeros(())
                    thermo_loss = ce_loss.new_zeros(())
                    quantum_loss = ce_loss.new_zeros(())
                    osc_loss = ce_loss.new_zeros(())
                    loss = ce_loss
                if not bool(torch.isfinite(loss).all().item()):
                    raise FloatingPointError(
                        f"Non-finite loss at step {global_step}: "
                        f"ce={ce_loss.detach().item()}, pde={pde_loss.detach().item()}, "
                        f"thermo={thermo_loss.detach().item()}, "
                        f"quantum={quantum_loss.detach().item()}, osc={osc_loss.detach().item()}. "
                        "No backward pass or optimizer update was performed."
                    )
                loss.backward()
                break
            except Exception as exc:
                if (
                    _attempt == 0
                    and local_step == 1
                    and args.compile_scan
                    and not _COMPILE_SCAN_FAILED
                    and not isinstance(exc, (torch.OutOfMemoryError, FloatingPointError))
                ):
                    print(f"Notice: --compile-scan failed during step 1 ({exc}); retrying with eager Radix-2.")
                    _COMPILE_SCAN_FAILED = True
                    continue
                raise
        grad_norm = clip_grad_norm_or_raise(
            model.parameters(), args.grad_clip, step=global_step
        )
        gn_val = float(grad_norm.item())
        if math.isfinite(gn_val):
            if gn_val > interval_gnorm_max:
                interval_gnorm_max = gn_val
            if gn_val > args.grad_clip:
                interval_clip_hits += 1
        optimizer.step()
        project_resonant_frequencies_(model)

        interval_ce_sum = interval_ce_sum + ce_loss.detach()
        interval_steps += 1

        if local_step % args.log_every == 0 or local_step == 1 or local_step == args.steps:
            now = time.time()
            elapsed = now - t0
            int_elapsed = max(1e-6, now - interval_t0)
            tok_s = (interval_steps * tokens_per_step) / int_elapsed
            eta_s = max(0.0, (args.steps - local_step) * (elapsed / local_step))
            n_int = max(1, interval_steps)
            mean_ce = (interval_ce_sum / n_int).item()
            tr_bpb = mean_ce / math.log(2.0)
            gn_max = interval_gnorm_max
            clip_pct = 100.0 * interval_clip_hits / n_int
            nf_cnt = interval_nonfin_grads
            interval_ce_sum.zero_()
            interval_steps = 0
            interval_gnorm_max = 0.0
            interval_clip_hits = 0
            interval_nonfin_grads = 0
            interval_t0 = now
            val_bpb = estimate_val_bpc(
                model, val_data, args.batch_size, args.seq_len, device,
                eval_windows=args.eval_windows, use_amp=use_amp,
            )
            gap = val_bpb - tr_bpb
            aux_val = aux_loss.item() if (use_physics_loss and aux_loss is not None) else 0.0
            vram_str = (
                f" | vram {torch.cuda.max_memory_allocated(device) / (1024**3):.2f}/"
                f"{torch.cuda.max_memory_reserved(device) / (1024**3):.2f}G"
                if device.type == "cuda"
                else ""
            )
            if not math.isfinite(val_bpb):
                raise FloatingPointError(
                    f"Validation BPB became non-finite at step {global_step}: {val_bpb}."
                )
            best_mark = ""
            if val_bpb < best_val_bpb:
                best_val_bpb = val_bpb
                best_step = global_step
                best_mark = "*"
                saved_best_this_run = True
            if args.save_path:
                checkpoint_payload = {
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "step": global_step,
                    "val_bpb": val_bpb,
                    "best_val_bpb": best_val_bpb,
                    "best_step": best_step,
                    "config": model_cfg,
                    "train_meta": {
                        "seq_len": args.seq_len,
                        "seed": args.seed,
                        "data": data_source,
                        "data_sha256": data_sha256,
                        "clean_whitespace": clean_whitespace,
                    },
                    "lr_schedule": {
                        "kind": "cosine_resume_extension" if resume_lrs else "warmup_cosine",
                        "warmup_steps": warmup_steps,
                        "additional_steps": args.steps,
                        "lr_group_values": [float(g["lr"]) for g in optimizer.param_groups],
                    },
                    # Capture RNG after validation so a continuation can resume
                    # batch sampling/dropout from the next training step.
                    "cpu_rng_state": torch.get_rng_state(),
                    "cuda_rng_states": (
                        torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []
                    ),
                }
                latest_path = args.save_path + ".latest.pt"
                _atomic_torch_save(checkpoint_payload, latest_path)
                if best_mark:
                    _atomic_torch_save(checkpoint_payload, args.save_path)
            cur_epoch = (global_step * tokens_per_step) / max(1, train_data.numel())
            cur_lr = optimizer.param_groups[0]["lr"]
            nf_str = f" | NONFIN_G {nf_cnt}" if nf_cnt > 0 else ""
            print(
                f"step {global_step:4d}/{total_target_steps} (ep {cur_epoch:.2f}) | lr {cur_lr:.2e} | "
                f"loss {loss.item():.4f} | ce {mean_ce:.4f} (tr {tr_bpb:.3f}) | "
                f"gnorm {gn_val:.2f} (max {gn_max:.2f}, clip {clip_pct:.0f}%) | "
                f"val {val_bpb:.3f}{best_mark} (gap {gap:+.3f}, best {best_val_bpb:.3f}@{best_step}) | "
                f"{tok_s:,.0f} tok/s{vram_str} | {_format_duration(elapsed)} (eta {_format_duration(eta_s)}){nf_str}"
            )
            if use_physics_loss:
                with torch.no_grad():
                    zt, wt = model.dynamics.physical_params()
                    z_min, z_max = zt.min().item(), zt.max().item()
                    w_min, w_max = wt.min().item(), wt.max().item()
                    z_sat = int((zt >= 0.94).sum().item())
                    coeffs_t = model.dynamics.coeffs().detach()
                    c_sat = int((coeffs_t.abs() >= 0.95).sum().item())
                    coeffs = coeffs_t.cpu().numpy()
                    aux_tot = (
                        args.pinn_weight * (pde_loss.item() + aux_val + osc_loss.item())
                        + args.thermo_weight * thermo_loss.item()
                        + args.quantum_weight * quantum_loss.item()
                    )
                    aux_pct = 100.0 * aux_tot / max(1e-6, mean_ce)
                    K_mat, G_mat = model.dynamics._coupling_matrices()
                    coup_str = (
                        f" | K {K_mat.max().item():.4f} |G| {G_mat.abs().max().item():.4f}"
                        if (K_mat is not None and G_mat is not None)
                        else ""
                    )
                    bk_vals, bg_vals = [], []
                    for blk in model.blocks:
                        if isinstance(blk, HierarchicalResonantBlock) and blk.mixer.use_block_coupling:
                            Kb, Gb = blk.mixer._block_coupling_matrices()
                            if Kb is not None and Gb is not None:
                                bk_vals.append(Kb.max().item())
                                bg_vals.append(Gb.abs().max().item())
                    if bk_vals:
                        coup_str += f" blkK {max(bk_vals):.4f} blk|G| {max(bg_vals):.4f}"
                    last_fw = getattr(model.dynamics, "_last_fw_ratio", None)
                    if last_fw is not None:
                        coup_str += f" fw/fb {last_fw.item():.2f}x"
                    last_us = getattr(model.dynamics, "_last_u_std", None)
                    u_str = (
                        f" | u_std [{last_us.min().item():.2f}..{last_us.max().item():.2f}] "
                        f"sat {int((last_us >= 0.80).sum().item())}"
                        if last_us is not None
                        else ""
                    )
                    last_oc = getattr(model.dynamics, "_last_off_corr", None)
                    if last_oc is not None:
                        M_c = last_oc.shape[0]
                        corr_mean = last_oc.sum().item() / max(1, M_c * (M_c - 1))
                        corr_max = last_oc.max().item()
                        corr_str = f" corr {corr_mean:.3f}/{corr_max:.3f}"
                    else:
                        corr_str = ""
                    last_pm = getattr(model.dynamics, "_last_persist_mse", None)
                    op_str = (
                        f" | ode/pers {pde_loss.item() / max(1e-6, last_pm.item()):.2f}x"
                        if last_pm is not None
                        else ""
                    )
                    ema0 = sum(
                        int(
                            (
                                b.mixer.get_physical_params(None)[1].detach().abs()[
                                    : b.mixer.d_scale if model.n_scales > 1 else b.mixer.d_model
                                ]
                                < 0.01
                            )
                            .sum()
                            .item()
                        )
                        for b in model.blocks
                        if isinstance(b, HierarchicalResonantBlock)
                    )
                print(
                    f"  phys: pde {pde_loss.item():.5f} aux {aux_val:.4f} th {thermo_loss.item():.5f} "
                    f"q {quantum_loss.item():.5f} osc {osc_loss.item():.4f} ({aux_pct:.2f}% ce){op_str} | "
                    f"z [{z_min:.2f}..{z_max:.2f}] w0 [{w_min:.2f}..{w_max:.2f}]{coup_str}{u_str}{corr_str} | "
                    f"sat z={z_sat} c={c_sat} ema0={ema0} | c {coeffs.round(3)}"
                )

    total_elapsed = time.time() - t0
    reload_path = ""
    if saved_best_this_run and args.save_path and os.path.isfile(args.save_path):
        reload_path = args.save_path
    elif args.save_path and args.resume and os.path.isfile(args.resume):
        reload_path = args.resume
    if reload_path:
        ckpt = torch.load(reload_path, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model_state_dict"])

    t_gen = time.perf_counter()
    sample = model.generate_bytes(
        prompt_bytes=decode_prompt_arg(args.prompt),
        max_new_bytes=args.gen_bytes,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        repetition_penalty=args.repetition_penalty,
        max_ws_run=args.max_ws_run,
        ngram_penalty=args.ngram_penalty,
        device=device,
    )
    _sync_device(device)
    gen_s = time.perf_counter() - t_gen

    print_training_and_physics_report(
        model=model,
        sample_bytes=sample,
        best_val_bpb=best_val_bpb,
        best_step=best_step,
        total_elapsed=total_elapsed,
        total_tokens=args.steps * tokens_per_step,
        gen_seconds=gen_s,
        gen_bytes=args.gen_bytes,
        device=device,
    )
    print("\n--- Generated Output (decoded UTF-8, errors replaced) ---")
    print(sample.decode("utf-8", errors="replace"))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train experimental RawResonantPINNLM wave-to-PINN model."
    )
    parser.add_argument("--data", type=str, default="data.txt")
    parser.add_argument("--cpu-data", action="store_true", help="Keep uint8 dataset on CPU RAM (frees ~1.95 GiB VRAM for 2 GB corpus).")
    parser.add_argument("--eval-windows", type=int, default=128, help="Fixed validation window count independent of batch_size.")
    parser.add_argument("--modern-blocks", action="store_true", help="Use RMSNorm + fused SwiGLU MLPs in resonant and attention blocks.")
    parser.add_argument("--multiscale-stem", action="store_true", help="Use parallel causal depthwise stem convs k=(2,4,8).")
    parser.add_argument("--controller-bottleneck", action="store_true", help="Use d_model//4 bottleneck in AdaptivePhysicsController (saves ~5.6M params at d=640).")
    parser.add_argument("--delta-feedback", action="store_true", help="Per-group RMS-normalize [u_t, v_t*dt, err_u, hat_u - u_t] in couple_hidden.")
    parser.add_argument("--free-dynamics-bounds", action="store_true", help="Relax dynamics omega0 slack, zeta ceiling (0.97), and head K ceiling (3/M) with Jury stability cap.")
    parser.add_argument("--ortho-ops", action="store_true", help="Replace collinear sin(u)-u (slot 5) with quintic u^5 restoring force.")
    parser.add_argument("--u1-block-coupling", action="store_true", help="Use U(1)-equivariant complex (-L + iG) block coupling with radial saturation.")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument("--d-model", type=int, default=512)
    parser.add_argument("--layers", type=int, default=9)
    parser.add_argument("--n-scales", type=int, default=4)
    parser.add_argument(
        "--kernel-len", type=int, default=0,
        help="Legacy checkpoint field; FIR truncation is disabled to keep full forward and streaming inference equivalent.",
    )
    parser.add_argument(
        "--conv-mode", type=str, default="auto",
        choices=["auto", "conv1d", "fft", "scan"],
    )
    parser.add_argument("--skip-tests", action="store_true")
    parser.add_argument("--sample-only", action="store_true", help="Load --save-path checkpoint and generate without training.")
    parser.add_argument("--no-adaptive", action="store_true", help="Disable AdaptivePhysicsController (uses static LTI conv1d/fft).")
    parser.add_argument("--no-short-conv", action="store_true", help="Disable per-block causal short conv1d.")
    parser.add_argument("--no-feedback", action="store_true", help="Disable closed-loop (u_state, v_state) feedback into lm_head.")
    parser.add_argument("--no-amp", action="store_true", help="Disable bfloat16 autocast on CUDA (use pure FP32).")
    parser.add_argument("--adaptive-every", type=int, default=1, help="Apply AdaptivePhysicsController on every N-th resonant block (1=all, 2=alternating LTV/LTI).")
    parser.add_argument("--log-gamma-scale", type=float, default=4.0, help="Max |delta_log_gamma| modulation range.")
    parser.add_argument("--pinn-modes", type=int, default=8, help="Number of coupled PINN oscillator modes (feeds 4*M trajectory features back).")
    parser.add_argument("--n-operators", type=int, default=8, help="Number of classical nonlinear ODE operators (0 = pure linear forced oscillator, max 8).")
    parser.add_argument("--no-mode-coupling", action="store_true", help="Disable head-level cross-mode cymatic spring (K) and gyroscopic (G) coupling.")
    parser.add_argument("--no-block-coupling", action="store_true", help="Disable per-block cross-scale complex wave coupling (reduces to LM21).")
    parser.add_argument("--no-wave-tap", action="store_true", help="Disable direct per-block cymatic wave energy/flux tap into LearnedDynamicsHead (reduces to LM22).")
    parser.add_argument("--norm-wave-tap", action="store_true", help="Apply damped RMS normalization separately to e_wave and p_flux wave taps before wave_force.")
    parser.add_argument("--resume", type=str, default="", help="Path to checkpoint to resume training from (adds --steps more steps).")
    parser.add_argument("--reset-optimizer", action="store_true", help="Ignore optimizer_state_dict when resuming.")
    parser.add_argument(
        "--allow-resume-data-mismatch", action="store_true",
        help="Explicitly allow resuming when corpus hash, split seed, sequence length or whitespace mode differs.",
    )
    parser.add_argument("--compile-scan", action="store_true", default=True, help="Use torch.compile/Triton fused Radix-2 real scan during training (default: enabled).")
    parser.add_argument("--no-compile-scan", action="store_false", dest="compile_scan", help="Disable torch.compile/Triton scan (use eager Radix-2 + torch.polar).")
    parser.add_argument("--attn-every", type=int, default=3, help="Insert a causal RoPE attention block every N layers (0 = pure resonant).")
    parser.add_argument("--attn-heads", type=int, default=8, help="Number of heads in hybrid causal attention blocks.")
    parser.add_argument("--test-conv", action="store_true")
    parser.add_argument("--test-pinn", action="store_true")
    parser.add_argument("--test-causality", action="store_true")
    parser.add_argument("--test-recurrent", action="store_true")
    parser.add_argument("--test-safety", action="store_true", help="Run data-split, finite-gradient, LR-resume and Nyquist-bound regression tests.")
    parser.add_argument("--pinn-hidden", type=int, default=64, help="Legacy/unused (kept for checkpoint config compatibility).")
    parser.add_argument("--dt", type=float, default=0.05, help="System-ID test timestep (LM phase-space rollout uses LearnedDynamicsHead.dyn_dt=0.25).")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seq-len", type=int, default=1024)
    parser.add_argument("--steps", type=int, default=188000)
    parser.add_argument("--lr", type=float, default=8.0e-4)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--dropout", type=float, default=0.10)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--pinn-weight", type=float, default=0.05)
    parser.add_argument("--thermo-weight", type=float, default=0.01)
    parser.add_argument("--quantum-weight", type=float, default=0.02)
    parser.add_argument("--log-every", type=int, default=200)
    parser.add_argument("--save-path", type=str, default="model_default.pt")
    parser.add_argument("--coeff-sparsity", type=float, default=0.0002, help="L1 sparsity penalty on discovered nonlinear ODE coeffs during LM training.")
    parser.add_argument("--prompt", type=str, default="Abstract: In this paper, we propose ")
    parser.add_argument("--gen-bytes", type=int, default=320)
    parser.add_argument("--temperature", type=float, default=0.75)
    parser.add_argument("--top-k", type=int, default=0, help="Top-k sampling cutoff (0 = disabled).")
    parser.add_argument("--top-p", type=float, default=0.92, help="Nucleus sampling probability cutoff (1.0 = disabled).")
    parser.add_argument("--repetition-penalty", type=float, default=1.0, help="Penalty >= 1.0 over recent bytes (1.0 = disabled).")
    parser.add_argument("--max-ws-run", type=int, default=0, help="Cap consecutive spaces/newlines during generation (0 = disabled; use 2 for prose PDFs).")
    parser.add_argument("--ngram-penalty", type=float, default=1.5, help="Penalty against repeating 11/15/21-byte phrases during generation (0 = disabled).")
    parser.add_argument("--keep-raw-whitespace", action="store_true", default=True, help="Preserve raw whitespace (default: enabled; recommended for code and cross-domain corpora).")
    parser.add_argument("--clean-whitespace", action="store_false", dest="keep_raw_whitespace", help="Collapse 3+ space/newline PDF padding before training.")
    parser.add_argument("--log-file", type=str, default="auto", help="'auto' writes to <script_name>.txt; '' disables file logging.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    log_path = resolve_log_path(args.log_file)
    orig_stdout, orig_stderr = sys.stdout, sys.stderr
    log_handle = None
    try:
        if log_path:
            log_dir = os.path.dirname(os.path.abspath(log_path))
            if log_dir:
                os.makedirs(log_dir, exist_ok=True)
            log_handle = open(log_path, "a", encoding="utf-8", errors="replace")
            sys.stdout = TeeLogger(orig_stdout, log_handle)
            sys.stderr = TeeLogger(orig_stderr, log_handle)
            print(
                f"\n=== Run started {time.strftime('%Y-%m-%d %H:%M:%S')} | "
                f"log_file={log_path} | argv={' '.join(sys.argv[1:]) or '(defaults)'} ==="
            )
        train(args)
    except AssertionError as exc:
        print(f"\nFAIL: {exc}", file=sys.stderr)
        sys.exit(1)
    except Exception:
        import traceback

        traceback.print_exc(file=sys.stderr)
        sys.exit(1)
    finally:
        sys.stdout = orig_stdout
        sys.stderr = orig_stderr
        if log_handle is not None:
            log_handle.close()