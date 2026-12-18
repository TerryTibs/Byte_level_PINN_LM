"""
RawResonantPINNLM-v3  –  Complete High-Novelty Implementation
=============================================================

Full, non-simplified implementation of:
  1. Learned governing equations (sparse classical operator dictionary + neural residual)
  2. Hierarchical multi-scale resonant fields with cross-scale energy coupling
  3. Content-dependent adaptive physics (input-modulated γ, ω, regime)
  4. Bidirectional physics residuals at training time (strictly causal generation)
  5. Thermodynamic dissipation / entropy-production terms
  6. Quantum-inspired norm and phase regularizers on the complex / trajectory state
  7. Closed-loop trajectory feedback into the language-model hidden states
  8. Exact O(1) IIR step, parallel prefill, and full self-test suite
     (causality, conv/FFT/scan equivalence, recurrent equivalence, PINN system ID)

No components have been omitted or stubbed.
"""

import argparse
import math
import os
import re
import sys
import time
import warnings
from contextlib import nullcontext
from typing import Dict, List, Optional, Tuple, Union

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
# Causal Byte Stem (full original implementation)
# ---------------------------------------------------------------------------

class CausalByteStem(nn.Module):
    """
    Lightweight causal 1D convolution over raw byte embeddings so adjacent bytes
    form local character/symbol motifs before oscillatory sequence mixing.
    Supports parallel forward, chunked prefill with state, and exact O(1) step.
    """

    def __init__(self, d_model: int, kernel_size: int = 4):
        super().__init__()
        self.d_model = d_model
        self.kernel_size = kernel_size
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
    ) -> Optional[torch.Tensor]:
        if self.kernel_size <= 1:
            return None
        return torch.zeros(
            batch_size, self.d_model, self.kernel_size - 1, device=device, dtype=dtype
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, D)
        if self.kernel_size <= 1 or x.shape[1] == 0:
            return x
        h = x.transpose(1, 2)  # (B, D, T)
        h = F.pad(h, (self.kernel_size - 1, 0))
        h = self.conv(h).transpose(1, 2)  # (B, T, D)
        return x + self.proj(F.gelu(h))

    def forward_with_state(
        self, x: torch.Tensor, state: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        # x: (B, T, D)
        if self.kernel_size <= 1:
            return x, None
        B, T, _ = x.shape
        if state is None:
            state = self.init_state(B, x.device, x.dtype)
        if T == 0:
            return x, state
        x_bd_t = x.transpose(1, 2)  # (B, D, T)
        combined = torch.cat([state, x_bd_t], dim=-1)  # (B, D, K-1+T)
        next_state = combined[:, :, -(self.kernel_size - 1):].contiguous()
        h = self.conv(combined).transpose(1, 2)  # (B, T, D)
        return x + self.proj(F.gelu(h)), next_state

    def step(
        self, x_t: torch.Tensor, state: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        # x_t: (B, D)
        if self.kernel_size <= 1:
            return x_t, None
        B, _ = x_t.shape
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
    Produces per-token, per-scale modulation of damping, frequency and regime.
    Output is used both for the resonant mixer coefficients and for the
    learned-dynamics head reference parameters.
    """

    def __init__(self, d_model: int, n_scales: int = 3, log_gamma_scale: Optional[float] = 2.0):
        super().__init__()
        self.n_scales = n_scales
        # log_gamma_scale=None selects the LEGACY additive law (delta_gamma = 0.6*tanh, added to the
        # static gamma). It exists so checkpoints written before the log law restore exactly; new
        # models should use the log law (a float), which keeps every channel's own timescale.
        self.log_gamma_scale = log_gamma_scale
        self.net = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, n_scales * 5),
        )
        # 5 numbers per scale: delta_gamma, delta_omega, delta_phase,
        # regime_logit_under, regime_logit_over

        # Identity-at-init: zero output weights plus a strongly "underdamped" regime bias
        # (p_over ~ 3e-4) make the modulated physics start equal to the mixer's static base
        # parameters. With the default Linear init, p_under = p_over = 0.5, which multiplies every
        # gamma by ~1.5 (log law; ~+0.25 absolute in the legacy law) and halves every omega
        # (omega * p_under), so training would start from a spectrum nobody designed.
        last = self.net[-1]
        nn.init.zeros_(last.weight)
        with torch.no_grad():
            bias = torch.zeros(n_scales, 5)
            bias[:, 3] = 4.0   # regime logit: underdamped
            bias[:, 4] = -4.0  # regime logit: overdamped
            last.bias.copy_(bias.reshape(-1))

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
        delta_omega = mod_tanh[..., 1] * 0.4
        delta_phase = mod_tanh[..., 2] * (math.pi / 4.0)
        regime_logits = raw[..., 3:5]
        regime = F.softmax(regime_logits, dim=-1)  # (B, T, S, 2)

        out = {
            "delta_omega": delta_omega,
            "delta_phase": delta_phase,
            "regime": regime,
        }
        if self.log_gamma_scale is None:
            out["delta_gamma"] = mod_tanh[..., 0] * 0.6  # legacy additive law
        else:
            out["delta_log_gamma"] = mod_tanh[..., 0] * self.log_gamma_scale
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
      - Exact O(log T) vectorized parallel associative scan for LTV sequences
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
        if self.max_kernel_len is not None:
            # A truncated impulse response in forward() cannot match the exact O(1) IIR used by
            # prefill()/step(); with --no-adaptive that produced a large train/inference mismatch
            # (and with adaptive on the flag was silently inert). Keep the argument for API
            # compatibility, but never truncate.
            warnings.warn(
                "max_kernel_len is ignored: truncating the impulse response in forward() would "
                "not match the exact IIR recurrence used by prefill()/step(). "
                "Use conv_mode to choose conv1d/fft/scan instead.",
                stacklevel=2,
            )
            self.max_kernel_len = None
        self.conv_mode = conv_mode
        self.use_short_conv = use_short_conv and short_conv_size > 1
        self.short_conv_size = short_conv_size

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

        # The log law is positive by construction; the floor only guards extreme static gammas. The
        # legacy additive law keeps its original 1e-4 floor so old checkpoints restore exactly.
        gamma = gamma.clamp(min=1e-5 if is_log_mod else 1e-4)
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

    def init_state(
        self,
        batch_size: int,
        device: torch.device,
        dtype: Optional[torch.dtype] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        if dtype is None:
            dtype = self.in_proj.weight.dtype
        s_r = torch.zeros(batch_size, self.d_model, device=device, dtype=torch.float32)
        s_i = torch.zeros(batch_size, self.d_model, device=device, dtype=torch.float32)
        conv_state = self._init_conv_state(batch_size, device, dtype)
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
        Exact O(log T) Hillis-Steele associative parallel prefix scan for both LTI
        and per-token content-modulated LTV recurrences:
            s[t] = z[t] * s[t-1] + u[t]
        u: (B, D, T)
        """
        B, _, T = u.shape
        if T == 0:
            out_state = self.init_state(B, u.device)[:2] if state is None else state
            return u, out_state

        with _disable_autocast(u.device):
            a, b, c_r, c_i, _, _ = self._transition_coeffs(modulation)
            a_bdt, b_bdt, cr_bdt, ci_bdt = self._expand_coeffs(a, b, c_r, c_i, B, T)

            if u.device.type != "mps":
                A = torch.complex(a_bdt.contiguous(), b_bdt.contiguous())
                u_f = u.float().contiguous()
                B_seq = torch.complex(u_f, torch.zeros_like(u_f))

                stride = 1
                while stride < T:
                    A_right = A[:, :, stride:]
                    A_left = A[:, :, :-stride]
                    B_right = B_seq[:, :, stride:]
                    B_left = B_seq[:, :, :-stride]
                    new_A = A_right * A_left
                    new_B = A_right * B_left + B_right
                    A = torch.cat([A[:, :, :stride], new_A], dim=-1)
                    B_seq = torch.cat([B_seq[:, :, :stride], new_B], dim=-1)
                    stride *= 2

                if state is not None:
                    s0 = torch.complex(state[0].float(), state[1].float()).unsqueeze(-1)
                    s_seq = A * s0 + B_seq
                else:
                    s_seq = B_seq

                y = (cr_bdt * s_seq.real - ci_bdt * s_seq.imag).to(dtype=u.dtype)
                next_state = (s_seq.real[:, :, -1].contiguous(), s_seq.imag[:, :, -1].contiguous())
                return y, next_state

            A_r = a_bdt
            A_i = b_bdt
            B_r = u.float()
            B_i = torch.zeros_like(B_r)

            stride = 1
            while stride < T:
                Ar_r, Ar_i = A_r[:, :, stride:], A_i[:, :, stride:]
                Al_r, Al_i = A_r[:, :, :-stride], A_i[:, :, :-stride]
                Br_r, Br_i = B_r[:, :, stride:], B_i[:, :, stride:]
                Bl_r, Bl_i = B_r[:, :, :-stride], B_i[:, :, :-stride]

                new_Ar_r = Ar_r * Al_r - Ar_i * Al_i
                new_Ar_i = Ar_r * Al_i + Ar_i * Al_r
                new_Br_r = (Ar_r * Bl_r - Ar_i * Bl_i) + Br_r
                new_Br_i = (Ar_r * Bl_i + Ar_i * Bl_r) + Br_i

                A_r = torch.cat([A_r[:, :, :stride], new_Ar_r], dim=-1)
                A_i = torch.cat([A_i[:, :, :stride], new_Ar_i], dim=-1)
                B_r = torch.cat([B_r[:, :, :stride], new_Br_r], dim=-1)
                B_i = torch.cat([B_i[:, :, :stride], new_Br_i], dim=-1)
                stride *= 2

            if state is not None:
                s_r0, s_i0 = state[0].float(), state[1].float()
                s_r_seq = A_r * s_r0.unsqueeze(-1) - A_i * s_i0.unsqueeze(-1) + B_r
                s_i_seq = A_r * s_i0.unsqueeze(-1) + A_i * s_r0.unsqueeze(-1) + B_i
            else:
                s_r_seq, s_i_seq = B_r, B_i

            y = (cr_bdt * s_r_seq - ci_bdt * s_i_seq).to(dtype=u.dtype)
            next_state = (s_r_seq[:, :, -1], s_i_seq[:, :, -1])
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
    ) -> Tuple[Optional[Tuple[torch.Tensor, torch.Tensor]], Optional[torch.Tensor]]:
        if state is None:
            return None, self._init_conv_state(batch_size, device, dtype)
        if len(state) == 2:
            return (state[0], state[1]), self._init_conv_state(batch_size, device, dtype)
        return (state[0], state[1]), state[2]

    def step(
        self,
        x_t: torch.Tensor,
        state: Optional[Tuple[torch.Tensor, ...]] = None,
        modulation: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]]:
        B, _ = x_t.shape
        if state is None:
            s_r_prev, s_i_prev, conv_prev = self.init_state(B, x_t.device, x_t.dtype)
        else:
            s_pair, conv_prev = self._unpack_state(state, B, x_t.device, x_t.dtype)
            assert s_pair is not None
            s_r_prev, s_i_prev = s_pair

        u_t, next_conv = self._prepare_u_step(x_t, conv_prev)
        u_t_f = u_t.float()
        a, b, c_r, c_i, _, _ = self._transition_coeffs(modulation)
        if a.dim() == 1:
            a = a.unsqueeze(0)
            b = b.unsqueeze(0)
            c_r = c_r.unsqueeze(0)
            c_i = c_i.unsqueeze(0)

        s_r = a * s_r_prev - b * s_i_prev + u_t_f
        s_i = b * s_r_prev + a * s_i_prev
        y_t = c_r * s_r - c_i * s_i
        out_t = self._finalize_output(x_t, y_t.to(dtype=x_t.dtype))
        return out_t, (s_r, s_i, next_conv)

    def forward_with_state(
        self,
        x: torch.Tensor,
        state: Optional[Tuple[torch.Tensor, ...]] = None,
        modulation: Optional[Dict[str, torch.Tensor]] = None,
        force_scan: bool = False,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]]:
        B, T, _ = x.shape
        if T == 0:
            if state is None:
                return x, self.init_state(B, x.device, x.dtype)
            s_pair, conv_state = self._unpack_state(state, B, x.device, x.dtype)
            s_r0, s_i0 = s_pair if s_pair is not None else self.init_state(B, x.device, x.dtype)[:2]
            return x, (s_r0, s_i0, conv_state)

        s_pair, conv_prev = self._unpack_state(state, B, x.device, x.dtype)
        u, next_conv = self._prepare_u(x, conv_prev)  # (B, D, T)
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
        y, _ = self.forward_with_state(x, state=None, modulation=modulation)
        return y


# ---------------------------------------------------------------------------
# Learned Governing Equations Head (full)
# ---------------------------------------------------------------------------

class LearnedDynamicsHead(nn.Module):
    """
    Discovers a governing-equation residual anchored around the damped oscillator core:
        r = (d²u/dt² + 2*zeta*omega_0*du/dt + omega_0²*u - forcing)
            + Σ_k c_k * op_k(u, du/dt)
            + 0.15 * tanh(neural_residual(h, u, du/dt, d²u/dt²))
    while producing a shift-invariant trajectory state (u_state, v_state) fed back
    into the language-model hidden representation.
    Supports bidirectional centered trajectory residuals during training while keeping
    forward logits, u_field, and residual strictly causal.
    """

    def __init__(
        self,
        d_model: int,
        hidden_dim: int = 64,
        n_operators: int = 8,
        n_modes: int = 1,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_operators = n_operators
        self.n_modes = n_modes

        # Sparse correction coefficients over extended classical operator dictionary
        self.raw_coeffs = nn.Parameter(torch.zeros(n_operators))

        if n_modes == 1:
            self.mode_ctx_dim = 0
            self.mode_ctx_proj = None
            field_in = d_model + 1
            res_in = d_model + 3
        else:
            self.mode_ctx_dim = max(8, min(16, hidden_dim // 4))
            self.mode_ctx_proj = nn.Linear(d_model, n_modes * self.mode_ctx_dim)
            field_in = self.mode_ctx_dim + 1
            res_in = self.mode_ctx_dim + 3

        # Dedicated field network mapping (ctx_or_mode_ctx, t_norm) -> u_field
        self.field_net = nn.Sequential(
            nn.Linear(field_in, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )

        # Neural residual network taking (ctx_or_mode_ctx, u, du/dt, d2u/dt2) -> 1
        self.neural_residual = nn.Sequential(
            nn.Linear(res_in, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )

        self.state_proj = nn.Linear(d_model, n_modes)
        self.forcing_proj = nn.Linear(d_model, n_modes)
        self.field_feedback = nn.Linear(2 * n_modes, d_model)
        nn.init.normal_(self.field_feedback.weight, std=0.05 / math.sqrt(n_modes))
        nn.init.zeros_(self.field_feedback.bias)

        # Reference physical parameters (coupled to mixer banks)
        if n_modes == 1:
            self.raw_zeta = nn.Parameter(torch.tensor(-1.2))
            self.raw_omega0 = nn.Parameter(torch.tensor(0.5))
        else:
            self.raw_zeta = nn.Parameter(torch.linspace(-2.0, -0.4, n_modes))
            self.raw_omega0 = nn.Parameter(torch.linspace(-0.5, 1.5, n_modes))

    def physical_params(self) -> Tuple[torch.Tensor, torch.Tensor]:
        zeta = F.softplus(self.raw_zeta) + 1e-4
        omega0 = F.softplus(self.raw_omega0) + 1e-4
        return zeta, omega0

    def coeffs(self) -> torch.Tensor:
        return 0.25 * torch.tanh(self.raw_coeffs)

    @staticmethod
    def _normalize_t(t_coord: torch.Tensor, dt: float) -> torch.Tensor:
        t0 = t_coord[:, :1, :].detach()
        t_span = (t_coord[:, -1:, :] - t0).detach().clamp(min=max(dt, 1e-4))
        return 2.0 * (t_coord - t0) / t_span - 1.0

    def compute_trajectory_state(
        self,
        h: torch.Tensor,
        dt: float,
        initial_u_state: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        with _disable_autocast(h.device):
            u_state = torch.tanh(self.state_proj(h.float()))  # (B, T, 1)
            B, T, _ = u_state.shape
            if T == 0:
                return u_state, torch.zeros_like(u_state)
            if initial_u_state is None:
                first_prev = torch.zeros(B, 1, self.n_modes, device=u_state.device, dtype=u_state.dtype)
            else:
                first_prev = initial_u_state.float().unsqueeze(1)
            if T == 1:
                u_prev = first_prev
            else:
                u_prev = torch.cat([first_prev, u_state[:, :-1, :]], dim=1)
            v_state = (u_state - u_prev) / dt
        return u_state, v_state

    def step_trajectory_state(
        self,
        h_t: torch.Tensor,
        prev_u_state: Optional[torch.Tensor],
        dt: float,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        with _disable_autocast(h_t.device):
            u_t = torch.tanh(self.state_proj(h_t.float()))  # (B, 1)
            if prev_u_state is None:
                prev_u_f = torch.zeros_like(u_t)
            else:
                prev_u_f = prev_u_state.float()
            v_t = (u_t - prev_u_f) / dt
        return u_t, v_t, u_t

    def couple_hidden(
        self,
        h: torch.Tensor,
        u_state: torch.Tensor,
        v_state: torch.Tensor,
        dt: float,
    ) -> torch.Tensor:
        features = torch.cat([u_state, v_state * dt], dim=-1)
        fb = self.field_feedback(features.to(dtype=h.dtype))
        return h + fb.to(dtype=h.dtype)

    def forward_with_residual(
        self,
        h: torch.Tensor,
        t_coord: Optional[torch.Tensor],
        dt: float = 0.05,
        compute_residual: bool = True,
        bidirectional: bool = True,
        u_state: Optional[torch.Tensor] = None,
        v_state: Optional[torch.Tensor] = None,
        external_forcing: Optional[torch.Tensor] = None,
        external_target: Optional[torch.Tensor] = None,
        coeff_sparsity: float = 0.002,
    ) -> Tuple[
        torch.Tensor,
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
    ]:
        """
        Returns:
            u_field, residual, aux_loss, thermo_loss, quantum_loss
        """
        with _disable_autocast(h.device):
            ctx = h.float()
            B, T, _ = ctx.shape
            if not compute_residual:
                if t_coord is not None:
                    t_in = t_coord if t_coord.dtype == torch.float32 else t_coord.float()
                    if self.n_modes == 1:
                        t_norm = self._normalize_t(t_in, dt)
                        u_field = self.field_net(torch.cat([ctx, t_norm], dim=-1))
                    else:
                        assert self.mode_ctx_proj is not None
                        mode_ctx = self.mode_ctx_proj(ctx).view(B, T, self.n_modes, self.mode_ctx_dim)
                        t_norm = self._normalize_t(t_in.expand(B, T, self.n_modes), dt).unsqueeze(-1)
                        u_field = self.field_net(torch.cat([mode_ctx, t_norm], dim=-1)).squeeze(-1)
                elif u_state is not None:
                    u_field = u_state.float()
                else:
                    u_field = torch.tanh(self.state_proj(ctx))
                return u_field, None, None, None, None

            if t_coord is None:
                raise ValueError("t_coord must be provided when compute_residual=True")

            t_in = t_coord if t_coord.dtype == torch.float32 else t_coord.float()
            if self.n_modes == 1:
                t_norm = self._normalize_t(t_in, dt)
                inp = torch.cat([ctx, t_norm], dim=-1)
                u_field = self.field_net(inp)  # (B, T, 1)
                t_grad_target = t_in
                mode_ctx = None
            else:
                assert self.mode_ctx_proj is not None
                mode_ctx = self.mode_ctx_proj(ctx).view(B, T, self.n_modes, self.mode_ctx_dim)
                t_modes = t_in.detach().expand(B, T, self.n_modes).clone().requires_grad_(True)
                t_norm = self._normalize_t(t_modes, dt).unsqueeze(-1)
                inp = torch.cat([mode_ctx, t_norm], dim=-1)
                u_field = self.field_net(inp).squeeze(-1)  # (B, T, M)
                t_grad_target = t_modes

            grad_ones = torch.ones_like(u_field)
            du_dt = torch.autograd.grad(
                outputs=u_field,
                inputs=t_grad_target,
                grad_outputs=grad_ones,
                create_graph=True,
                retain_graph=True,
                allow_unused=True,
            )[0]
            if du_dt is None:
                du_dt = torch.zeros_like(u_field)

            d2u_dt2 = torch.autograd.grad(
                outputs=du_dt,
                inputs=t_grad_target,
                grad_outputs=grad_ones,
                create_graph=True,
                allow_unused=True,
            )[0]
            if d2u_dt2 is None:
                d2u_dt2 = torch.zeros_like(u_field)

            zeta, omega0 = self.physical_params()
            zeta_b = zeta.view(1, 1, -1)
            omega0_b = omega0.view(1, 1, -1)
            c = self.coeffs()
            forcing = (
                external_forcing.float()
                if external_forcing is not None
                else self.forcing_proj(ctx)
            )

            # Damped-harmonic-oscillator core. In LM mode `forcing` is learned, so u=0 with
            # forcing=0 also satisfies it; collapse is prevented by aux_loss (u_field ~ u_state)
            # and the u_state variance floor, not by this term.
            core_residual = (
                d2u_dt2
                + 2.0 * zeta_b * omega0_b * du_dt
                + (omega0_b ** 2) * u_field
                - forcing
            )

            # Extended sparse nonlinear operator dictionary (zero linear overlap with core oscillator)
            ops = [
                u_field ** 3,
                (u_field ** 2) * du_dt,
                u_field * du_dt,
                u_field.abs() * du_dt,
                du_dt ** 3,
                torch.sin(u_field) - u_field,
                u_field ** 2,
                du_dt.abs() * u_field,
            ]
            discovered_terms = sum(c[i] * ops[i] for i in range(self.n_operators))

            # Bounded neural residual over (ctx_or_mode_ctx, u, du/dt, d2u/dt2)
            if self.n_modes == 1:
                neural_in = torch.cat([ctx, u_field, du_dt, d2u_dt2], dim=-1)
                neural_res = torch.tanh(self.neural_residual(neural_in))
            else:
                assert mode_ctx is not None
                neural_in = torch.cat(
                    [mode_ctx, u_field.unsqueeze(-1), du_dt.unsqueeze(-1), d2u_dt2.unsqueeze(-1)],
                    dim=-1,
                )
                neural_res = torch.tanh(self.neural_residual(neural_in)).squeeze(-1)
            residual = core_residual + discovered_terms + 0.15 * neural_res
            neural_reg = neural_res.pow(2).mean() * 0.05

            # Pure system-ID mode when external target is supplied
            if external_target is not None:
                fit_loss = F.mse_loss(u_field, external_target.float())
                sparsity = self.raw_coeffs.abs().mean() * 0.02
                zero = u_field.new_zeros(())
                return u_field, residual, fit_loss + sparsity + neural_reg, zero, zero

            # LM training mode: trajectory state, bidirectional/causal physics, thermo, quantum
            if u_state is None or v_state is None:
                u_state_f, v_state_f = self.compute_trajectory_state(ctx, dt=dt)
            else:
                u_state_f, v_state_f = u_state.float(), v_state.float()

            aux_loss = F.mse_loss(u_field, u_state_f) * 0.3

            if T >= 2:
                deriv_loss = F.mse_loss(
                    du_dt[:, 1:, :] * dt,
                    u_state_f[:, 1:, :] - u_state_f[:, :-1, :],
                )
                u_var = u_state_f.var(dim=1, unbiased=False)
                u_std = torch.sqrt(u_var + 1e-8)
                var_loss = F.relu(0.18 - u_std).pow(2).mean()
                aux_loss = aux_loss + 0.4 * deriv_loss + 0.4 * var_loss

            if T >= 3:
                if bidirectional:
                    # Training-only centered 2nd-order finite differences (strictly isolated to aux_loss)
                    v_traj = (u_state_f[:, 2:, :] - u_state_f[:, :-2, :]) / (2.0 * dt)
                    a_traj = (
                        u_state_f[:, 2:, :] - 2.0 * u_state_f[:, 1:-1, :] + u_state_f[:, :-2, :]
                    ) / (dt ** 2)
                    u_traj = u_state_f[:, 1:-1, :]
                    f_traj = forcing[:, 1:-1, :]
                else:
                    v_traj = v_state_f[:, 2:, :]
                    a_traj = (
                        u_state_f[:, 2:, :] - 2.0 * u_state_f[:, 1:-1, :] + u_state_f[:, :-2, :]
                    ) / (dt ** 2)
                    u_traj = u_state_f[:, 2:, :]
                    f_traj = forcing[:, 2:, :]

                seq_residual = (
                    a_traj
                    + 2.0 * zeta_b * omega0_b * v_traj
                    + (omega0_b ** 2) * u_traj
                    - f_traj
                )
                seq_pde_loss = (seq_residual * (dt ** 2)).pow(2).mean()
                aux_loss = aux_loss + 0.4 * seq_pde_loss

            sparsity = self.raw_coeffs.abs().mean() * coeff_sparsity
            aux_loss = aux_loss + sparsity + neural_reg

            # Dimensionless step velocity v_step = v_state * dt for consistent thermo & quantum units
            v_step = v_state_f * dt
            energy = u_state_f.pow(2) + v_step.pow(2)
            if T >= 2:
                delta_e = energy[:, 1:, :] - energy[:, :-1, :]
                # Penalize upward energy jumps and runaway energy > 1.0 without fighting target orbit
                thermo_loss = F.relu(delta_e).mean() + 0.1 * F.relu(energy - 1.0).mean()
            else:
                thermo_loss = F.relu(energy - 1.0).mean() * 0.1

            # Quantum-inspired phase-space norm (active tanh zone r=0.65) & angular-momentum smoothness
            target_radius = 0.65
            norm = torch.sqrt(u_state_f.pow(2) + v_step.pow(2) + 1e-8)
            quantum_loss = (norm - target_radius).pow(2).mean() * 0.12
            if T >= 3:
                cross = (
                    u_state_f[:, 1:, :] * v_step[:, :-1, :]
                    - u_state_f[:, :-1, :] * v_step[:, 1:, :]
                )
                quantum_loss = quantum_loss + (cross[:, 1:, :] - cross[:, :-1, :]).pow(2).mean() * 0.15

        return u_field, residual, aux_loss, thermo_loss, quantum_loss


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
        log_gamma_scale: Optional[float] = 2.0,
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.mixer = HierarchicalCausalResonantMixer(
            d_model=d_model,
            n_scales=n_scales,
            max_kernel_len=max_kernel_len,
            conv_mode=conv_mode,
            use_short_conv=use_short_conv,
        )
        self.resid_drop = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model * mlp_mult),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * mlp_mult, d_model),
        )
        self.adapt = (
            AdaptivePhysicsController(
                d_model, n_scales=n_scales, log_gamma_scale=log_gamma_scale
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

        self.norm1 = nn.LayerNorm(d_model)
        self.qkv_proj = nn.Linear(d_model, 3 * d_model)
        self.q_norm = nn.LayerNorm(head_dim)
        self.k_norm = nn.LayerNorm(head_dim)
        self.out_proj = nn.Linear(d_model, d_model)
        self.resid_drop = nn.Dropout(dropout)

        inv_freq = 1.0 / (
            10000.0 ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

        self.norm2 = nn.LayerNorm(d_model)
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
        q = self._apply_rope(self.q_norm(q.transpose(1, 2)), pos_offset=pos_offset)
        k = self._apply_rope(self.k_norm(k.transpose(1, 2)), pos_offset=pos_offset)
        v = v.transpose(1, 2)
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

class RawResonantPINNLMv2(nn.Module):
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
        log_gamma_scale: Optional[float] = 2.0,
        pinn_modes: int = 1,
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
        self.byte_embed = nn.Embedding(self.vocab_size, d_model)
        self.stem = CausalByteStem(d_model=d_model, kernel_size=4)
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
                    )
                )
                res_idx += 1
        self.blocks = nn.ModuleList(blocks)
        self.norm_out = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, self.vocab_size)
        self.dynamics = LearnedDynamicsHead(
            d_model=d_model, hidden_dim=pinn_hidden, n_operators=8, n_modes=pinn_modes
        )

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
            omega0_bank = mag / self.dt
            zeta_bank = gamma_c / mag
            zh = zeta_head.reshape(-1, 1)
            wh = omega0_head.reshape(-1, 1)
            zb = zeta_bank.reshape(1, -1)
            wb = omega0_bank.reshape(1, -1)
            d2 = (zb - zh).pow(2) + (
                (wb - wh) / (wh.detach() + 1.0)
            ).pow(2)
            weights = F.softmax(-d2.detach() / 0.1, dim=-1)
            layer_losses.append((weights * d2).sum(dim=-1).mean())
        if not layer_losses:
            return zeta_head.new_zeros(())
        return torch.stack(layer_losses).mean()

    def forward(
        self,
        raw_bytes: torch.Tensor,
        t_coord: Optional[torch.Tensor] = None,
        compute_residual: bool = True,
        bidirectional_physics: bool = True,
        coeff_sparsity: float = 0.002,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
    ]:
        B, T = raw_bytes.shape
        if t_coord is None and compute_residual:
            t_coord = self.make_t_coord(B, T, raw_bytes.device, requires_grad=True)

        h = self.embed_drop(self.stem(self.byte_embed(raw_bytes)))
        for block in self.blocks:
            h = block(h)
        h = self.norm_out(h)

        u_state, v_state = self.dynamics.compute_trajectory_state(h, dt=self.dt)
        h_coupled = (
            self.dynamics.couple_hidden(h, u_state, v_state, dt=self.dt)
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
        next_blocks: List[Tuple[torch.Tensor, torch.Tensor]] = []
        for block, b_state in zip(self.blocks, state["blocks"]):
            h, next_b = block.forward_with_state(h, state=b_state)
            next_blocks.append(next_b)
        h = self.norm_out(h)

        u_state, v_state = self.dynamics.compute_trajectory_state(
            h, dt=self.dt, initial_u_state=state["prev_u_state"]
        )
        h_coupled = (
            self.dynamics.couple_hidden(h, u_state, v_state, dt=self.dt)
            if self.use_feedback
            else h
        )
        logits = self.lm_head(h_coupled)

        next_state: Dict[str, object] = {
            "stem": next_stem,
            "blocks": next_blocks,
            "prev_u_state": u_state[:, -1, :],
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
        next_blocks: List[Tuple[torch.Tensor, torch.Tensor]] = []
        for block, b_state in zip(self.blocks, state["blocks"]):
            h_t, next_b = block.step(h_t, state=b_state)
            next_blocks.append(next_b)
        h_t = self.norm_out(h_t)

        u_t, v_t, next_prev_u = self.dynamics.step_trajectory_state(
            h_t, state["prev_u_state"], dt=self.dt
        )
        h_coupled = (
            self.dynamics.couple_hidden(h_t, u_t, v_t, dt=self.dt)
            if self.use_feedback
            else h_t
        )
        logits_t = self.lm_head(h_coupled)

        next_state: Dict[str, object] = {
            "stem": next_stem,
            "blocks": next_blocks,
            "prev_u_state": next_prev_u,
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

        keep_tail = max(64, max_ws_run)
        recent_buf = prompt_tensor[0, -keep_tail:]
        generated_tokens: List[torch.Tensor] = []
        for idx in range(max_new_bytes):
            tok = self._sample_next_token(
                next_logits,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
                recent_tokens=recent_buf,
                max_ws_run=max_ws_run,
            )
            generated_tokens.append(tok)
            if idx + 1 < max_new_bytes:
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
    min_block = seq_len + 1
    if total < min_block:
        raise ValueError(
            f"Corpus too short ({total} bytes) for seq_len={seq_len}; need at least {min_block}."
        )
    if total < 2 * min_block:
        single = tensor_data.unsqueeze(0).contiguous()
        return single, single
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
    model: RawResonantPINNLMv2,
    val_data: torch.Tensor,
    batch_size: int,
    seq_len: int,
    device: torch.device,
    eval_batches: int = 10,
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
    target_windows = min(total_windows, batch_size * eval_batches)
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
        "raw_coeffs", "cross_scale",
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
# Self-tests (full suite adapted to v2)
# ---------------------------------------------------------------------------

def test_pinn_system_identification(
    zeta_true: float = 0.25,
    omega0_true: float = 2.0,
    steps: int = 600,
    lr: float = 1e-2,
    seed: int = 42,
    device_str: str = "auto",
) -> None:
    device = select_device(device_str)
    torch.manual_seed(seed)
    assert 0.0 <= zeta_true < 1.0
    T = 200
    dt = 0.02
    t_grid = torch.arange(T, device=device, dtype=torch.float32) * dt
    amp = 0.6
    omega_d = omega0_true * math.sqrt(max(1e-6, 1.0 - zeta_true ** 2))
    x_true = amp * torch.sin(omega_d * t_grid)
    dx_true = amp * omega_d * torch.cos(omega_d * t_grid)
    d2x_true = -amp * (omega_d ** 2) * torch.sin(omega_d * t_grid)
    f_true = d2x_true + 2.0 * zeta_true * omega0_true * dx_true + (omega0_true ** 2) * x_true

    t_coord = t_grid.view(1, T, 1).clone().detach().requires_grad_(True)
    t_scale = t_grid[-1] + 1e-6

    def make_ctx() -> torch.Tensor:
        # Derive ctx from t_coord each step so autograd computes exact total d/dt and d^2/dt^2
        return torch.cat(
            [torch.sin(t_coord), torch.cos(t_coord), t_coord / t_scale], dim=-1
        )

    head = LearnedDynamicsHead(d_model=3, hidden_dim=64).to(device)
    with torch.no_grad():
        head.forcing_proj.weight.zero_()
        head.forcing_proj.bias.zero_()

    target_u = x_true.view(1, T, 1)
    target_f = f_true.view(1, T, 1)
    phys_params = [head.raw_zeta, head.raw_omega0]
    phys_ids = {id(p) for p in phys_params}
    other_params = [p for p in head.parameters() if id(p) not in phys_ids]
    opt = torch.optim.Adam(
        [
            {"params": other_params, "lr": lr},
            {"params": phys_params, "lr": lr * 2.0},
        ]
    )

    def eval_pde() -> float:
        with torch.enable_grad():
            _, res, _, _, _ = head.forward_with_residual(
                make_ctx(), t_coord, dt=dt, compute_residual=True,
                external_forcing=target_f, external_target=target_u,
            )
            assert res is not None
            return res.pow(2).mean().item()

    initial_pde = eval_pde()
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        if t_coord.grad is not None:
            t_coord.grad = None
        _, res, fit_loss, _, _ = head.forward_with_residual(
            make_ctx(), t_coord, dt=dt, compute_residual=True,
            external_forcing=target_f, external_target=target_u,
        )
        assert res is not None and fit_loss is not None
        pde_loss = res.pow(2).mean()
        loss = 10.0 * fit_loss + pde_loss
        loss.backward()
        opt.step()

    final_pde = eval_pde()
    zeta_est, omega0_est = [p.item() for p in head.physical_params()]
    assert final_pde < initial_pde * 0.08, (
        f"PDE residual did not drop enough: {initial_pde:.4e} -> {final_pde:.4e}"
    )
    assert abs(zeta_est - zeta_true) < 0.10, (
        f"zeta estimate out of tolerance: est={zeta_est:.4f}, true={zeta_true:.4f}"
    )
    assert abs(omega0_est - omega0_true) < 0.20, (
        f"omega0 estimate out of tolerance: est={omega0_est:.4f}, true={omega0_true:.4f}"
    )
    print(
        f"PASS: PINN system ID on {device} | "
        f"zeta {zeta_est:.4f} (true {zeta_true}) | "
        f"omega0 {omega0_est:.4f} (true {omega0_true}) | "
        f"pde {initial_pde:.3e} -> {final_pde:.3e}"
    )


def _stress_controllers(model: nn.Module) -> None:
    """
    AdaptivePhysicsController now starts as an identity (zero output layer), which would make the
    modulation nearly constant across tokens and samples. Tests that must exercise genuinely
    per-token, per-sample time-varying dynamics re-randomise the output layer with PyTorch's
    default Linear init (the previous behaviour).
    """
    for module in model.modules():
        if isinstance(module, AdaptivePhysicsController):
            module.net[-1].reset_parameters()


@_strict_fp32
def test_conv_equivalence(
    d_model: int = 96,
    n_scales: int = 3,
    batch_size: int = 3,
    seq_lengths: Tuple[int, ...] = (1, 7, 64, 256, 320),
    seeds: Tuple[int, ...] = (0, 42),
    device_str: str = "auto",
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
        _stress_controllers(ctrl)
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
    rtol: float = 1e-4,
    atol: float = 1e-5,
) -> None:
    device = select_device(device_str)
    checked = 0
    max_diff_seen = 0.0
    for mode in ("auto", "scan"):
        for seed in seeds:
            torch.manual_seed(seed)
            model = RawResonantPINNLMv2(
                d_model=d_model, n_layers=n_layers, n_scales=n_scales, conv_mode=mode
            ).to(device)
            _stress_controllers(model)
            model.eval()
            x_orig = torch.randint(0, 256, (batch_size, seq_len), device=device, dtype=torch.long)
            t_orig = model.make_t_coord(batch_size, seq_len, device, requires_grad=True)
            logits_orig, u_orig, res_orig, _, _, _ = model(
                x_orig, t_coord=t_orig, compute_residual=True, bidirectional_physics=True
            )
            assert res_orig is not None
            for cutoff in cutoffs:
                if cutoff >= seq_len:
                    continue
                x_mut = x_orig.clone()
                future = torch.randint(0, 256, (batch_size, seq_len - cutoff), device=device)
                future = torch.where(future == x_mut[:, cutoff:], (future + 1) % 256, future)
                x_mut[:, cutoff:] = future
                t_mut = model.make_t_coord(batch_size, seq_len, device, requires_grad=True)
                logits_mut, u_mut, res_mut, _, _, _ = model(
                    x_mut, t_coord=t_mut, compute_residual=True, bidirectional_physics=True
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
    rtol: float = 1e-4,
    atol: float = 1e-4,
    log_gamma_scale: Optional[float] = 2.0,
) -> None:
    """
    Parallel forward == prefill + steps == pure steps == multi-chunk prefill with carried state,
    for both the content-adaptive (scan) and the static LTI (conv/FFT) mixer paths.
    log_gamma_scale selects the gamma law under test (a float = log law, None = legacy additive law).
    """
    device = select_device(device_str)
    max_diff = 0.0
    checked = 0
    for adaptive in (True, False):
        for seed in seeds:
            torch.manual_seed(seed)
            model = RawResonantPINNLMv2(
                d_model=d_model,
                n_layers=n_layers,
                n_scales=n_scales,
                conv_mode="auto",
                use_adaptive=adaptive,
                log_gamma_scale=log_gamma_scale,
            ).to(device)
            _stress_controllers(model)
            model.eval()
            tokens = torch.randint(0, 256, (batch_size, seq_len), device=device, dtype=torch.long)
            with torch.no_grad():
                logits_par, *_ = model(tokens, t_coord=None, compute_residual=False)
                l_pre, st = model.prefill(tokens[:, :150])
                steps = []
                for t in range(150, seq_len):
                    lt, st = model.step(tokens[:, t], state=st)
                    steps.append(lt)
                logits_hyb = torch.cat([l_pre, torch.stack(steps, dim=1)], dim=1)

                st_pure = model.init_state(batch_size, device)
                pure = []
                for t in range(seq_len):
                    lt, st_pure = model.step(tokens[:, t], state=st_pure)
                    pure.append(lt)
                logits_pure = torch.stack(pure, dim=1)

                # Multi-chunk prefill with carried state: T > 1 with state != None, including a
                # length-1 chunk and the attention KV-cache mask path.
                cuts = sorted(
                    {
                        0,
                        seq_len // 9,
                        (3 * seq_len) // 8,
                        (3 * seq_len) // 8 + 1,
                        (5 * seq_len) // 8,
                        seq_len,
                    }
                )
                st_chunk, chunk_outs = None, []
                for lo, hi in zip(cuts[:-1], cuts[1:]):
                    lc, st_chunk = model.prefill(tokens[:, lo:hi], state=st_chunk)
                    chunk_outs.append(lc)
                logits_chunk = torch.cat(chunk_outs, dim=1)

                # Verify zero cross-batch contamination (B=1 vs B>1 slice 0)
                logits_single, _ = model.prefill(tokens[:1])

            tag = f"adaptive={adaptive}, seed={seed}"
            d1 = (logits_par - logits_hyb).abs().max().item()
            d2 = (logits_par - logits_pure).abs().max().item()
            d3 = (logits_par - logits_chunk).abs().max().item()
            d_batch = (logits_par[:1] - logits_single).abs().max().item()
            max_diff = max(max_diff, d1, d2, d3, d_batch)
            checked += 4
            assert torch.allclose(logits_par, logits_hyb, rtol=rtol, atol=atol), (
                f"hybrid diff {d1:.3e} ({tag})"
            )
            assert torch.allclose(logits_par, logits_pure, rtol=rtol, atol=atol), (
                f"pure diff {d2:.3e} ({tag})"
            )
            assert torch.allclose(logits_par, logits_chunk, rtol=rtol, atol=atol), (
                f"chunked-prefill diff {d3:.3e} ({tag})"
            )
            assert torch.allclose(logits_par[:1], logits_single, rtol=rtol, atol=atol), (
                f"batch contamination detected: B=1 vs B={batch_size} diff={d_batch:.3e} ({tag})"
            )
    law = "additive (legacy)" if log_gamma_scale is None else f"log, scale {log_gamma_scale:g}"
    print(
        f"PASS: {checked} recurrent, chunked-prefill & batch-independence checks "
        f"(adaptive on/off, T={seq_len}, gamma law={law}) on {device} | max_abs_diff={max_diff:.2e}"
    )


@_strict_fp32
def test_adaptive_identity_init(
    d_model: int = 96,
    n_scales: int = 3,
    batch_size: int = 2,
    seq_len: int = 64,
    seeds: Tuple[int, ...] = (0, 42),
    device_str: str = "auto",
    gamma_rtol: float = 1e-3,
    gamma_atol: float = 5e-4,
    omega_atol: float = 2e-3,
    phase_atol: float = 1e-6,
) -> None:
    """
    A freshly initialised AdaptivePhysicsController must leave the mixer's static physics
    (gamma, omega, phase) essentially unchanged, so the designed slow-scale spectrum is what
    training actually starts from. With PyTorch's default Linear init p_under = p_over = 0.5,
    which scaled every gamma by ~1.5 (log law; +0.25 absolute in the legacy law) and halved
    every omega. Checked for the log law (relative gamma change) and the legacy additive law
    (absolute gamma change).
    """
    device = select_device(device_str)
    worst_g_log = worst_g_add = worst_w = worst_p = 0.0
    for law in (2.0, None):  # log law (default), legacy additive law
        for seed in seeds:
            torch.manual_seed(seed)
            mixer = HierarchicalCausalResonantMixer(d_model=d_model, n_scales=n_scales).to(device)
            ctrl = AdaptivePhysicsController(d_model, n_scales=n_scales, log_gamma_scale=law).to(device)
            mixer.eval()
            ctrl.eval()
            x = torch.randn(batch_size, seq_len, d_model, device=device)
            with torch.no_grad():
                g_eff, w_eff, p_eff = mixer.get_physical_params(ctrl(x))  # (B, D, T)
                g_st, w_st, p_st = mixer.get_physical_params(None)        # (D,)
            g_st3 = g_st.view(1, -1, 1)
            if law is None:
                worst_g_add = max(worst_g_add, (g_eff - g_st3).abs().max().item())
            else:
                worst_g_log = max(worst_g_log, ((g_eff - g_st3).abs() / g_st3).max().item())
            worst_w = max(worst_w, (w_eff - w_st.view(1, -1, 1)).abs().max().item())
            worst_p = max(worst_p, (p_eff - p_st.view(1, -1, 1)).abs().max().item())
    assert worst_g_log < gamma_rtol, f"controller shifts gamma at init (log law): max rel dgamma={worst_g_log:.3e}"
    assert worst_g_add < gamma_atol, f"controller shifts gamma at init (additive law): max |dgamma|={worst_g_add:.3e}"
    assert worst_w < omega_atol, f"controller shifts omega at init: max |domega|={worst_w:.3e}"
    assert worst_p < phase_atol, f"controller shifts phase at init: max |dphase|={worst_p:.3e}"
    print(
        f"PASS: adaptive controller is identity at init on {device} | log law max rel dgamma={worst_g_log:.2e} | "
        f"additive law max|dgamma|={worst_g_add:.2e} | max|domega|={worst_w:.2e} max|dphase|={worst_p:.2e}"
    )


@_strict_fp32
def test_kernel_len_consistency(
    d_model: int = 96,
    n_scales: int = 3,
    seq_len: int = 200,
    batch_size: int = 2,
    device_str: str = "auto",
    rtol: float = 1e-4,
    atol: float = 1e-4,
) -> None:
    """
    max_kernel_len must never make forward() diverge from the exact recurrent prefill()/step()
    path: it is ignored (with a warning) so training and generation stay the same system.
    """
    device = select_device(device_str)
    max_diff = 0.0
    for adaptive in (True, False):
        torch.manual_seed(0)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model = RawResonantPINNLMv2(
                d_model=d_model,
                n_layers=2,
                n_scales=n_scales,
                use_adaptive=adaptive,
                max_kernel_len=16,
                attn_every=0,
            ).to(device)
        assert any("max_kernel_len is ignored" in str(w.message) for w in caught), (
            "expected a warning when max_kernel_len is set"
        )
        _stress_controllers(model)
        model.eval()
        x = torch.randint(0, 256, (batch_size, seq_len), device=device, dtype=torch.long)
        with torch.no_grad():
            par, *_ = model(x, t_coord=None, compute_residual=False)
            pre, _ = model.prefill(x)
        diff = (par - pre).abs().max().item()
        max_diff = max(max_diff, diff)
        assert torch.allclose(par, pre, rtol=rtol, atol=atol), (
            f"forward/prefill mismatch with max_kernel_len set (adaptive={adaptive}): {diff:.3e}"
        )
    print(
        f"PASS: max_kernel_len ignored with warning; forward == prefill (adaptive on/off) on "
        f"{device} | max_abs_diff={max_diff:.2e}"
    )


@_strict_fp32
def test_legacy_gamma_law(
    d_model: int = 96,
    n_scales: int = 3,
    batch_size: int = 3,
    seq_len: int = 40,
    device_str: str = "auto",
    atol: float = 1e-6,
) -> None:
    """
    Checkpoints written before the log law must keep meaning the same function. Loading their
    weights under the log law raises no error and silently degrades the model (measured on small
    checkpoints: validation bpb 2.32 -> 2.63 and 2.21 -> 2.42), so this pins down three things:

      1. apply_legacy_config_defaults(): a config without 'log_gamma_scale' means the additive law
         (None), an explicit value is kept, the input is not mutated, and configs written by
         resonant_pinn_v2_fixed.py (a different gamma law) are refused.
      2. With log_gamma_scale=None the controller + mixer reproduce an independent re-statement of
         the original law, computed from the controller's raw outputs
             gamma = max(gamma_static + 0.6*tanh(a) + 0.5*p_over, 1e-4)
             omega = (omega_static + 0.4*tanh(b)) * p_under
             phase = phase_static + (pi/4)*tanh(c)
         for per-token (B, S, T) and per-step (B, S) modulation, including entries on the 1e-4
         floor, while the log law gives a clearly different gamma from the same weights.
      3. A config-less legacy checkpoint restores bit-for-bit through apply_legacy_config_defaults(),
         whereas the naive restore under the log law changes the logits, and a legacy-law model keeps
         forward == prefill == step.
    """
    device = select_device(device_str)

    # --- 1. config handling -------------------------------------------------------------------
    old_cfg = {"d_model": d_model, "n_layers": 2, "n_scales": n_scales}
    before = dict(old_cfg)
    restored_cfg = apply_legacy_config_defaults(old_cfg)
    assert old_cfg == before, "apply_legacy_config_defaults mutated its input"
    assert restored_cfg["log_gamma_scale"] is None, "a config without log_gamma_scale must restore the additive law"
    assert apply_legacy_config_defaults({**old_cfg, "log_gamma_scale": 1.5})["log_gamma_scale"] == 1.5, (
        "an explicit log_gamma_scale must be kept"
    )
    for foreign in ({"gamma_mod": "relative"}, {"gamma_range": 4.0}):
        try:
            apply_legacy_config_defaults({**old_cfg, **foreign})
        except ValueError:
            pass
        else:
            raise AssertionError(f"config with {sorted(foreign)} (resonant_pinn_v2_fixed.py) was accepted")

    # --- 2. the legacy law against an independent reference --------------------------------------
    d_scale = d_model // n_scales
    torch.manual_seed(0)
    mixer = HierarchicalCausalResonantMixer(d_model=d_model, n_scales=n_scales).to(device).eval()
    with torch.no_grad():
        # near-zero static damping in the first and last scale: the 1e-4 floor has to bite there
        mixer.raw_gamma[: d_scale // 2] = -12.0
        mixer.raw_gamma[-(d_scale // 2):] = -12.0
    ctrl = AdaptivePhysicsController(d_model, n_scales=n_scales, log_gamma_scale=None).to(device).eval()
    ctrl.net[-1].reset_parameters()  # the identity init would make every modulation trivial
    with torch.no_grad():
        bias = ctrl.net[-1].bias.view(n_scales, 5)
        bias[0::2, 0] -= 1.5   # strongly negative gamma shift on every other scale
        bias[:, 3] += 1.0      # lean underdamped, so p_over is small and the floor is reached
        bias[:, 4] -= 1.0
    ctrl_log = AdaptivePhysicsController(d_model, n_scales=n_scales, log_gamma_scale=2.0).to(device).eval()
    ctrl_log.load_state_dict(ctrl.state_dict())

    def reference(raw: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Original (pre-log-law) physics from raw controller outputs (B, T, S, 5) -> (B, T, D)."""
        a, b, c, l_under, l_over = raw.unbind(-1)
        p_over = torch.sigmoid(l_over - l_under)
        p_under = torch.sigmoid(l_under - l_over)

        def per_channel(t: torch.Tensor) -> torch.Tensor:  # (B, T, S) -> (B, T, D)
            return t.repeat_interleave(d_scale, dim=-1)

        g_static = F.softplus(mixer.raw_gamma.float()) + 1e-4
        unclamped = g_static + per_channel(0.6 * torch.tanh(a) + 0.5 * p_over)
        omega = (mixer.omega.float() + per_channel(0.4 * torch.tanh(b))) * per_channel(p_under)
        phase = mixer.phase.float() + per_channel((math.pi / 4.0) * torch.tanh(c))
        return unclamped.clamp(min=1e-4), omega, phase, unclamped

    h = torch.randn(batch_size, seq_len, d_model, device=device)
    with torch.no_grad():
        mod = ctrl(h)
        assert "delta_gamma" in mod and "delta_log_gamma" not in mod, (
            "log_gamma_scale=None must produce the additive delta_gamma"
        )
        g, w, p = mixer.get_physical_params(mod)  # (B, D, T)
        raw = ctrl.net(h).float().view(batch_size, seq_len, n_scales, 5)
        g_ref, w_ref, p_ref, g_unclamped = reference(raw)

        step_in = h[:, 0]  # (B, D) -> per-step modulation (B, S) -> physics (B, D)
        gs, ws, ps = mixer.get_physical_params(ctrl(step_in))
        raw_s = ctrl.net(step_in).float().view(batch_size, 1, n_scales, 5)
        gs_ref, ws_ref, ps_ref, _ = reference(raw_s)

        g_log, _, _ = mixer.get_physical_params(ctrl_log(h))

    to_bdt = lambda t: t.permute(0, 2, 1)  # (B, T, D) -> (B, D, T)
    worst = max(
        (g - to_bdt(g_ref)).abs().max().item(),
        (w - to_bdt(w_ref)).abs().max().item(),
        (p - to_bdt(p_ref)).abs().max().item(),
        (gs - gs_ref[:, 0]).abs().max().item(),
        (ws - ws_ref[:, 0]).abs().max().item(),
        (ps - ps_ref[:, 0]).abs().max().item(),
    )
    assert worst < atol, f"legacy gamma/omega/phase deviate from the original law: max abs diff {worst:.3e}"
    n_floor = int((g_unclamped < 1e-4).sum().item())
    assert 0 < n_floor < g_unclamped.numel(), (
        f"test setup is vacuous: {n_floor}/{g_unclamped.numel()} entries on the 1e-4 floor"
    )
    d_law = (g_log - g).abs().max().item()
    assert d_law > 1e-2, f"log law and legacy law give the same gamma (max diff {d_law:.2e}); legacy branch unexercised"

    # --- 3. a config-less checkpoint restores exactly; the naive restore does not ---------------
    torch.manual_seed(1)
    kw = dict(d_model=d_model, n_layers=2, n_scales=n_scales, attn_every=0)
    legacy = RawResonantPINNLMv2(**kw, log_gamma_scale=None).to(device)
    _stress_controllers(legacy)
    legacy.eval()
    state = {k: v.detach().clone() for k, v in legacy.state_dict().items()}
    restored = RawResonantPINNLMv2(**apply_legacy_config_defaults(old_cfg)).to(device)  # attn_every=0 by default
    restored.load_state_dict(state)
    naive = RawResonantPINNLMv2(**kw).to(device)  # default log law: what v3 did to such checkpoints
    naive.load_state_dict(state)
    restored.eval()
    naive.eval()
    tokens = torch.randint(0, 256, (2, 96), device=device, dtype=torch.long)
    with torch.no_grad():
        out_legacy, *_ = legacy(tokens, t_coord=None, compute_residual=False)
        out_restored, *_ = restored(tokens, t_coord=None, compute_residual=False)
        out_naive, *_ = naive(tokens, t_coord=None, compute_residual=False)
    d_restore = (out_legacy - out_restored).abs().max().item()
    d_naive = (out_legacy - out_naive).abs().max().item()
    assert d_restore < atol, f"config-less checkpoint did not restore the same function: {d_restore:.3e}"
    assert d_naive > 1e-3, f"naive log-law restore leaves the logits unchanged ({d_naive:.2e}); check is vacuous"

    print(
        f"PASS: legacy additive gamma law preserved on {device} | max|diff vs reference|={worst:.1e} "
        f"({n_floor}/{g_unclamped.numel()} entries on the 1e-4 floor, log-vs-additive gamma differ by {d_law:.2f}) | "
        f"config-less checkpoint restores exactly ({d_restore:.1e}); naive log-law restore moves logits by {d_naive:.2f}"
    )

    # --- and a legacy-law model must keep forward == prefill == step -------------------------------
    test_recurrent_equivalence(
        d_model=d_model, n_layers=2, n_scales=n_scales, seq_len=200,
        seeds=(0,), device_str=device_str, log_gamma_scale=None,
    )


def run_all_self_tests(args: argparse.Namespace) -> None:
    print("=== Running Full Self-Test Suite (v2) ===")
    test_conv_equivalence(
        d_model=min(args.d_model, 96),
        n_scales=min(args.n_scales, 3),
        device_str=args.device,
    )
    test_pinn_system_identification(device_str=args.device)
    test_causality(
        d_model=min(args.d_model, 96),
        n_layers=min(args.layers, 2),
        n_scales=min(args.n_scales, 3),
        device_str=args.device,
    )
    test_recurrent_equivalence(
        d_model=min(args.d_model, 96),
        n_layers=min(args.layers, 2),
        n_scales=min(args.n_scales, 3),
        device_str=args.device,
    )
    test_adaptive_identity_init(
        d_model=min(args.d_model, 96),
        n_scales=min(args.n_scales, 3),
        device_str=args.device,
    )
    test_kernel_len_consistency(
        d_model=min(args.d_model, 96),
        n_scales=min(args.n_scales, 3),
        device_str=args.device,
    )
    test_legacy_gamma_law(
        d_model=min(args.d_model, 96),
        n_scales=min(args.n_scales, 3),
        device_str=args.device,
    )
    print("=== All Self-Tests Passed ===\n")


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def decode_prompt_arg(prompt: str) -> bytes:
    # Converts literal '\n', '\r\n', '\t' from Windows shells into real whitespace bytes
    return (
        prompt.replace("\\r\\n", "\n")
        .replace("\\n", "\n")
        .replace("\\t", "\t")
        .encode("utf-8")
    )


def apply_legacy_config_defaults(cfg: Dict[str, object]) -> Dict[str, object]:
    """
    Fill in model-config keys that older checkpoints do not have.

    A checkpoint without 'log_gamma_scale' was trained with the additive gamma law, so it is restored
    with log_gamma_scale=None. Defaulting it to the log law would load the same weights into a
    different function without any error (measured on small checkpoints trained before the log law:
    validation bpb 2.32 -> 2.63 and 2.21 -> 2.42).
    """
    cfg = dict(cfg)
    if "gamma_mod" in cfg or "gamma_range" in cfg:
        raise ValueError(
            "This checkpoint was written by resonant_pinn_v2_fixed.py (gamma_mod/gamma_range in its "
            "config). Its relative-gamma law is not the log law of this script; load it with that script."
        )
    cfg.setdefault("attn_every", 0)
    cfg.setdefault("use_feedback", True)
    cfg.setdefault("adaptive_every", 1)
    cfg.setdefault("log_gamma_scale", None)  # None = legacy additive law
    cfg.setdefault("pinn_modes", 1)
    return cfg


def make_probe_windows(data: torch.Tensor, win: int, n_win: int = 16) -> Optional[torch.Tensor]:
    """
    Deterministic, evenly spread (n_win, win) byte windows taken from inside the blocks of `data`
    (1-D or 2-D uint8). Used to measure what the adaptive scan actually applies on real text.
    Returns None if `data` has no block at least `win` bytes long.
    """
    d2 = data.unsqueeze(0) if data.dim() == 1 else data
    rows, cols = d2.shape
    if rows == 0 or win <= 0 or cols < win:
        return None
    per_row = max(1, math.ceil(n_win / rows))
    out: List[torch.Tensor] = []
    for r in range(rows):
        for k in range(per_row):
            if len(out) == n_win:
                break
            c = 0 if per_row == 1 else (k * (cols - win)) // (per_row - 1)
            out.append(d2[r, c:c + win])
    return torch.stack(out).long()


@torch.no_grad()
def _effective_gamma_per_layer(model: RawResonantPINNLMv2, tokens: torch.Tensor) -> List[torch.Tensor]:
    """Per resonant layer, the (B, D, T) decay the adaptive scan actually uses on `tokens`."""
    out: List[torch.Tensor] = []
    h = model.embed_drop(model.stem(model.byte_embed(tokens)))
    for block in model.blocks:
        if isinstance(block, HierarchicalResonantBlock):
            h_norm = block.norm1(h)
            if block.adapt is not None:
                mod = block.adapt(h_norm)
                g_eff, _, _ = block.mixer.get_physical_params(mod)
                out.append(g_eff)
                h = h + block.resid_drop(block.mixer(h_norm, modulation=mod))
            else:
                h = h + block.resid_drop(block.mixer(h_norm, modulation=None))
            h = h + block.resid_drop(block.mlp(block.norm2(h)))
        else:
            h = block(h)
    return out


@torch.no_grad()
def print_training_and_physics_report(
    model: RawResonantPINNLMv2,
    sample_bytes: bytes,
    best_val_bpb: float,
    best_step: int,
    total_elapsed: float,
    total_tokens: int,
    gen_seconds: float,
    gen_bytes: int,
    device: torch.device,
    probe_tokens: Optional[torch.Tensor] = None,
) -> None:
    model.eval()
    print("\n=== Training & Physics Summary ===")
    if total_elapsed > 0.0 and total_tokens > 0:
        print(
            f"Best val_bpb: {best_val_bpb:.3f} (step {best_step}) | "
            f"Total time: {total_elapsed:.1f}s | Avg throughput: {total_tokens / total_elapsed:,.0f} tok/s"
        )
    print(
        f"Generation: {gen_bytes} bytes in {gen_seconds * 1000.0:.1f} ms "
        f"({gen_bytes / max(1e-6, gen_seconds):,.0f} bytes/s)"
    )

    zeta_t, omega0_t = model.dynamics.physical_params()
    zeta = zeta_t.mean().item()
    omega0 = omega0_t.mean().item()
    if model.dynamics.n_modes > 1:
        print(
            f"Dynamics modes ({model.dynamics.n_modes}): "
            f"zeta [{zeta_t.min().item():.4f}..{zeta_t.max().item():.4f}] | "
            f"omega0 [{omega0_t.min().item():.4f}..{omega0_t.max().item():.4f}]"
        )
    coeffs = model.dynamics.coeffs().detach().cpu().tolist()
    op_names = [
        "u^3", "u^2*du/dt", "u*du/dt", "|u|*du/dt",
        "(du/dt)^3", "(sin(u)-u)", "u^2", "|du/dt|*u",
    ]
    active_terms = [
        f"{c:+.4f}*{name}" for c, name in zip(coeffs, op_names) if abs(c) >= 1e-3
    ]
    extra_eq = " ".join(active_terms) if active_terms else "(all pruned < 1e-3)"
    print(
        f"Governing ODE: d^2u/dt^2 + 2*({zeta:.4f})*({omega0:.4f})*du/dt "
        f"+ ({omega0:.4f})^2*u {extra_eq} + 0.15*tanh(neural_res) = forcing"
    )
    print("Operator coeffs: " + ", ".join(f"{n}={c:+.4f}" for n, c in zip(op_names, coeffs)))
    print(
        "Note: in LM training the forcing term is learned (forcing_proj(h)), so zeta/omega0/coeffs "
        "above are not identified from data; they are only identifiable with externally supplied "
        "forcing (see --test-pinn)."
    )

    # Per-scale oscillator half-life and frequency spectrum across resonant layers
    resonant_blocks = [b for b in model.blocks if isinstance(b, HierarchicalResonantBlock)]
    n_attn = sum(1 for b in model.blocks if isinstance(b, CausalAttentionBlock))
    n_adapt_blocks = sum(1 for b in resonant_blocks if b.adapt is not None)
    print(
        f"Architecture mix: {len(resonant_blocks)} resonant blocks ({n_adapt_blocks} adaptive, "
        f"gamma law={'additive (legacy)' if model.log_gamma_scale is None else f'log, scale {model.log_gamma_scale:g}'}) "
        f"+ {n_attn} causal attention blocks | "
        f"feedback={model.use_feedback} | pinn_modes={model.pinn_modes}"
    )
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
            print(
                f"Scale {s} static spectrum: gamma [{g_all.min().item():.4f}..{g_all.max().item():.4f}] | "
                f"half-life [{hl_all.min().item():.1f}..{hl_all.max().item():.1f}] bytes | "
                f"|omega| [{w_all.min().item():.3f}..{w_all.max().item():.3f}] rad/byte"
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

        # Decay the adaptive scan actually applied (the static spectrum above ignores modulation).
        # Measured on real validation windows when available: the generated sample can be tiny or
        # degenerate (e.g. a run of spaces) and is then a poor guide to what the controller does.
        if probe_tokens is not None and probe_tokens.numel() > 0:
            probe = probe_tokens.to(device)
            probe_label = f"{probe.shape[0]} validation windows x {probe.shape[1]} bytes"
        else:
            probe = toks
            probe_label = f"the generated sample ({toks.shape[1]} bytes; may be unrepresentative)"
        eff_gamma_layers = _effective_gamma_per_layer(model, probe)
        if eff_gamma_layers:
            gamma_floor = 1e-4 if model.log_gamma_scale is None else 1e-5
            law = (
                "legacy additive law: gamma_static + 0.6*tanh + 0.5*p_over"
                if model.log_gamma_scale is None
                else f"log law: gamma_static*exp(delta), |delta|<={model.log_gamma_scale:g}, "
                     f"+0.8*p_over in the overdamped regime"
            )
            print(f"Effective decay used by the adaptive scan over {probe_label} ({law}):")
            for s in range(model.n_scales):
                sl = slice(s * d_scale, (s + 1) * d_scale)
                g_eff_s = torch.cat([g[:, sl, :].reshape(-1) for g in eff_gamma_layers]).detach().cpu()
                hl_eff = math.log(2.0) / g_eff_s
                q10, q50, q90 = torch.quantile(
                    hl_eff, torch.tensor([0.1, 0.5, 0.9], dtype=hl_eff.dtype)
                ).tolist()
                long_frac = (hl_eff > 16.0).float().mean().item()
                on_floor = (g_eff_s <= gamma_floor * 1.0001).float().mean().item()
                print(
                    f"  Scale {s}: half-life p10/median/p90 = {q10:.1f}/{q50:.1f}/{q90:.1f} bytes | "
                    f">16 bytes: {100.0 * long_frac:.1f}% | "
                    f"on the {gamma_floor:g} gamma floor (zero gradient): {100.0 * on_floor:.1f}%"
                )

        if p_under_layers:
            p_under = torch.stack(p_under_layers, dim=0).mean(dim=0)  # (L, S)
            dg_mean = torch.stack(dg_layers, dim=0).mean(dim=0)       # (L, S)
            b_arr = toks[0]
            ws_mask = (b_arr == 9) | (b_arr == 10) | (b_arr == 13) | (b_arr == 32)
            alnum_mask = (
                ((b_arr >= 48) & (b_arr <= 57))
                | ((b_arr >= 65) & (b_arr <= 90))
                | ((b_arr >= 97) & (b_arr <= 122))
            )
            punct_mask = (~ws_mask) & (~alnum_mask) & (b_arr >= 33) & (b_arr <= 126)

            print("Adaptive physics regime by token type (mean across layers):")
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


def train(args: argparse.Namespace) -> None:
    if args.test_pinn:
        test_pinn_system_identification(device_str=args.device)
        return
    if args.test_conv:
        test_conv_equivalence(
            d_model=args.d_model, n_scales=args.n_scales,
            device_str=args.device,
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
    if args.test_init:
        test_adaptive_identity_init(
            d_model=args.d_model, n_scales=args.n_scales, device_str=args.device,
        )
        return
    if args.test_kernel_len:
        test_kernel_len_consistency(
            d_model=args.d_model, n_scales=args.n_scales, device_str=args.device,
        )
        return
    if args.test_legacy:
        test_legacy_gamma_law(
            d_model=args.d_model, n_scales=args.n_scales, device_str=args.device,
        )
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
            # Older checkpoints lack several keys; a missing log_gamma_scale means the additive law
            cfg = apply_legacy_config_defaults(cfg)
            model = RawResonantPINNLMv2(**cfg).to(device)
        else:
            # A checkpoint without a config predates the log law, so it was trained with the additive law
            model = RawResonantPINNLMv2(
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
                log_gamma_scale=None,
                pinn_modes=args.pinn_modes,
            ).to(device)
        model.load_state_dict(ckpt["model_state_dict"])
        print(
            f"Loaded checkpoint: {args.save_path} | step={ckpt.get('step', '?')} | "
            f"val_bpb={ckpt.get('val_bpb', float('nan')):.3f} | "
            f"adaptive={model.use_adaptive} | short_conv={model.use_short_conv} | "
            f"feedback={model.use_feedback} | gamma law="
            f"{'additive (legacy checkpoint)' if model.log_gamma_scale is None else f'log (scale {model.log_gamma_scale})'}"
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

    if not args.skip_tests:
        run_all_self_tests(args)

    torch.manual_seed(args.seed)

    raw_bytes, data_source = load_training_bytes(
        args.data, clean_whitespace=not args.keep_raw_whitespace
    )
    # 1 byte per character (8x less RAM than int64 and avoids Python int list overhead)
    if raw_bytes:
        tensor_data = torch.frombuffer(bytearray(raw_bytes), dtype=torch.uint8)
    else:
        tensor_data = torch.empty(0, dtype=torch.uint8)
    train_data, val_data = split_corpus_blocks(
        tensor_data, seq_len=args.seq_len, val_fraction=0.1, seed=args.seed
    )
    if device.type != "cpu":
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
            # A missing log_gamma_scale means the checkpoint was trained with the additive law
            model_cfg = apply_legacy_config_defaults(ckpt_cfg)
            model_cfg["dropout"] = args.dropout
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
                "log_gamma_scale": None,  # no config => written before the log law => additive
                "pinn_modes": args.pinn_modes,
            }
        model = RawResonantPINNLMv2(**model_cfg).to(device)
        model.load_state_dict(resume_ckpt["model_state_dict"])
        if isinstance(resume_ckpt.get("step"), int):
            start_step = int(resume_ckpt["step"])
            best_step = start_step
        if resume_ckpt.get("val_bpb") is not None:
            best_val_bpb = float(resume_ckpt["val_bpb"])
        train_meta = resume_ckpt.get("train_meta", {})
        if train_meta:
            if train_meta.get("seq_len") not in (None, args.seq_len) or train_meta.get("seed") not in (None, args.seed):
                print(
                    f"Warning: checkpoint trained with seq_len={train_meta.get('seq_len')}, "
                    f"seed={train_meta.get('seed')}, current run has seq_len={args.seq_len}, seed={args.seed}."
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
        }
        model = RawResonantPINNLMv2(**model_cfg).to(device)

    param_groups, n_decay, n_no_decay = build_optimizer_param_groups(
        model, weight_decay=args.weight_decay
    )
    optimizer = torch.optim.AdamW(param_groups, lr=args.lr)
    opt_loaded = False
    if resume_ckpt is not None and "optimizer_state_dict" in resume_ckpt and not args.reset_optimizer:
        optimizer.load_state_dict(resume_ckpt["optimizer_state_dict"])
        opt_loaded = True

    if resume_ckpt is not None:
        warmup_steps = min(max(20, args.steps // 20), 400, args.steps)
        if start_step > 0:
            # Advance batch sampling seed while keeping split_corpus_blocks identical
            torch.manual_seed(args.seed + start_step)
    else:
        warmup_steps = min(max(10, args.steps // 10), args.steps)

    print(
        f"Device: {device} | amp: {'bf16' if use_amp else 'off'} | "
        f"data: {data_source} ({train_data.device}) | scales: {model_cfg['n_scales']} | "
        f"conv_mode: {model_cfg['conv_mode']} | adaptive: {model_cfg['use_adaptive']} "
        f"(every={model_cfg['adaptive_every']}, lg_scale={model_cfg['log_gamma_scale']}) | "
        f"short_conv: {model_cfg['use_short_conv']} | feedback: {model_cfg['use_feedback']} "
        f"(modes={model_cfg['pinn_modes']}) | attn_every: {model_cfg['attn_every']} (h={model_cfg['attn_heads']}) | "
        f"dropout: {model_cfg['dropout']} | seq_len: {args.seq_len} | batch: {args.batch_size} | "
        f"Corpus bytes: {tensor_data.numel()} "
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

    model.train()
    tokens_per_step = args.batch_size * args.seq_len
    total_target_steps = start_step + args.steps
    t0 = time.time()

    use_physics_loss = (
        args.pinn_weight > 0.0
        or args.thermo_weight > 0.0
        or args.quantum_weight > 0.0
    )

    for local_step in range(1, args.steps + 1):
        global_step = start_step + local_step
        lr_mult = get_lr_multiplier(local_step, args.steps, warmup_steps)
        for group in optimizer.param_groups:
            group["lr"] = args.lr * lr_mult

        x, y = get_batch(train_data, args.batch_size, args.seq_len, device)
        t_coord = (
            model.make_t_coord(
                args.batch_size, args.seq_len, device, requires_grad=True
            )
            if use_physics_loss
            else None
        )

        optimizer.zero_grad(set_to_none=True)
        amp_ctx = (
            torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
            if use_amp
            else nullcontext()
        )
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
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()

        if local_step % args.log_every == 0 or local_step == 1:
            elapsed = time.time() - t0
            tok_s = (local_step * tokens_per_step) / max(1e-6, elapsed)
            eta_s = max(0.0, (args.steps - local_step) * (elapsed / local_step))
            val_bpb = estimate_val_bpc(
                model, val_data, args.batch_size, args.seq_len, device, use_amp=use_amp
            )
            best_mark = ""
            if val_bpb < best_val_bpb:
                best_val_bpb = val_bpb
                best_step = global_step
                best_mark = "*"
                if args.save_path:
                    torch.save(
                        {
                            "model_state_dict": model.state_dict(),
                            "optimizer_state_dict": optimizer.state_dict(),
                            "step": global_step,
                            "val_bpb": val_bpb,
                            "config": model_cfg,
                            "train_meta": {
                                "seq_len": args.seq_len,
                                "seed": args.seed,
                                "data": data_source,
                            },
                        },
                        args.save_path,
                    )
            zeta, omega0 = [p.mean().item() for p in model.dynamics.physical_params()]
            coeffs = model.dynamics.coeffs().detach().cpu().numpy()
            cur_lr = optimizer.param_groups[0]["lr"]
            print(
                f"step {global_step:4d}/{total_target_steps} | lr {cur_lr:.2e} | loss {loss.item():.4f} | "
                f"ce {ce_loss.item():.4f} | pde {pde_loss.item():.5f} | "
                f"thermo {thermo_loss.item():.5f} | quant {quantum_loss.item():.5f} | "
                f"osc {osc_loss.item():.4f} | val_bpb {val_bpb:.3f}{best_mark} | "
                f"zeta {zeta:.3f} w0 {omega0:.3f} | coeffs {coeffs.round(3)} | "
                f"{tok_s:,.0f} tok/s | {elapsed:.1f}s (eta {eta_s:.0f}s)"
            )

    total_elapsed = time.time() - t0
    if args.save_path and os.path.isfile(args.save_path):
        ckpt = torch.load(args.save_path, map_location=device, weights_only=True)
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
        probe_tokens=make_probe_windows(val_data, win=args.seq_len, n_win=16),
    )
    print("\n--- Generated Output (decoded UTF-8, errors replaced) ---")
    print(sample.decode("utf-8", errors="replace"))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train RawResonantPINNLM-v2 (complete high-novelty extension)."
    )
    parser.add_argument("--data", type=str, default="data.txt")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument("--d-model", type=int, default=256)
    parser.add_argument("--layers", type=int, default=6)
    parser.add_argument("--n-scales", type=int, default=4)
    parser.add_argument(
        "--kernel-len", type=int, default=0,
        help="Ignored (warns if > 0): truncating the impulse response would make training "
             "forward() differ from the exact recurrent prefill()/step() used for generation.",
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
    parser.add_argument(
        "--log-gamma-scale", type=float, default=2.0,
        help="Max |delta_log_gamma|: the controller may scale each channel's own gamma by up to "
             "exp(+-scale) (times exp(0.8*p_over)). Checkpoints that predate this option are restored "
             "with the legacy additive law automatically.",
    )
    parser.add_argument("--pinn-modes", type=int, default=1, help="Number of coupled PINN oscillator modes (feeds 2*M trajectory features back).")
    parser.add_argument("--resume", type=str, default="", help="Path to checkpoint to resume training from (adds --steps more steps).")
    parser.add_argument("--reset-optimizer", action="store_true", help="Ignore optimizer_state_dict when resuming.")
    parser.add_argument("--attn-every", type=int, default=3, help="Insert a causal RoPE attention block every N layers (0 = pure resonant).")
    parser.add_argument("--attn-heads", type=int, default=4, help="Number of heads in hybrid causal attention blocks.")
    parser.add_argument("--test-conv", action="store_true")
    parser.add_argument("--test-pinn", action="store_true")
    parser.add_argument("--test-causality", action="store_true")
    parser.add_argument("--test-recurrent", action="store_true")
    parser.add_argument("--test-init", action="store_true", help="Check the adaptive controller starts as an identity.")
    parser.add_argument("--test-kernel-len", action="store_true", help="Check max_kernel_len cannot desync forward() from prefill()/step().")
    parser.add_argument("--test-legacy", action="store_true", help="Check checkpoints that predate the log gamma law keep meaning the additive law.")
    parser.add_argument("--pinn-hidden", type=int, default=64)
    parser.add_argument("--dt", type=float, default=0.05)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--steps", type=int, default=6000)
    parser.add_argument("--lr", type=float, default=1.2e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--pinn-weight", type=float, default=0.05)
    parser.add_argument("--thermo-weight", type=float, default=0.01)
    parser.add_argument("--quantum-weight", type=float, default=0.005)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--save-path", type=str, default="best_hybrid_v2.pt")
    parser.add_argument("--coeff-sparsity", type=float, default=0.002, help="L1 sparsity penalty on discovered nonlinear ODE coeffs during LM training.")
    parser.add_argument("--prompt", type=str, default="First Citizen:\n")
    parser.add_argument("--gen-bytes", type=int, default=320)
    parser.add_argument("--temperature", type=float, default=0.85)
    parser.add_argument("--top-k", type=int, default=0, help="Top-k sampling cutoff (0 = disabled).")
    parser.add_argument("--top-p", type=float, default=0.92, help="Nucleus sampling probability cutoff (1.0 = disabled).")
    parser.add_argument("--repetition-penalty", type=float, default=1.0, help="Penalty >= 1.0 over recent bytes (1.0 = disabled).")
    parser.add_argument("--max-ws-run", type=int, default=2, help="Cap consecutive spaces/newlines during generation (0 = disabled).")
    parser.add_argument("--keep-raw-whitespace", action="store_true", help="Do not collapse 3+ space/newline PDF padding in data.txt.")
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