"""
RawResonantPINNLM-v2  –  Complete High-Novelty Implementation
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
import sys
import time
import warnings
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

# Output ceiling of the controller's damping channel: delta_gamma = _DGAMMA_SCALE * tanh(raw).
# Legacy "additive" mode adds it to gamma directly; "relative" mode uses tanh(raw) = delta_gamma /
# _DGAMMA_SCALE as the exponent of a bounded multiplicative factor instead.
_DGAMMA_SCALE = 0.6
_GAMMA_MOD_MODES = ("relative", "additive")


class AdaptivePhysicsController(nn.Module):
    """
    Produces per-token, per-scale modulation of damping, frequency and regime.
    Output is used both for the resonant mixer coefficients and for the
    learned-dynamics head reference parameters.
    """

    def __init__(self, d_model: int, n_scales: int = 3):
        super().__init__()
        self.n_scales = n_scales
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
        # parameters. With the default Linear init, p_over ~ 0.5 adds ~0.25 to every gamma
        # (via +0.5*p_over) and erases the designed slow-scale / long-memory spectrum.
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
        raw = self.net(h)  # (B, T, S*5)
        B, T, _ = raw.shape
        raw = raw.view(B, T, self.n_scales, 5)

        mod_tanh = torch.tanh(raw[..., :3])
        delta_gamma = mod_tanh[..., 0] * _DGAMMA_SCALE
        delta_omega = mod_tanh[..., 1] * 0.4
        delta_phase = mod_tanh[..., 2] * (math.pi / 4.0)
        regime_logits = raw[..., 3:5]
        regime = F.softmax(regime_logits, dim=-1)  # (B, T, S, 2)

        out = {
            "delta_gamma": delta_gamma,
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
      - Exact O(log T) vectorized parallel associative scan for LTV sequences
      - Exact O(1)-per-step 2-state real IIR recurrence without truncation
      - Cross-scale linear mixing of the real state

    gamma_mod selects how the adaptive controller modulates the per-channel decay rate gamma:
      "relative" (default): gamma_eff = gamma_static * gamma_range**tanh(raw) * (1 + p_over).
          Each channel moves by a bounded factor of its OWN static rate (within
          [1/gamma_range, 2*gamma_range]), so the designed multi-timescale hierarchy survives
          training; gamma_eff stays strictly positive without a clamp (no dead-gradient region).
      "additive" (legacy): gamma_eff = max(gamma_static + 0.6*tanh(raw) + 0.5*p_over, 1e-4).
          The absolute shift swamps every channel whose static gamma is below ~0.2 (half-life
          above ~3.5 bytes), collapsing the effective memory of all scales to ~1 byte, and the
          clamp leaves a zero-gradient region.
    """

    def __init__(
        self,
        d_model: int,
        n_scales: int = 3,
        max_kernel_len: Optional[int] = None,
        conv_mode: str = "auto",
        use_short_conv: bool = True,
        short_conv_size: int = 4,
        gamma_mod: str = "relative",
        gamma_range: float = 4.0,
    ):
        super().__init__()
        if d_model % n_scales != 0:
            raise ValueError("d_model must be divisible by n_scales")
        if conv_mode not in {"auto", "conv1d", "fft", "scan"}:
            raise ValueError(
                f"Unsupported conv_mode={conv_mode!r}; expected auto, conv1d, fft, or scan."
            )
        if gamma_mod not in _GAMMA_MOD_MODES:
            raise ValueError(f"Unsupported gamma_mod={gamma_mod!r}; expected one of {_GAMMA_MOD_MODES}.")
        if not gamma_range > 1.0:
            raise ValueError(f"gamma_range must be > 1 (got {gamma_range!r}).")
        self.gamma_mod = gamma_mod
        self.gamma_range = float(gamma_range)
        self._log_range = math.log(self.gamma_range)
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
            # Slower scales -> smaller gamma (longer memory)
            g = torch.linspace(-4.0 - s * 0.8, 0.2 - s * 0.4, self.d_scale)
            o = torch.linspace(0.015 + s * 0.01, math.pi * (0.35 + 0.22 * s), self.d_scale)
            gamma_init.append(g)
            omega_init.append(o)
        self.raw_gamma = nn.Parameter(torch.cat(gamma_init))
        self.omega = nn.Parameter(torch.cat(omega_init))
        self.phase = nn.Parameter(torch.zeros(d_model))

        # Diagonal-biased cross-scale coupling preserves scale specialization at init
        self.cross_scale = nn.Parameter(
            torch.eye(n_scales) * 2.0 + 0.02 * torch.randn(n_scales, n_scales)
        )

    def _relative_factor(
        self, delta_gamma: torch.Tensor, p_over: Optional[torch.Tensor]
    ) -> torch.Tensor:
        """Multiplicative change of the static gamma in "relative" mode (shape-agnostic)."""
        factor = torch.exp(self._log_range * (delta_gamma / _DGAMMA_SCALE))
        if p_over is not None:
            factor = factor * (1.0 + p_over)
        return factor

    def _modulate_gamma(
        self,
        gamma_base: torch.Tensor,
        delta_gamma: torch.Tensor,
        p_over: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Apply the controller's damping modulation; inputs are already broadcast-compatible."""
        if self.gamma_mod == "relative":
            return gamma_base * self._relative_factor(delta_gamma, p_over)
        gamma = gamma_base + delta_gamma
        if p_over is not None:
            gamma = gamma + 0.5 * p_over
        return gamma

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

        dg = modulation["delta_gamma"].float()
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
            p_over = None
            if regime is not None:
                p_under = regime[..., 0].float().permute(0, 2, 1).unsqueeze(2)
                p_over = regime[..., 1].float().permute(0, 2, 1).unsqueeze(2)
                omega_4d = omega_4d * p_under
            gamma_4d = self._modulate_gamma(
                gamma_sd.view(1, self.n_scales, self.d_scale, 1), dg_4d, p_over
            )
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
            p_over = None
            if regime is not None:
                p_under = regime[..., 0].float().unsqueeze(-1)
                p_over = regime[..., 1].float().unsqueeze(-1)
                omega_3d = omega_3d * p_under
            gamma_3d = self._modulate_gamma(
                gamma_sd.view(1, self.n_scales, self.d_scale), dg.unsqueeze(-1), p_over
            )
            gamma = gamma_3d.reshape(B, self.d_model)
            omega = omega_3d.reshape(B, self.d_model)
            phase = phase_3d.reshape(B, self.d_model)
        else:
            # Broadcast (S, d_scale) with (S, 1) -> (D,)
            omega_2d = omega_sd + do.unsqueeze(-1)
            phase_2d = phase_sd + dp.float().unsqueeze(-1) if dp is not None else phase_sd
            p_over = None
            if regime is not None:
                p_under = regime[..., 0].float().unsqueeze(-1)
                p_over = regime[..., 1].float().unsqueeze(-1)
                omega_2d = omega_2d * p_under
            gamma_2d = self._modulate_gamma(gamma_sd, dg.unsqueeze(-1), p_over)
            gamma = gamma_2d.reshape(self.d_model)
            omega = omega_2d.reshape(self.d_model)
            phase = phase_2d.reshape(self.d_model)

        if self.gamma_mod == "additive":
            # Legacy floor. Relative mode needs none: gamma_static >= 1e-4 and the factor is
            # strictly positive, so gamma stays > 0 and its gradient never vanishes.
            gamma = gamma.clamp(min=1e-4)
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
                s0 = torch.complex(state[0], state[1]).unsqueeze(-1)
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
            s_r0, s_i0 = state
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
            s_r, s_i = state[0], state[1]
        if T == 0:
            return u, (s_r, s_i)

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

        gamma, omega, phase = self.get_physical_params(None)
        gamma_col = gamma.unsqueeze(1)
        omega_col = omega.unsqueeze(1)

        tau_rev = torch.arange(T - 1, -1, -1, device=x.device, dtype=torch.float32).unsqueeze(0)
        decay_rev = torch.exp(-gamma_col * tau_rev)
        u_f = u.float()
        s_r_u = (u_f * (decay_rev * torch.cos(omega_col * tau_rev)).unsqueeze(0)).sum(dim=-1)
        s_i_u = (u_f * (decay_rev * torch.sin(omega_col * tau_rev)).unsqueeze(0)).sum(dim=-1)

        if s_pair is None:
            return self._finalize_output(x, y_u.transpose(1, 2)), (s_r_u, s_i_u, next_conv)

        s_r0, s_i0 = s_pair
        tau_fwd = torch.arange(1, T + 1, device=x.device, dtype=torch.float32).unsqueeze(0)
        decay_fwd = torch.exp(-gamma_col * tau_fwd)
        a_fwd = (decay_fwd * torch.cos(omega_col * tau_fwd)).unsqueeze(0)
        b_fwd = (decay_fwd * torch.sin(omega_col * tau_fwd)).unsqueeze(0)

        s_r_init = a_fwd * s_r0.unsqueeze(-1) - b_fwd * s_i0.unsqueeze(-1)
        s_i_init = b_fwd * s_r0.unsqueeze(-1) + a_fwd * s_i0.unsqueeze(-1)

        c_r = torch.cos(phase).view(1, -1, 1)
        c_i = torch.sin(phase).view(1, -1, 1)
        y_init = (c_r * s_r_init - c_i * s_i_init).to(dtype=y_u.dtype)

        s_r_final = s_r_u + s_r_init[:, :, -1]
        s_i_final = s_i_u + s_i_init[:, :, -1]
        return (
            self._finalize_output(x, (y_u + y_init).transpose(1, 2)),
            (s_r_final, s_i_final, next_conv),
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

    def __init__(self, d_model: int, hidden_dim: int = 64, n_operators: int = 8):
        super().__init__()
        self.d_model = d_model
        self.n_operators = n_operators

        # Sparse correction coefficients over extended classical operator dictionary
        self.raw_coeffs = nn.Parameter(torch.zeros(n_operators))

        # Dedicated field network mapping (h, t) -> u_field
        self.field_net = nn.Sequential(
            nn.Linear(d_model + 1, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )

        # Neural residual network taking full (ctx, u, du/dt, d2u/dt2) -> (d_model + 3)
        self.neural_residual = nn.Sequential(
            nn.Linear(d_model + 3, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )

        self.state_proj = nn.Linear(d_model, 1)
        self.forcing_proj = nn.Linear(d_model, 1)
        self.field_feedback = nn.Linear(2, d_model)
        nn.init.normal_(self.field_feedback.weight, std=0.05)
        nn.init.zeros_(self.field_feedback.bias)

        # Reference physical parameters (coupled to mixer banks)
        self.raw_zeta = nn.Parameter(torch.tensor(-1.2))
        self.raw_omega0 = nn.Parameter(torch.tensor(0.5))

    def physical_params(self) -> Tuple[torch.Tensor, torch.Tensor]:
        zeta = F.softplus(self.raw_zeta) + 1e-4
        omega0 = F.softplus(self.raw_omega0) + 1e-4
        return zeta, omega0

    def coeffs(self) -> torch.Tensor:
        return 0.25 * torch.tanh(self.raw_coeffs)

    def compute_trajectory_state(
        self,
        h: torch.Tensor,
        dt: float,
        initial_u_state: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        u_state = torch.tanh(self.state_proj(h))  # (B, T, 1)
        B, T, _ = u_state.shape
        if T == 0:
            return u_state, torch.zeros_like(u_state)
        if initial_u_state is None:
            first_prev = torch.zeros(B, 1, 1, device=u_state.device, dtype=u_state.dtype)
        else:
            first_prev = initial_u_state.unsqueeze(1)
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
        u_t = torch.tanh(self.state_proj(h_t))  # (B, 1)
        if prev_u_state is None:
            prev_u_state = torch.zeros_like(u_t)
        v_t = (u_t - prev_u_state) / dt
        return u_t, v_t, u_t

    def couple_hidden(
        self,
        h: torch.Tensor,
        u_state: torch.Tensor,
        v_state: torch.Tensor,
        dt: float,
    ) -> torch.Tensor:
        features = torch.cat([u_state, v_state * dt], dim=-1)
        return h + self.field_feedback(features)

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
        ctx = h
        if not compute_residual:
            if t_coord is not None:
                u_field = self.field_net(torch.cat([ctx, t_coord], dim=-1))
            elif u_state is not None:
                u_field = u_state
            else:
                u_field = torch.tanh(self.state_proj(ctx))
            return u_field, None, None, None, None

        if t_coord is None:
            raise ValueError("t_coord must be provided when compute_residual=True")

        inp = torch.cat([ctx, t_coord], dim=-1)
        u_field = self.field_net(inp)  # (B, T, 1)

        grad_ones = torch.ones_like(u_field)
        du_dt = torch.autograd.grad(
            outputs=u_field,
            inputs=t_coord,
            grad_outputs=grad_ones,
            create_graph=True,
            retain_graph=True,
            allow_unused=True,
        )[0]
        if du_dt is None:
            du_dt = torch.zeros_like(u_field)

        d2u_dt2 = torch.autograd.grad(
            outputs=du_dt,
            inputs=t_coord,
            grad_outputs=grad_ones,
            create_graph=True,
            allow_unused=True,
        )[0]
        if d2u_dt2 is None:
            d2u_dt2 = torch.zeros_like(u_field)

        zeta, omega0 = self.physical_params()
        c = self.coeffs()
        forcing = external_forcing if external_forcing is not None else self.forcing_proj(ctx)

        # Damped-harmonic-oscillator core. In LM mode `forcing` is learned, so u=0 with
        # forcing=0 also satisfies it; collapse is prevented by aux_loss (u_field ~ u_state)
        # and the u_state variance floor, not by this term.
        core_residual = (
            d2u_dt2
            + 2.0 * zeta * omega0 * du_dt
            + (omega0 ** 2) * u_field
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

        # Bounded neural residual over full (ctx, u, du/dt, d2u/dt2)
        neural_in = torch.cat([ctx, u_field, du_dt, d2u_dt2], dim=-1)  # (B, T, D + 3)
        neural_res = torch.tanh(self.neural_residual(neural_in))
        residual = core_residual + discovered_terms + 0.15 * neural_res
        neural_reg = neural_res.pow(2).mean() * 0.05

        # Pure system-ID mode when external target is supplied
        if external_target is not None:
            fit_loss = F.mse_loss(u_field, external_target)
            sparsity = self.raw_coeffs.abs().mean() * 0.02
            zero = u_field.new_zeros(())
            return u_field, residual, fit_loss + sparsity + neural_reg, zero, zero

        # LM training mode: trajectory state, bidirectional/causal physics, thermo, quantum
        if u_state is None or v_state is None:
            u_state, v_state = self.compute_trajectory_state(ctx, dt=dt)

        aux_loss = F.mse_loss(u_field, u_state) * 0.3

        _, T, _ = ctx.shape
        if T >= 2:
            deriv_loss = F.mse_loss(
                du_dt[:, 1:, :] * dt,
                u_state[:, 1:, :] - u_state[:, :-1, :],
            )
            u_var = u_state.var(dim=1, unbiased=False)
            u_std = torch.sqrt(u_var + 1e-8)
            var_loss = F.relu(0.18 - u_std).pow(2).mean()
            aux_loss = aux_loss + 0.4 * deriv_loss + 0.4 * var_loss

        if T >= 3:
            if bidirectional:
                # Training-only centered 2nd-order finite differences (strictly isolated to aux_loss)
                v_traj = (u_state[:, 2:, :] - u_state[:, :-2, :]) / (2.0 * dt)
                a_traj = (
                    u_state[:, 2:, :] - 2.0 * u_state[:, 1:-1, :] + u_state[:, :-2, :]
                ) / (dt ** 2)
                u_traj = u_state[:, 1:-1, :]
                f_traj = forcing[:, 1:-1, :]
            else:
                v_traj = v_state[:, 2:, :]
                a_traj = (
                    u_state[:, 2:, :] - 2.0 * u_state[:, 1:-1, :] + u_state[:, :-2, :]
                ) / (dt ** 2)
                u_traj = u_state[:, 2:, :]
                f_traj = forcing[:, 2:, :]

            seq_residual = (
                a_traj
                + 2.0 * zeta * omega0 * v_traj
                + (omega0 ** 2) * u_traj
                - f_traj
            )
            seq_pde_loss = (seq_residual * (dt ** 2)).pow(2).mean()
            aux_loss = aux_loss + 0.4 * seq_pde_loss

        sparsity = self.raw_coeffs.abs().mean() * coeff_sparsity
        aux_loss = aux_loss + sparsity + neural_reg

        # Dimensionless step velocity v_step = v_state * dt for consistent thermo & quantum units
        v_step = v_state * dt
        energy = u_state.pow(2) + v_step.pow(2)
        if T >= 2:
            delta_e = energy[:, 1:, :] - energy[:, :-1, :]
            thermo_loss = F.relu(delta_e).mean() + 0.1 * energy.mean()
        else:
            thermo_loss = energy.mean() * 0.1

        # Quantum-inspired phase-space norm & angular-momentum smoothness regularizers
        norm = torch.sqrt(u_state.pow(2) + v_step.pow(2) + 1e-8)
        quantum_loss = (norm - 1.0).pow(2).mean() * 0.12
        if T >= 2:
            cross = (
                u_state[:, 1:, :] * v_step[:, :-1, :]
                - u_state[:, :-1, :] * v_step[:, 1:, :]
            )
            quantum_loss = quantum_loss + cross.pow(2).mean() * 0.08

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
        gamma_mod: str = "relative",
        gamma_range: float = 4.0,
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.mixer = HierarchicalCausalResonantMixer(
            d_model=d_model,
            n_scales=n_scales,
            max_kernel_len=max_kernel_len,
            conv_mode=conv_mode,
            use_short_conv=use_short_conv,
            gamma_mod=gamma_mod,
            gamma_range=gamma_range,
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
            AdaptivePhysicsController(d_model, n_scales=n_scales) if use_adaptive else None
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
        gamma_mod: str = "relative",
        gamma_range: float = 4.0,
    ):
        super().__init__()
        self.vocab_size = 256
        self.dt = dt
        self.n_scales = n_scales
        self.gamma_mod = gamma_mod
        self.gamma_range = float(gamma_range)
        self.use_adaptive = use_adaptive
        self.use_short_conv = use_short_conv
        self.attn_every = attn_every
        self.attn_heads = attn_heads
        self.byte_embed = nn.Embedding(self.vocab_size, d_model)
        self.stem = CausalByteStem(d_model=d_model, kernel_size=4)
        self.embed_drop = nn.Dropout(dropout)

        blocks: List[nn.Module] = []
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
                blocks.append(
                    HierarchicalResonantBlock(
                        d_model=d_model,
                        n_scales=n_scales,
                        max_kernel_len=max_kernel_len,
                        conv_mode=conv_mode,
                        dropout=dropout,
                        use_adaptive=use_adaptive,
                        use_short_conv=use_short_conv,
                        gamma_mod=gamma_mod,
                        gamma_range=gamma_range,
                    )
                )
        self.blocks = nn.ModuleList(blocks)
        self.norm_out = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, self.vocab_size)
        self.dynamics = LearnedDynamicsHead(
            d_model=d_model, hidden_dim=pinn_hidden, n_operators=8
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
            d2 = (zeta_bank - zeta_head).pow(2) + (
                (omega0_bank - omega0_head) / (omega0_head.detach() + 1.0)
            ).pow(2)
            weights = F.softmax(-d2.detach() / 0.1, dim=-1)
            layer_losses.append((weights * d2).sum())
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
        h_coupled = self.dynamics.couple_hidden(h, u_state, v_state, dt=self.dt)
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
            "prev_u_state": torch.zeros(batch_size, 1, device=device, dtype=dtype),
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
        h_coupled = self.dynamics.couple_hidden(h, u_state, v_state, dt=self.dt)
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
        h_coupled = self.dynamics.couple_hidden(h_t, u_t, v_t, dt=self.dt)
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
    ) -> torch.Tensor:
        if repetition_penalty > 1.0 and recent_tokens is not None and recent_tokens.numel() > 0:
            unique_toks = torch.unique(recent_tokens)
            scores = logits[unique_toks]
            logits = logits.clone()
            logits[unique_toks] = torch.where(
                scores < 0, scores * repetition_penalty, scores / repetition_penalty
            )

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

    @torch.no_grad()
    def generate_bytes(
        self,
        prompt_bytes: bytes,
        max_new_bytes: int = 120,
        temperature: float = 0.8,
        top_k: int = 0,
        top_p: float = 0.92,
        repetition_penalty: float = 1.0,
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

        recent_buf = prompt_tensor[0, -64:]
        generated_tokens: List[torch.Tensor] = []
        for idx in range(max_new_bytes):
            tok = self._sample_next_token(
                next_logits,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
                recent_tokens=recent_buf,
            )
            generated_tokens.append(tok)
            if idx + 1 < max_new_bytes:
                if repetition_penalty > 1.0:
                    recent_buf = torch.cat([recent_buf, tok])[-64:]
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
        logits, *_ = model(x, t_coord=None, compute_residual=False)
        ce = F.cross_entropy(logits.reshape(-1, 256), y.reshape(-1))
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


def load_training_bytes(data_arg: str) -> Tuple[bytes, str]:
    if not data_arg:
        return DEFAULT_CORPUS.encode("utf-8"), "DEFAULT_CORPUS"
    if os.path.isfile(data_arg):
        with open(data_arg, "rb") as f:
            return f.read(), data_arg
    if data_arg == "data.txt":
        script_dir = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else ""
        script_data = os.path.join(script_dir, "data.txt") if script_dir else ""
        if script_data and os.path.isfile(script_data):
            with open(script_data, "rb") as f:
                return f.read(), script_data
        print("Notice: 'data.txt' not found; falling back to DEFAULT_CORPUS.")
        return DEFAULT_CORPUS.encode("utf-8"), "DEFAULT_CORPUS"
    raise FileNotFoundError(f"Training data file not found: {data_arg!r}")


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
    gamma_mod: str = "relative",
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
                d_model=d_model, n_scales=n_scales, conv_mode="conv1d", gamma_mod=gamma_mod
            ).to(device)
            m_fft = HierarchicalCausalResonantMixer(
                d_model=d_model, n_scales=n_scales, conv_mode="fft", gamma_mod=gamma_mod
            ).to(device)
            m_scan = HierarchicalCausalResonantMixer(
                d_model=d_model, n_scales=n_scales, conv_mode="scan", gamma_mod=gamma_mod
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
        f"PASS: {checked} conv/FFT/associative-scan checks on {device} [gamma_mod={gamma_mod}] | "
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
    gamma_mod: str = "relative",
) -> None:
    device = select_device(device_str)
    checked = 0
    max_diff_seen = 0.0
    for mode in ("auto", "scan"):
        for seed in seeds:
            torch.manual_seed(seed)
            model = RawResonantPINNLMv2(
                d_model=d_model, n_layers=n_layers, n_scales=n_scales, conv_mode=mode,
                gamma_mod=gamma_mod,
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
        f"PASS: {checked} causality checks on {device} [gamma_mod={gamma_mod}] | "
        f"max_prefix_diff={max_diff_seen:.2e}"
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
    gamma_mod: str = "relative",
) -> None:
    """
    Parallel forward == prefill + steps == pure steps == multi-chunk prefill with carried state,
    for both the content-adaptive (scan) and the static LTI (conv/FFT) mixer paths.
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
                gamma_mod=gamma_mod,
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
    print(
        f"PASS: {checked} recurrent, chunked-prefill & batch-independence checks "
        f"(adaptive on/off, T={seq_len}) on {device} [gamma_mod={gamma_mod}] | "
        f"max_abs_diff={max_diff:.2e}"
    )


@_strict_fp32
def test_adaptive_identity_init(
    d_model: int = 96,
    n_scales: int = 3,
    batch_size: int = 2,
    seq_len: int = 64,
    seeds: Tuple[int, ...] = (0, 42),
    device_str: str = "auto",
    gamma_atol: float = 5e-4,
    omega_atol: float = 2e-3,
    phase_atol: float = 1e-6,
    gamma_mod: str = "relative",
) -> None:
    """
    A freshly initialised AdaptivePhysicsController must leave the mixer's static physics
    (gamma, omega, phase) essentially unchanged, so the designed slow-scale spectrum is what
    training actually starts from (previously +0.5*p_over added ~0.25 to every gamma).
    In relative mode the gamma deviation is measured as a fraction of the static value.
    """
    device = select_device(device_str)
    worst_g = worst_w = worst_p = 0.0
    for seed in seeds:
        torch.manual_seed(seed)
        mixer = HierarchicalCausalResonantMixer(
            d_model=d_model, n_scales=n_scales, gamma_mod=gamma_mod
        ).to(device)
        ctrl = AdaptivePhysicsController(d_model, n_scales=n_scales).to(device)
        mixer.eval()
        ctrl.eval()
        x = torch.randn(batch_size, seq_len, d_model, device=device)
        with torch.no_grad():
            g_eff, w_eff, p_eff = mixer.get_physical_params(ctrl(x))  # (B, D, T)
            g_st, w_st, p_st = mixer.get_physical_params(None)        # (D,)
        if gamma_mod == "relative":
            dev_g = (g_eff / g_st.view(1, -1, 1) - 1.0).abs().max().item()
        else:
            dev_g = (g_eff - g_st.view(1, -1, 1)).abs().max().item()
        worst_g = max(worst_g, dev_g)
        worst_w = max(worst_w, (w_eff - w_st.view(1, -1, 1)).abs().max().item())
        worst_p = max(worst_p, (p_eff - p_st.view(1, -1, 1)).abs().max().item())
    assert worst_g < gamma_atol, f"controller shifts gamma at init: max |dgamma|={worst_g:.3e}"
    assert worst_w < omega_atol, f"controller shifts omega at init: max |domega|={worst_w:.3e}"
    assert worst_p < phase_atol, f"controller shifts phase at init: max |dphase|={worst_p:.3e}"
    print(
        f"PASS: adaptive controller is identity at init on {device} [gamma_mod={gamma_mod}] | "
        f"max|dgamma|{'/gamma' if gamma_mod == 'relative' else ''}={worst_g:.2e} "
        f"max|domega|={worst_w:.2e} max|dphase|={worst_p:.2e}"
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
def test_gamma_hierarchy(
    d_model: int = 96,
    n_scales: int = 3,
    batch_size: int = 2,
    seq_len: int = 96,
    gamma_range: float = 4.0,
    seeds: Tuple[int, ...] = (0, 42),
    device_str: str = "auto",
    eps: float = 1e-3,
) -> None:
    """
    Relative gamma modulation must keep the designed multi-timescale hierarchy whatever the
    controller outputs. Checked on a saturated (extreme) and an ordinary (random-init) controller:
      1) hard bounds     static/R <= gamma_eff <= 2R*static, and both ends are actually reached
      2) rank separation a channel whose static gamma is more than 2R^2 times smaller than
                         another's stays strictly slower at EVERY token
      3) no dead region  gamma_eff > 0 and every entry responds to its controller output (the
                         legacy additive clamp left entries with exactly zero gradient)
    """
    device = select_device(device_str)
    R = float(gamma_range)
    n_pairs = 0
    lo_seen, hi_seen = float("inf"), 0.0
    for seed in seeds:
        torch.manual_seed(seed)
        mixer = HierarchicalCausalResonantMixer(
            d_model=d_model, n_scales=n_scales, gamma_mod="relative", gamma_range=R
        ).to(device)
        mixer.eval()
        g_st, _, _ = mixer.get_physical_params(None)  # (D,)
        x = torch.randn(batch_size, seq_len, d_model, device=device) * 3.0

        # (1) + (2): controller pushed to the extremes (tanh and softmax saturated)
        ctrl = AdaptivePhysicsController(d_model, n_scales=n_scales).to(device)
        _stress_controllers(ctrl)
        with torch.no_grad():
            ctrl.net[-1].weight.mul_(25.0)
            ctrl.net[-1].bias.mul_(25.0)
        ctrl.eval()
        with torch.no_grad():
            g_eff, _, _ = mixer.get_physical_params(ctrl(x))  # (B, D, T)
        ratio = g_eff / g_st.view(1, -1, 1)
        lo, hi = ratio.min().item(), ratio.max().item()
        lo_seen, hi_seen = min(lo_seen, lo), max(hi_seen, hi)
        assert lo >= (1.0 / R) * (1.0 - 1e-5), f"gamma fell below static/R: ratio {lo:.4f}"
        assert hi <= 2.0 * R * (1.0 + 1e-5), f"gamma rose above 2R*static: ratio {hi:.4f}"

        g_max = g_eff.amax(dim=(0, 2))  # per-channel envelope over all tokens (D,)
        g_min = g_eff.amin(dim=(0, 2))
        separated = g_st.view(-1, 1) * (2.0 * R * R) < g_st.view(1, -1)  # [i, j]: i far slower than j
        n_pairs += int(separated.sum().item())
        violated = separated & (g_max.view(-1, 1) >= g_min.view(1, -1))
        assert not bool(violated.any()), (
            "hierarchy broken: a much slower channel became as fast as a much faster one"
        )

        # (3): ordinary controller; every gamma entry must respond to its controller output
        ctrl2 = AdaptivePhysicsController(d_model, n_scales=n_scales).to(device)
        _stress_controllers(ctrl2)
        ctrl2.eval()
        with torch.no_grad():
            mod = ctrl2(x)
            g0, _, _ = mixer.get_physical_params(mod)
            bumped = dict(mod)
            bumped["delta_gamma"] = mod["delta_gamma"] + eps
            g1, _, _ = mixer.get_physical_params(bumped)
        assert bool((g0 > 0).all()), "non-positive gamma"
        assert bool((g1 > g0).all()), (
            "some gamma entries do not respond to the controller (dead-gradient region)"
        )
    assert n_pairs > 0 and lo_seen <= 1.001 / R and hi_seen >= 1.999 * R, (
        f"test is vacuous: pairs={n_pairs}, ratio range reached [{lo_seen:.3f}, {hi_seen:.3f}]"
    )
    print(
        f"PASS: relative gamma keeps the hierarchy on {device} | bounds [static/{R:g}, "
        f"static*{2 * R:g}] reached ({lo_seen:.3f}..{hi_seen:.3f}) | {n_pairs} separated channel "
        f"pairs never cross | no dead-gradient entries"
    )


@_strict_fp32
def test_gamma_mod_wiring_and_compat(
    d_model: int = 96,
    n_layers: int = 4,
    n_scales: int = 3,
    seq_len: int = 96,
    batch_size: int = 2,
    device_str: str = "auto",
) -> None:
    """
    gamma_mod / gamma_range must reach every resonant mixer and change the output; checkpoints are
    interchangeable between modes at the tensor level; a config saved before gamma_mod existed
    must restore the legacy additive model exactly; invalid values are rejected.
    """
    device = select_device(device_str)

    def build(**kw: object) -> RawResonantPINNLMv2:
        torch.manual_seed(0)
        model = RawResonantPINNLMv2(
            d_model=d_model, n_layers=n_layers, n_scales=n_scales, attn_every=3, **kw
        ).to(device)
        _stress_controllers(model)
        return model.eval()

    def mixers(model: RawResonantPINNLMv2) -> List[HierarchicalCausalResonantMixer]:
        return [b.mixer for b in model.blocks if isinstance(b, HierarchicalResonantBlock)]

    rel = build(gamma_mod="relative", gamma_range=3.0)
    add = build(gamma_mod="additive")
    assert len(mixers(rel)) >= 2
    assert all(mx.gamma_mod == "relative" and mx.gamma_range == 3.0 for mx in mixers(rel)), (
        "gamma_mod / gamma_range not plumbed to every mixer"
    )
    assert all(mx.gamma_mod == "additive" for mx in mixers(add))
    assert set(rel.state_dict()) == set(add.state_dict()), "state_dict keys differ between modes"
    add.load_state_dict(rel.state_dict())  # same weights, different modulation law
    x = torch.randint(0, 256, (batch_size, seq_len), device=device)
    with torch.no_grad():
        l_rel, *_ = rel(x, t_coord=None, compute_residual=False)
        l_add, *_ = add(x, t_coord=None, compute_residual=False)
    effect = (l_rel - l_add).abs().max().item()
    assert effect > 1e-3, f"gamma_mod has no effect on the output ({effect:.2e}); not wired through"

    cfg_old = dict(d_model=d_model, n_layers=n_layers, n_scales=n_scales, attn_every=3)
    assert apply_legacy_config_defaults(cfg_old)["gamma_mod"] == "additive", (
        "a checkpoint config without gamma_mod must restore as the legacy additive model"
    )
    assert apply_legacy_config_defaults({**cfg_old, "gamma_mod": "relative"})["gamma_mod"] == "relative", (
        "an explicit gamma_mod in a checkpoint config must be respected"
    )
    legacy = RawResonantPINNLMv2(**apply_legacy_config_defaults(cfg_old)).to(device)
    assert all(mx.gamma_mod == "additive" for mx in mixers(legacy))
    assert all(mx.gamma_mod == "relative" for mx in mixers(RawResonantPINNLMv2(**cfg_old))), (
        "the default for a freshly constructed model must be relative"
    )
    legacy.load_state_dict(add.state_dict())
    legacy.eval()
    with torch.no_grad():
        l_leg, *_ = legacy(x, t_coord=None, compute_residual=False)
    assert torch.allclose(l_leg, l_add, rtol=0.0, atol=1e-6), (
        "a config without gamma_mod did not restore the legacy additive model"
    )

    for bad in (dict(gamma_mod="sideways"), dict(gamma_range=1.0), dict(gamma_range=0.5)):
        try:
            RawResonantPINNLMv2(d_model=d_model, n_layers=2, n_scales=n_scales, **bad)
        except ValueError:
            continue
        raise AssertionError(f"accepted invalid argument {bad}")
    print(
        f"PASS: gamma_mod wiring, tensor-level compatibility and legacy-config restore on {device} | "
        f"relative vs additive logits differ by {effect:.2e}"
    )


def _for_each_gamma_mode(test_fn, **kwargs: object) -> None:
    """Run a gamma_mod-aware test in every modulation mode (relative = new default, additive = legacy)."""
    for mode in _GAMMA_MOD_MODES:
        test_fn(gamma_mod=mode, **kwargs)


def run_all_self_tests(args: argparse.Namespace) -> None:
    print("=== Running Full Self-Test Suite (v2) ===")
    d96, s3, l2 = min(args.d_model, 96), min(args.n_scales, 3), min(args.layers, 2)
    _for_each_gamma_mode(test_conv_equivalence, d_model=d96, n_scales=s3, device_str=args.device)
    test_pinn_system_identification(device_str=args.device)
    _for_each_gamma_mode(
        test_causality, d_model=d96, n_layers=l2, n_scales=s3, device_str=args.device
    )
    _for_each_gamma_mode(
        test_recurrent_equivalence, d_model=d96, n_layers=l2, n_scales=s3, device_str=args.device
    )
    _for_each_gamma_mode(
        test_adaptive_identity_init, d_model=d96, n_scales=s3, device_str=args.device
    )
    test_gamma_hierarchy(d_model=d96, n_scales=s3, device_str=args.device)
    test_gamma_mod_wiring_and_compat(d_model=d96, n_scales=s3, device_str=args.device)
    test_kernel_len_consistency(d_model=d96, n_scales=s3, device_str=args.device)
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
    A checkpoint config written before a feature existed must reproduce the behaviour it was
    trained with, not the current default: attention layers did not exist, and gamma modulation
    was additive.
    """
    cfg = dict(cfg)
    cfg.setdefault("attn_every", 0)
    cfg.setdefault("gamma_mod", "additive")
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

    zeta, omega0 = [p.item() for p in model.dynamics.physical_params()]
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
    print(f"Architecture mix: {len(resonant_blocks)} resonant blocks + {n_attn} causal attention blocks")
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
                    p_under_layers.append(mod["regime"][0, :, :, 0])  # (T, S)
                    if block.mixer.gamma_mod == "relative":
                        # (T, S) multiplier applied to each channel's static gamma
                        dg_layers.append(
                            block.mixer._relative_factor(
                                mod["delta_gamma"][0], mod["regime"][0, :, :, 1]
                            )
                        )
                    else:
                        dg_layers.append(mod["delta_gamma"][0])       # (T, S)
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
        print(f"Effective decay used by the adaptive scan over {probe_label} (modulated gamma):")
        gamma_relative = resonant_blocks[0].mixer.gamma_mod == "relative"
        if gamma_relative:
            gr = resonant_blocks[0].mixer.gamma_range
            print(
                f"  (gamma_mod=relative: each channel's gamma is confined to "
                f"[static/{gr:g}, static*{2 * gr:g}])"
            )
        for s in range(model.n_scales):
            sl = slice(s * d_scale, (s + 1) * d_scale)
            g_eff_s = torch.cat([g[:, sl, :].reshape(-1) for g in eff_gamma_layers]).detach().cpu()
            hl_eff = math.log(2.0) / g_eff_s
            q10, q50, q90 = torch.quantile(
                hl_eff, torch.tensor([0.1, 0.5, 0.9], dtype=hl_eff.dtype)
            ).tolist()
            long_frac = (hl_eff > 16.0).float().mean().item()
            on_floor = (g_eff_s <= 1.0001e-4).float().mean().item()
            print(
                f"  Scale {s}: half-life p10/median/p90 = {q10:.1f}/{q50:.1f}/{q90:.1f} bytes | "
                f">16 bytes: {100.0 * long_frac:.1f}% | "
                f"on the 1e-4 gamma floor (zero gradient): {100.0 * on_floor:.1f}%"
            )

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
                if gamma_relative:
                    dg_str = ", ".join(f"{v:.2f}x" for v in dg)
                    dg_name = "gamma_x"
                else:
                    dg_str = ", ".join(f"{v:+.3f}" for v in dg)
                    dg_name = "delta_gamma"
                print(
                    f"  {label} (n={n_tok:3d}): p_under=[{pu_str}] | {dg_name}=[{dg_str}]"
                )


def train(args: argparse.Namespace) -> None:
    if args.test_pinn:
        test_pinn_system_identification(device_str=args.device)
        return
    if args.test_conv:
        _for_each_gamma_mode(
            test_conv_equivalence,
            d_model=args.d_model, n_scales=args.n_scales,
            device_str=args.device,
        )
        return
    if args.test_causality:
        _for_each_gamma_mode(
            test_causality,
            d_model=args.d_model, n_layers=args.layers, n_scales=args.n_scales,
            device_str=args.device,
        )
        return
    if args.test_recurrent:
        _for_each_gamma_mode(
            test_recurrent_equivalence,
            d_model=args.d_model, n_layers=args.layers, n_scales=args.n_scales,
            device_str=args.device,
        )
        return
    if args.test_init:
        _for_each_gamma_mode(
            test_adaptive_identity_init,
            d_model=args.d_model, n_scales=args.n_scales, device_str=args.device,
        )
        return
    if args.test_gamma:
        test_gamma_hierarchy(
            d_model=args.d_model, n_scales=args.n_scales, gamma_range=args.gamma_range,
            device_str=args.device,
        )
        test_gamma_mod_wiring_and_compat(
            d_model=args.d_model, n_scales=args.n_scales, device_str=args.device,
        )
        return
    if args.test_kernel_len:
        test_kernel_len_consistency(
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
            # Older checkpoints predate hybrid attention and relative gamma modulation
            cfg = apply_legacy_config_defaults(cfg)
            model = RawResonantPINNLMv2(**cfg).to(device)
        else:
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
                gamma_mod="additive",  # config-less checkpoints predate relative modulation
                gamma_range=args.gamma_range,
            ).to(device)
        model.load_state_dict(ckpt["model_state_dict"])
        print(
            f"Loaded checkpoint: {args.save_path} | step={ckpt.get('step', '?')} | "
            f"val_bpb={ckpt.get('val_bpb', float('nan')):.3f} | "
            f"adaptive={model.use_adaptive} | short_conv={model.use_short_conv}"
        )
        t_gen = time.perf_counter()
        sample = model.generate_bytes(
            prompt_bytes=decode_prompt_arg(args.prompt),
            max_new_bytes=args.gen_bytes,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            repetition_penalty=args.repetition_penalty,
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

    raw_bytes, data_source = load_training_bytes(args.data)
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
        gamma_mod=args.gamma_mod,
        gamma_range=args.gamma_range,
    ).to(device)

    param_groups, n_decay, n_no_decay = build_optimizer_param_groups(
        model, weight_decay=args.weight_decay
    )
    optimizer = torch.optim.AdamW(param_groups, lr=args.lr)
    warmup_steps = min(max(10, args.steps // 10), args.steps)

    print(
        f"Device: {device} | data: {data_source} ({train_data.device}) | scales: {args.n_scales} | "
        f"conv_mode: {args.conv_mode} | adaptive: {not args.no_adaptive} | "
        f"gamma_mod: {args.gamma_mod}" + (f" (x{args.gamma_range:g})" if args.gamma_mod == "relative" else "") + " | "
        f"short_conv: {not args.no_short_conv} | attn_every: {args.attn_every} (h={args.attn_heads}) | "
        f"dropout: {args.dropout} | seq_len: {args.seq_len} | batch: {args.batch_size} | "
        f"Corpus bytes: {tensor_data.numel()} "
        f"(train {train_data.numel()}, val {val_data.numel()}) | "
        f"Params: {n_decay + n_no_decay:,} (decay {n_decay:,}, no_decay {n_no_decay:,})"
    )
    model.train()
    best_val_bpb = float("inf")
    best_step = 0
    tokens_per_step = args.batch_size * args.seq_len
    t0 = time.time()

    use_physics_loss = (
        args.pinn_weight > 0.0
        or args.thermo_weight > 0.0
        or args.quantum_weight > 0.0
    )

    for step in range(1, args.steps + 1):
        lr_mult = get_lr_multiplier(step, args.steps, warmup_steps)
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
        logits, _, residual, aux_loss, thermo_loss, quantum_loss = model(
            x,
            t_coord=t_coord,
            compute_residual=use_physics_loss,
            bidirectional_physics=True,
            coeff_sparsity=args.coeff_sparsity,
        )

        ce_loss = F.cross_entropy(logits.reshape(-1, 256), y.reshape(-1))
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

        if step % args.log_every == 0 or step == 1:
            elapsed = time.time() - t0
            tok_s = (step * tokens_per_step) / max(1e-6, elapsed)
            eta_s = max(0.0, (args.steps - step) * (elapsed / step))
            val_bpb = estimate_val_bpc(
                model, val_data, args.batch_size, args.seq_len, device
            )
            best_mark = ""
            if val_bpb < best_val_bpb:
                best_val_bpb = val_bpb
                best_step = step
                best_mark = "*"
                if args.save_path:
                    torch.save(
                        {
                            "model_state_dict": model.state_dict(),
                            "step": step,
                            "val_bpb": val_bpb,
                            "config": {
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
                                "gamma_mod": args.gamma_mod,
                                "gamma_range": args.gamma_range,
                            },
                        },
                        args.save_path,
                    )
            zeta, omega0 = [p.item() for p in model.dynamics.physical_params()]
            coeffs = model.dynamics.coeffs().detach().cpu().numpy()
            cur_lr = optimizer.param_groups[0]["lr"]
            print(
                f"step {step:4d}/{args.steps} | lr {cur_lr:.2e} | loss {loss.item():.4f} | "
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
    parser.add_argument(
        "--gamma-mod", type=str, default="relative", choices=list(_GAMMA_MOD_MODES),
        help="How the controller modulates decay: 'relative' = bounded multiple of each channel's "
             "own static gamma (keeps the multi-timescale hierarchy); 'additive' = legacy absolute "
             "shift (collapses every scale to ~1-byte memory).",
    )
    parser.add_argument(
        "--gamma-range", type=float, default=4.0,
        help="relative mode: max factor by which the controller may speed up or slow down a "
             "channel's decay (before the overdamped-regime factor of up to 2x). Must be > 1.",
    )
    parser.add_argument("--no-short-conv", action="store_true", help="Disable per-block causal short conv1d.")
    parser.add_argument("--attn-every", type=int, default=3, help="Insert a causal RoPE attention block every N layers (0 = pure resonant).")
    parser.add_argument("--attn-heads", type=int, default=4, help="Number of heads in hybrid causal attention blocks.")
    parser.add_argument("--test-conv", action="store_true")
    parser.add_argument("--test-pinn", action="store_true")
    parser.add_argument("--test-causality", action="store_true")
    parser.add_argument("--test-recurrent", action="store_true")
    parser.add_argument("--test-init", action="store_true", help="Check the adaptive controller starts as an identity.")
    parser.add_argument("--test-gamma", action="store_true", help="Check relative gamma modulation preserves the timescale hierarchy, and gamma_mod wiring / legacy-checkpoint compatibility.")
    parser.add_argument("--test-kernel-len", action="store_true", help="Check max_kernel_len cannot desync forward() from prefill()/step().")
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
    parser.add_argument("--repetition-penalty", type=float, default=1.05, help="Penalty >= 1.0 over recent 64 bytes.")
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