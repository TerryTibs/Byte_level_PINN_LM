import argparse
import math
import os
import sys
import time
from typing import Dict, List, Optional, Tuple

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
) * 32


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
        combined = torch.cat([state, x_bd_t], dim=-1)  # (B, D, K - 1 + T)
        next_state = combined[:, :, -(self.kernel_size - 1) :].contiguous()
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
        next_state = window[:, :, 1:].contiguous()  # (B, D, K - 1)
        weight = self.conv.weight.squeeze(1).unsqueeze(0)  # (1, D, K)
        conv_out = (window * weight).sum(dim=-1)  # (B, D)
        if self.conv.bias is not None:
            conv_out = conv_out + self.conv.bias.unsqueeze(0)
        return x_t + self.proj(F.gelu(conv_out)), next_state


class CausalResonantMixer(nn.Module):
    """
    Parallel and recurrent causal damped-oscillator bank over sequence positions.
    Implements the exact infinite impulse response:
        h[tau] = exp(-gamma * tau) * cos(omega * tau + phase) = Re(exp(i*phase) * z^tau)
    where z = exp(-gamma + i*omega), via:
      - Parallel causal conv1d or alias-free FFT for sequence training/prefill,
      - Exact 2-state real IIR/state-space recurrence (s_r, s_i) for O(1)-per-step generation
        without truncation:
            s_r[t] = a * s_r[t-1] - b * s_i[t-1] + u[t]
            s_i[t] = b * s_r[t-1] + a * s_i[t-1]
            y[t]   = cos(phase) * s_r[t] - sin(phase) * s_i[t]
    """

    def __init__(
        self,
        d_model: int,
        max_kernel_len: Optional[int] = None,
        conv_mode: str = "auto",
    ):
        super().__init__()
        if conv_mode not in {"auto", "conv1d", "fft", "scan"}:
            raise ValueError(
                f"Unsupported conv_mode={conv_mode!r}; expected auto, conv1d, fft, or scan."
            )
        self.d_model = d_model
        self.max_kernel_len = (
            max_kernel_len if (max_kernel_len is not None and max_kernel_len > 0) else None
        )
        self.conv_mode = conv_mode

        self.in_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

        # Positive damping rate gamma > 0 ensures |z| < 1 (strict IIR stability)
        # Span multi-scale memory horizons from long-range (~55-token tau) to local (~1.25-token tau)
        self.raw_gamma = nn.Parameter(torch.linspace(-4.0, 0.2, d_model))
        # Angular frequency per step in radians
        self.omega = nn.Parameter(torch.linspace(0.02, math.pi, d_model))
        self.phase = nn.Parameter(torch.zeros(d_model))

    def get_physical_params(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        gamma = F.softplus(self.raw_gamma.float()) + 1e-4
        omega = self.omega.float()
        phase = self.phase.float()
        return gamma, omega, phase

    def _transition_coeffs(
        self,
    ) -> Tuple[
        torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor
    ]:
        gamma, omega, phase = self.get_physical_params()
        decay = torch.exp(-gamma)
        a = decay * torch.cos(omega)
        b = decay * torch.sin(omega)
        c_r = torch.cos(phase)
        c_i = torch.sin(phase)
        return a, b, c_r, c_i, gamma, omega

    def init_state(
        self, batch_size: int, device: torch.device
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # Keep recurrent IIR state in float32 to prevent accumulation drift over long sequences
        s_r = torch.zeros(batch_size, self.d_model, device=device, dtype=torch.float32)
        s_i = torch.zeros(batch_size, self.d_model, device=device, dtype=torch.float32)
        return s_r, s_i

    def build_impulse_response(
        self, length: int, device: torch.device, dtype: torch.dtype
    ) -> torch.Tensor:
        # h[tau] for lag tau = 0, 1, ..., length - 1; shape: (D, length)
        tau = torch.arange(length, device=device, dtype=torch.float32).unsqueeze(0)
        gamma, omega, phase = self.get_physical_params()
        h = torch.exp(-gamma.unsqueeze(1) * tau) * torch.cos(
            omega.unsqueeze(1) * tau + phase.unsqueeze(1)
        )
        return h.to(dtype=dtype)

    def build_causal_kernel(
        self, length: int, device: torch.device, dtype: torch.dtype
    ) -> torch.Tensor:
        # Flip along lag axis so index 0 is lag (length - 1) and index (length - 1) is lag 0
        h = self.build_impulse_response(length, device, dtype)
        return torch.flip(h, dims=[1]).unsqueeze(1)  # (D, 1, length)

    def _kernel_len(self, seq_len: int) -> int:
        if self.max_kernel_len is None:
            return seq_len
        return min(seq_len, self.max_kernel_len)

    def _resolve_mode(self, seq_len: int, k_len: int) -> str:
        if self.conv_mode != "auto":
            return self.conv_mode
        return "fft" if (k_len >= 256 and seq_len >= 256) else "conv1d"

    def _conv1d_causal(self, u: torch.Tensor, k_len: int) -> torch.Tensor:
        # u: (B, D, T)
        kernel = self.build_causal_kernel(k_len, u.device, u.dtype)
        u_padded = F.pad(u, (k_len - 1, 0))
        return F.conv1d(u_padded, kernel, groups=self.d_model)

    def _fft_causal(self, u: torch.Tensor, k_len: int) -> torch.Tensor:
        # u: (B, D, T), h: (D, k_len) for lag tau = 0 .. k_len - 1
        # Linear convolution (u * h)[t] = sum_{tau=0}^{k_len-1} h[tau] * u[t - tau]
        # has length T + k_len - 1, so n_fft >= T + k_len - 1 avoids circular wrap-around.
        _, _, T = u.shape
        n_fft = _next_pow2(T + k_len - 1)
        h = self.build_impulse_response(k_len, u.device, torch.float32)  # (D, k_len)

        u_freq = torch.fft.rfft(u.float(), n=n_fft, dim=-1)
        h_freq = torch.fft.rfft(h, n=n_fft, dim=-1).unsqueeze(0)  # (1, D, freq)
        y = torch.fft.irfft(u_freq * h_freq, n=n_fft, dim=-1)[..., :T]
        return y.to(dtype=u.dtype)

    def _scan_causal(
        self,
        u: torch.Tensor,
        state: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        # u: (B, D, T)
        B, _, T = u.shape
        if state is None:
            s_r, s_i = self.init_state(B, u.device)
        else:
            s_r, s_i = state
        if T == 0:
            return u, (s_r, s_i)

        a, b, c_r, c_i, _, _ = self._transition_coeffs()
        a = a.unsqueeze(0)
        b = b.unsqueeze(0)
        c_r = c_r.unsqueeze(0)
        c_i = c_i.unsqueeze(0)

        u_f = u.float()
        ys = []
        for t in range(T):
            s_r_next = a * s_r - b * s_i + u_f[:, :, t]
            s_i_next = b * s_r + a * s_i
            s_r, s_i = s_r_next, s_i_next
            ys.append(c_r * s_r - c_i * s_i)
        y = torch.stack(ys, dim=-1).to(dtype=u.dtype)
        return y, (s_r, s_i)

    def step(
        self,
        x_t: torch.Tensor,
        state: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        # x_t: (B, D) -> exact O(1) IIR state update and output without truncation
        B, _ = x_t.shape
        if state is None:
            s_r_prev, s_i_prev = self.init_state(B, x_t.device)
        else:
            s_r_prev, s_i_prev = state

        u_t = self.in_proj(x_t).float()  # (B, D)
        a, b, c_r, c_i, _, _ = self._transition_coeffs()
        a = a.unsqueeze(0)
        b = b.unsqueeze(0)
        c_r = c_r.unsqueeze(0)
        c_i = c_i.unsqueeze(0)

        s_r = a * s_r_prev - b * s_i_prev + u_t
        s_i = b * s_r_prev + a * s_i_prev
        y_t = c_r * s_r - c_i * s_i
        out_t = self.out_proj(y_t.to(dtype=x_t.dtype))
        return out_t, (s_r, s_i)

    def forward_with_state(
        self,
        x: torch.Tensor,
        state: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        # x: (B, T, D) -> exact untruncated IIR parallel prefill returning final state (s_r, s_i)
        B, T, _ = x.shape
        if T == 0:
            out_state = self.init_state(B, x.device) if state is None else state
            return x, out_state

        u = self.in_proj(x).transpose(1, 2)  # (B, D, T)
        mode = self._resolve_mode(T, T)
        if mode == "scan":
            y, next_state = self._scan_causal(u, state=state)
            return self.out_proj(y.transpose(1, 2)), next_state

        if mode == "fft":
            y_u = self._fft_causal(u, T)
        else:
            y_u = self._conv1d_causal(u, T)

        gamma, omega, phase = self.get_physical_params()
        gamma_col = gamma.unsqueeze(1)  # (D, 1)
        omega_col = omega.unsqueeze(1)  # (D, 1)

        # Zero-initial-state final complex state s_{T-1}^{(u)} = sum_{tau=0}^{T-1} z^tau * u_{T-1-tau}
        tau_rev = torch.arange(T - 1, -1, -1, device=x.device, dtype=torch.float32).unsqueeze(0)
        decay_rev = torch.exp(-gamma_col * tau_rev)
        u_f = u.float()
        s_r_u = (u_f * (decay_rev * torch.cos(omega_col * tau_rev)).unsqueeze(0)).sum(dim=-1)
        s_i_u = (u_f * (decay_rev * torch.sin(omega_col * tau_rev)).unsqueeze(0)).sum(dim=-1)

        if state is None:
            return self.out_proj(y_u.transpose(1, 2)), (s_r_u, s_i_u)

        s_r0, s_i0 = state
        # Initial-state propagation z^{t+1} * s_{-1} for t = 0 .. T - 1
        tau_fwd = torch.arange(1, T + 1, device=x.device, dtype=torch.float32).unsqueeze(0)
        decay_fwd = torch.exp(-gamma_col * tau_fwd)
        a_fwd = (decay_fwd * torch.cos(omega_col * tau_fwd)).unsqueeze(0)  # (1, D, T)
        b_fwd = (decay_fwd * torch.sin(omega_col * tau_fwd)).unsqueeze(0)  # (1, D, T)

        s_r_init = a_fwd * s_r0.unsqueeze(-1) - b_fwd * s_i0.unsqueeze(-1)
        s_i_init = b_fwd * s_r0.unsqueeze(-1) + a_fwd * s_i0.unsqueeze(-1)

        c_r = torch.cos(phase).view(1, -1, 1)
        c_i = torch.sin(phase).view(1, -1, 1)
        y_init = (c_r * s_r_init - c_i * s_i_init).to(dtype=y_u.dtype)

        y_total = y_u + y_init
        s_r_final = s_r_u + s_r_init[:, :, -1]
        s_i_final = s_i_u + s_i_init[:, :, -1]
        return self.out_proj(y_total.transpose(1, 2)), (s_r_final, s_i_final)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, D)
        _, T, _ = x.shape
        if T == 0:
            return x
        k_len = self._kernel_len(T)
        u = self.in_proj(x).transpose(1, 2)  # (B, D, T)

        mode = self._resolve_mode(T, k_len)
        if mode == "scan":
            y, _ = self._scan_causal(u, state=None)
        elif mode == "fft":
            y = self._fft_causal(u, k_len)
        else:
            y = self._conv1d_causal(u, k_len)
        return self.out_proj(y.transpose(1, 2))


class PINNFieldHead(nn.Module):
    """
    Coupled physics-informed oscillator head enforcing driven damped harmonic oscillator
    dynamics across both continuous-coordinate autograd derivatives and the LM's causal
    hidden-state trajectory:
        d^2u/dt^2 + 2*zeta*omega_0 * du/dt + omega_0^2 * u - forcing = 0
    A shift-invariant trajectory field (u_state, v_state) extracted from h couples back
    into the LM hidden representation before lm_head, while physics gradients flow directly
    through h into the resonant backbone.
    """

    def __init__(self, d_model: int, hidden_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model + 1, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )
        self.forcing_proj = nn.Linear(d_model, 1)
        self.state_proj = nn.Linear(d_model, 1)
        self.field_feedback = nn.Linear(2, d_model)
        nn.init.normal_(self.field_feedback.weight, std=0.05)
        nn.init.zeros_(self.field_feedback.bias)

        # Learnable physical parameters (kept strictly positive via softplus)
        self.raw_zeta = nn.Parameter(torch.tensor(-1.2))
        self.raw_omega0 = nn.Parameter(torch.tensor(0.5))

    def physical_params(self) -> Tuple[torch.Tensor, torch.Tensor]:
        zeta = F.softplus(self.raw_zeta) + 1e-4
        omega0 = F.softplus(self.raw_omega0) + 1e-4
        return zeta, omega0

    def compute_trajectory_state(
        self,
        h: torch.Tensor,
        dt: float,
        initial_u_state: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # Shift-invariant observable from hidden states (independent of raw t_coord)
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
        v_t = (u_t - prev_u_state) / dt  # (B, 1)
        return u_t, v_t, u_t

    def couple_hidden(
        self,
        h: torch.Tensor,
        u_state: torch.Tensor,
        v_state: torch.Tensor,
        dt: float,
    ) -> torch.Tensor:
        # Dimensionless step velocity (v_state * dt) keeps feedback well-scaled across dt
        features = torch.cat([u_state, v_state * dt], dim=-1)
        return h + self.field_feedback(features)

    def forward_with_residual(
        self,
        h: torch.Tensor,
        t_coord: Optional[torch.Tensor],
        dt: float = 0.05,
        compute_residual: bool = True,
        u_state: Optional[torch.Tensor] = None,
        v_state: Optional[torch.Tensor] = None,
        external_forcing: Optional[torch.Tensor] = None,
        external_target: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        """
        h: (B, T, D) hidden representation (not detached; couples physics directly to LM)
        t_coord: (B, T, 1) continuous coordinate tensor
        compute_residual: set False during eval/generation to skip 2nd-order graph construction
        """
        ctx = h
        if not compute_residual:
            if t_coord is not None:
                u_field = self.net(torch.cat([ctx, t_coord], dim=-1))
            elif u_state is not None:
                u_field = u_state
            else:
                u_field = torch.tanh(self.state_proj(ctx))
            return u_field, None, None

        if t_coord is None:
            raise ValueError("t_coord must be provided when compute_residual=True.")

        inp = torch.cat([ctx, t_coord], dim=-1)  # (B, T, D + 1)
        u_field = self.net(inp)  # (B, T, 1)

        grad_ones = torch.ones_like(u_field)
        du_dt = torch.autograd.grad(
            outputs=u_field,
            inputs=t_coord,
            grad_outputs=grad_ones,
            create_graph=True,
            retain_graph=True,
        )[0]

        d2u_dt2 = torch.autograd.grad(
            outputs=du_dt,
            inputs=t_coord,
            grad_outputs=grad_ones,
            create_graph=True,
        )[0]

        zeta, omega0 = self.physical_params()
        forcing = external_forcing if external_forcing is not None else self.forcing_proj(ctx)

        residual = (
            d2u_dt2
            + 2.0 * zeta * omega0 * du_dt
            + (omega0 ** 2) * u_field
            - forcing
        )

        if external_target is not None:
            aux_loss = F.mse_loss(u_field, external_target)
            return u_field, residual, aux_loss

        if u_state is None or v_state is None:
            u_state, v_state = self.compute_trajectory_state(ctx, dt=dt)

        anchor_loss = F.mse_loss(u_field, u_state)
        aux_loss = 0.25 * anchor_loss

        _, T, _ = ctx.shape
        if T >= 2:
            # Match continuous autograd slope to causal hidden-state step velocity
            deriv_loss = F.mse_loss(
                du_dt[:, 1:, :] * dt,
                u_state[:, 1:, :] - u_state[:, :-1, :],
            )
            # Epsilon-stabilized temporal variance floor prevents zero/constant collapse
            u_var = u_state.var(dim=1, unbiased=False)
            u_std = torch.sqrt(u_var + 1e-8)
            var_loss = F.relu(0.20 - u_std).pow(2).mean()
            aux_loss = aux_loss + 0.5 * deriv_loss + 0.5 * var_loss

        if T >= 3:
            # Causal 2nd-order backward-difference ODE residual directly on LM state trajectory
            a_seq = (
                u_state[:, 2:, :] - 2.0 * u_state[:, 1:-1, :] + u_state[:, :-2, :]
            ) / (dt ** 2)
            seq_residual = (
                a_seq
                + 2.0 * zeta * omega0 * v_state[:, 2:, :]
                + (omega0 ** 2) * u_state[:, 2:, :]
                - forcing[:, 2:, :]
            )
            seq_pde_loss = (seq_residual * (dt ** 2)).pow(2).mean()
            aux_loss = aux_loss + 0.5 * seq_pde_loss

        return u_field, residual, aux_loss


class ResonantBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        max_kernel_len: Optional[int] = None,
        mlp_mult: int = 4,
        conv_mode: str = "auto",
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.mixer = CausalResonantMixer(
            d_model=d_model, max_kernel_len=max_kernel_len, conv_mode=conv_mode
        )
        self.norm2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model * mlp_mult),
            nn.GELU(),
            nn.Linear(d_model * mlp_mult, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.mixer(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x

    def forward_with_state(
        self,
        x: torch.Tensor,
        state: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        m_out, next_state = self.mixer.forward_with_state(self.norm1(x), state=state)
        x = x + m_out
        x = x + self.mlp(self.norm2(x))
        return x, next_state

    def step(
        self,
        x_t: torch.Tensor,
        state: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        m_out, next_state = self.mixer.step(self.norm1(x_t), state=state)
        x_t = x_t + m_out
        x_t = x_t + self.mlp(self.norm2(x_t))
        return x_t, next_state


class RawResonantPINNLM(nn.Module):
    """
    Byte-level language model (vocabulary = 256 raw UTF-8 bytes) combining:
    1. CausalByteStem over raw byte embeddings (with stateful O(1) step)
    2. Stacked CausalResonantMixer + MLP blocks (exact IIR state-space recurrence)
    3. Closed-loop PINNFieldHead (continuous ODE residual + trajectory feedback + oscillator coupling)
    4. Byte logits head (next-byte cross-entropy)
    """

    def __init__(
        self,
        d_model: int = 128,
        n_layers: int = 3,
        max_kernel_len: Optional[int] = None,
        pinn_hidden: int = 64,
        dt: float = 0.05,
        conv_mode: str = "auto",
    ):
        super().__init__()
        self.vocab_size = 256
        self.dt = dt
        self.byte_embed = nn.Embedding(self.vocab_size, d_model)
        self.stem = CausalByteStem(d_model=d_model, kernel_size=4)
        self.blocks = nn.ModuleList(
            [
                ResonantBlock(
                    d_model=d_model, max_kernel_len=max_kernel_len, conv_mode=conv_mode
                )
                for _ in range(n_layers)
            ]
        )
        self.norm_out = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, self.vocab_size)
        self.pinn_head = PINNFieldHead(d_model=d_model, hidden_dim=pinn_hidden)

    def make_t_coord(
        self, batch_size: int, seq_len: int, device: torch.device, requires_grad: bool = True
    ) -> torch.Tensor:
        # Step-consistent coordinate t = k * dt so coordinates do not rescale with window length
        t_1d = torch.arange(seq_len, device=device, dtype=torch.float32) * self.dt
        coord = t_1d.view(1, seq_len, 1).expand(batch_size, seq_len, 1).clone()
        return coord.requires_grad_(requires_grad)

    def compute_oscillator_coupling_loss(self) -> torch.Tensor:
        """
        Smoothly binds PINNFieldHead physical parameters (zeta, omega0) with the closest
        resonant oscillator channel in each CausalResonantMixer layer via exact continuous-to-
        discrete damped-oscillator pole mapping:
            omega_0 = sqrt(gamma^2 + omega^2) / dt,   zeta = gamma / sqrt(gamma^2 + omega^2).
        """
        zeta_head, omega0_head = self.pinn_head.physical_params()
        layer_losses: List[torch.Tensor] = []
        for block in self.blocks:
            gamma, omega, _ = block.mixer.get_physical_params()
            mag = torch.sqrt(gamma.pow(2) + omega.pow(2) + 1e-8)
            omega0_bank = mag / self.dt
            zeta_bank = gamma / mag
            d2 = (zeta_bank - zeta_head).pow(2) + (
                (omega0_bank - omega0_head) / (omega0_head.detach() + 1.0)
            ).pow(2)
            weights = F.softmax(-d2.detach() / 0.1, dim=-1)
            layer_losses.append((weights * d2).sum())
        return torch.stack(layer_losses).mean()

    def forward(
        self,
        raw_bytes: torch.Tensor,
        t_coord: Optional[torch.Tensor] = None,
        compute_residual: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        # raw_bytes: (B, T) integer tensor with values in 0..255
        B, T = raw_bytes.shape
        if t_coord is None and compute_residual:
            t_coord = self.make_t_coord(B, T, raw_bytes.device, requires_grad=True)

        h = self.stem(self.byte_embed(raw_bytes))
        for block in self.blocks:
            h = block(h)
        h = self.norm_out(h)

        u_state, v_state = self.pinn_head.compute_trajectory_state(h, dt=self.dt)
        h_coupled = self.pinn_head.couple_hidden(h, u_state, v_state, dt=self.dt)
        logits = self.lm_head(h_coupled)

        u_field, residual, aux_loss = self.pinn_head.forward_with_residual(
            h,
            t_coord,
            dt=self.dt,
            compute_residual=compute_residual,
            u_state=u_state,
            v_state=v_state,
        )
        return logits, u_field, residual, aux_loss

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
            "blocks": [block.mixer.init_state(batch_size, device) for block in self.blocks],
            "prev_u_state": torch.zeros(batch_size, 1, device=device, dtype=dtype),
        }

    def prefill(
        self,
        raw_bytes: torch.Tensor,
        state: Optional[Dict[str, object]] = None,
    ) -> Tuple[torch.Tensor, Dict[str, object]]:
        # Parallel prefill across entire prompt without truncation, returning exact recurrent state
        B, T = raw_bytes.shape
        if state is None:
            state = self.init_state(B, raw_bytes.device)
        if T == 0:
            empty_logits = torch.empty(
                B, 0, self.vocab_size, device=raw_bytes.device, dtype=self.lm_head.weight.dtype
            )
            return empty_logits, state

        x = self.byte_embed(raw_bytes)
        h, next_stem = self.stem.forward_with_state(x, state=state["stem"])
        next_blocks: List[Tuple[torch.Tensor, torch.Tensor]] = []
        for block, b_state in zip(self.blocks, state["blocks"]):
            h, next_b = block.forward_with_state(h, state=b_state)
            next_blocks.append(next_b)
        h = self.norm_out(h)

        u_state, v_state = self.pinn_head.compute_trajectory_state(
            h, dt=self.dt, initial_u_state=state["prev_u_state"]
        )
        h_coupled = self.pinn_head.couple_hidden(h, u_state, v_state, dt=self.dt)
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
        # byte_token: (B,) or (B, 1) -> exact O(1) autoregressive step without context truncation
        if byte_token.dim() == 2 and byte_token.shape[1] == 1:
            byte_token = byte_token.squeeze(1)
        B = byte_token.shape[0]
        if state is None:
            state = self.init_state(B, byte_token.device)

        x_t = self.byte_embed(byte_token)  # (B, D)
        h_t, next_stem = self.stem.step(x_t, state=state["stem"])
        next_blocks: List[Tuple[torch.Tensor, torch.Tensor]] = []
        for block, b_state in zip(self.blocks, state["blocks"]):
            h_t, next_b = block.step(h_t, state=b_state)
            next_blocks.append(next_b)
        h_t = self.norm_out(h_t)

        u_t, v_t, next_prev_u = self.pinn_head.step_trajectory_state(
            h_t, state["prev_u_state"], dt=self.dt
        )
        h_coupled = self.pinn_head.couple_hidden(h_t, u_t, v_t, dt=self.dt)
        logits_t = self.lm_head(h_coupled)

        next_state: Dict[str, object] = {
            "stem": next_stem,
            "blocks": next_blocks,
            "prev_u_state": next_prev_u,
        }
        return logits_t, next_state

    @torch.no_grad()
    def generate_bytes(
        self,
        prompt_bytes: bytes,
        max_new_bytes: int = 120,
        temperature: float = 0.8,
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

        for idx in range(max_new_bytes):
            if temperature <= 1e-6:
                next_byte = int(torch.argmax(next_logits).item())
            else:
                probs = F.softmax(next_logits / temperature, dim=-1)
                next_byte = int(torch.multinomial(probs, num_samples=1).item())
            seq.append(next_byte)

            if idx + 1 < max_new_bytes:
                tok = torch.tensor([next_byte], dtype=torch.long, device=device)
                step_logits, state = self.step(tok, state=state)
                next_logits = step_logits[0]

        return bytes(seq)


def split_corpus_blocks(
    tensor_data: torch.Tensor, seq_len: int, val_fraction: float = 0.1, seed: int = 42
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Split corpus into contiguous 2D blocks of length >= seq_len + 1 so train and
    validation stay separate without introducing artificial mid-stream splices.
    """
    total = tensor_data.numel()
    min_block = seq_len + 1
    if total < min_block:
        raise ValueError(
            f"Corpus too short ({total} bytes) for seq_len={seq_len}; need at least {min_block} bytes."
        )
    if total < 2 * min_block:
        single = tensor_data.unsqueeze(0).contiguous()
        return single, single

    # Prefer macro-blocks (~5% of corpus each) while keeping at least 2 blocks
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
    # Supports both 1D (L,) and 2D (n_blocks, block_len) byte tensors without crossing boundaries
    data_2d = data.unsqueeze(0) if data.dim() == 1 else data
    n_blocks, block_len = data_2d.shape
    n_starts = block_len - seq_len
    if n_starts <= 0:
        raise ValueError(
            f"Block length too short ({block_len} bytes) for seq_len={seq_len}; "
            f"need at least {seq_len + 1} bytes."
        )
    block_ids = torch.randint(0, n_blocks, (batch_size,))
    starts = torch.randint(0, n_starts, (batch_size,))
    x = torch.stack(
        [data_2d[b, s : s + seq_len] for b, s in zip(block_ids.tolist(), starts.tolist())]
    ).to(device=device, dtype=torch.long)
    y = torch.stack(
        [
            data_2d[b, s + 1 : s + seq_len + 1]
            for b, s in zip(block_ids.tolist(), starts.tolist())
        ]
    ).to(device=device, dtype=torch.long)
    return x, y


@torch.no_grad()
def estimate_val_bpc(
    model: RawResonantPINNLM,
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
        raise ValueError(
            f"Validation block length too short ({block_len} bytes) for seq_len={seq_len}."
        )

    total_windows = n_blocks * n_starts
    target_windows = min(total_windows, batch_size * eval_batches)
    if target_windows == total_windows:
        indices = list(range(total_windows))
    else:
        stride = total_windows / float(target_windows)
        indices = [min(total_windows - 1, int(i * stride)) for i in range(target_windows)]

    total_nats = 0.0
    total_samples = 0
    for offset in range(0, len(indices), batch_size):
        chunk = indices[offset : offset + batch_size]
        xs = []
        ys = []
        for flat_idx in chunk:
            b = flat_idx // n_starts
            s = flat_idx % n_starts
            xs.append(val_2d[b, s : s + seq_len])
            ys.append(val_2d[b, s + 1 : s + seq_len + 1])
        x = torch.stack(xs).to(device=device, dtype=torch.long)
        y = torch.stack(ys).to(device=device, dtype=torch.long)
        logits, _, _, _ = model(x, t_coord=None, compute_residual=False)
        ce = F.cross_entropy(logits.reshape(-1, 256), y.reshape(-1))
        total_nats += ce.item() * len(chunk)
        total_samples += len(chunk)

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


def _sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps" and hasattr(torch.mps, "synchronize"):
        torch.mps.synchronize()


def test_pinn_system_identification(
    zeta_true: float = 0.25,
    omega0_true: float = 2.0,
    steps: int = 600,
    lr: float = 1e-2,
    seed: int = 42,
    device_str: str = "auto",
) -> None:
    """
    Standalone test verifying that PINNFieldHead.forward_with_residual learns accurate
    zeta and omega0 parameters and drives the PDE residual down on a known forced
    damped harmonic oscillator trajectory.
    """
    device = select_device(device_str)
    torch.manual_seed(seed)

    assert 0.0 <= zeta_true < 1.0, "zeta_true must be < 1.0 for underdamped oscillation."
    T = 200
    dt = 0.02
    t_grid = torch.arange(T, device=device, dtype=torch.float32) * dt

    amp = 0.6
    omega_d = omega0_true * math.sqrt(max(1e-6, 1.0 - zeta_true ** 2))
    x_true = amp * torch.sin(omega_d * t_grid)
    dx_true = amp * omega_d * torch.cos(omega_d * t_grid)
    d2x_true = -amp * (omega_d ** 2) * torch.sin(omega_d * t_grid)
    f_true = d2x_true + 2.0 * zeta_true * omega0_true * dx_true + (omega0_true ** 2) * x_true

    ctx_base = torch.stack(
        [torch.sin(t_grid), torch.cos(t_grid), t_grid / (t_grid[-1] + 1e-6)], dim=-1
    ).unsqueeze(0)  # (1, T, 3)

    head = PINNFieldHead(d_model=3, hidden_dim=64).to(device)
    with torch.no_grad():
        head.forcing_proj.weight.zero_()
        head.forcing_proj.bias.zero_()

    t_coord = t_grid.view(1, T, 1).clone().detach().requires_grad_(True)
    target_u = x_true.view(1, T, 1)
    target_f = f_true.view(1, T, 1)

    opt = torch.optim.Adam(head.parameters(), lr=lr)

    def eval_pde_residual() -> float:
        with torch.enable_grad():
            _, res, _ = head.forward_with_residual(
                ctx_base,
                t_coord,
                dt=dt,
                compute_residual=True,
                external_forcing=target_f,
                external_target=target_u,
            )
            assert res is not None
            return res.pow(2).mean().item()

    initial_pde = eval_pde_residual()

    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        _, res, fit_loss = head.forward_with_residual(
            ctx_base,
            t_coord,
            dt=dt,
            compute_residual=True,
            external_forcing=target_f,
            external_target=target_u,
        )
        assert res is not None and fit_loss is not None
        pde_loss = res.pow(2).mean()
        loss = fit_loss + pde_loss
        loss.backward()
        opt.step()

    final_pde = eval_pde_residual()
    zeta_est, omega0_est = [p.item() for p in head.physical_params()]

    assert final_pde < initial_pde * 0.05, (
        f"PDE residual did not drop enough: initial={initial_pde:.4e}, final={final_pde:.4e}"
    )
    assert abs(zeta_est - zeta_true) < 0.08, (
        f"zeta estimate out of tolerance: est={zeta_est:.4f}, true={zeta_true:.4f}"
    )
    assert abs(omega0_est - omega0_true) < 0.15, (
        f"omega0 estimate out of tolerance: est={omega0_est:.4f}, true={omega0_true:.4f}"
    )

    print(
        f"PASS: PINN system ID on {device} | "
        f"zeta: {zeta_est:.4f} (true {zeta_true:.4f}) | "
        f"omega0: {omega0_est:.4f} (true {omega0_true:.4f}) | "
        f"pde_loss: {initial_pde:.3e} -> {final_pde:.3e}"
    )


def test_causality(
    d_model: int = 64,
    n_layers: int = 2,
    max_kernel_len: Optional[int] = None,
    seq_len: int = 96,
    batch_size: int = 3,
    cutoffs: Tuple[int, ...] = (1, 16, 48, 80),
    seeds: Tuple[int, ...] = (0, 42),
    conv_modes: Tuple[str, ...] = ("conv1d", "fft", "scan"),
    device_str: str = "auto",
    rtol: float = 1e-5,
    atol: float = 1e-6,
) -> None:
    """
    Standalone causality check mutating future byte positions (idx >= cutoff)
    in RawResonantPINNLM and verifying earlier logits, u_field, and PINN
    residuals at indices < cutoff remain unchanged.
    """
    device = select_device(device_str)
    checked = 0
    max_diff_seen = 0.0

    for mode in conv_modes:
        for seed in seeds:
            torch.manual_seed(seed)
            model = RawResonantPINNLM(
                d_model=d_model,
                n_layers=n_layers,
                max_kernel_len=max_kernel_len,
                conv_mode=mode,
            ).to(device)
            model.eval()

            x_orig = torch.randint(0, 256, (batch_size, seq_len), device=device, dtype=torch.long)
            t_orig = model.make_t_coord(batch_size, seq_len, device, requires_grad=True)
            logits_orig, u_orig, res_orig, _ = model(
                x_orig, t_coord=t_orig, compute_residual=True
            )
            assert res_orig is not None

            for cutoff in cutoffs:
                if cutoff >= seq_len:
                    continue
                x_mut = x_orig.clone()
                future_noise = torch.randint(
                    0, 256, (batch_size, seq_len - cutoff), device=device, dtype=torch.long
                )
                future_noise = torch.where(
                    future_noise == x_mut[:, cutoff:],
                    (future_noise + 1) % 256,
                    future_noise,
                )
                x_mut[:, cutoff:] = future_noise

                t_mut = model.make_t_coord(batch_size, seq_len, device, requires_grad=True)
                logits_mut, u_mut, res_mut, _ = model(
                    x_mut, t_coord=t_mut, compute_residual=True
                )
                assert res_mut is not None

                l_diff = (logits_orig[:, :cutoff, :] - logits_mut[:, :cutoff, :]).abs().max().item()
                u_diff = (u_orig[:, :cutoff, :] - u_mut[:, :cutoff, :]).abs().max().item()
                r_diff = (res_orig[:, :cutoff, :] - res_mut[:, :cutoff, :]).abs().max().item()
                max_diff_seen = max(max_diff_seen, l_diff, u_diff, r_diff)
                checked += 1

                assert torch.allclose(
                    logits_orig[:, :cutoff, :], logits_mut[:, :cutoff, :], rtol=rtol, atol=atol
                ), f"Future mutation leaked into logits before cutoff={cutoff} (mode={mode}, seed={seed}): diff={l_diff:.3e}"
                assert torch.allclose(
                    u_orig[:, :cutoff, :], u_mut[:, :cutoff, :], rtol=rtol, atol=atol
                ), f"Future mutation leaked into u_field before cutoff={cutoff} (mode={mode}, seed={seed}): diff={u_diff:.3e}"
                assert torch.allclose(
                    res_orig[:, :cutoff, :], res_mut[:, :cutoff, :], rtol=rtol, atol=atol
                ), f"Future mutation leaked into PINN residual before cutoff={cutoff} (mode={mode}, seed={seed}): diff={r_diff:.3e}"

    print(
        f"PASS: Verified {checked} causality checks on {device} | "
        f"max_prefix_diff={max_diff_seen:.2e} (rtol={rtol}, atol={atol})"
    )


def test_conv_equivalence(
    d_model: int = 64,
    batch_size: int = 4,
    seq_lengths: Tuple[int, ...] = (1, 7, 64, 256, 512),
    seeds: Tuple[int, ...] = (0, 42, 1337),
    device_str: str = "auto",
    rtol: float = 1e-4,
    atol: float = 1e-5,
) -> None:
    """
    Standalone equivalence check asserting that CausalResonantMixer's conv1d, fft,
    and scan (IIR) modes produce matching outputs across sequence lengths and seeds.
    """
    device = select_device(device_str)
    max_diff_seen = 0.0
    checked = 0

    for seed in seeds:
        torch.manual_seed(seed)
        for T in seq_lengths:
            # 1) Full untruncated IIR parity: conv1d vs fft vs scan
            mixer_conv = CausalResonantMixer(
                d_model=d_model, max_kernel_len=None, conv_mode="conv1d"
            ).to(device)
            mixer_fft = CausalResonantMixer(
                d_model=d_model, max_kernel_len=None, conv_mode="fft"
            ).to(device)
            mixer_scan = CausalResonantMixer(
                d_model=d_model, max_kernel_len=None, conv_mode="scan"
            ).to(device)
            mixer_fft.load_state_dict(mixer_conv.state_dict())
            mixer_scan.load_state_dict(mixer_conv.state_dict())
            mixer_conv.eval()
            mixer_fft.eval()
            mixer_scan.eval()

            x = torch.randn(batch_size, T, d_model, device=device)
            with torch.no_grad():
                y_conv = mixer_conv(x)
                y_fft = mixer_fft(x)
                y_scan = mixer_scan(x)

            diff_fft = (y_conv - y_fft).abs().max().item()
            diff_scan = (y_conv - y_scan).abs().max().item()
            max_diff_seen = max(max_diff_seen, diff_fft, diff_scan)
            checked += 2

            assert torch.allclose(y_conv, y_fft, rtol=rtol, atol=atol), (
                f"conv1d/fft mismatch (IIR) for seed={seed}, seq_len={T}: "
                f"max_abs_diff={diff_fft:.3e}"
            )
            assert torch.allclose(y_conv, y_scan, rtol=rtol, atol=atol), (
                f"conv1d/scan mismatch (IIR) for seed={seed}, seq_len={T}: "
                f"max_abs_diff={diff_scan:.3e}"
            )

            # 2) Optional capped FIR parity when max_kernel_len < T
            if T > 256:
                mixer_conv_fir = CausalResonantMixer(
                    d_model=d_model, max_kernel_len=256, conv_mode="conv1d"
                ).to(device)
                mixer_fft_fir = CausalResonantMixer(
                    d_model=d_model, max_kernel_len=256, conv_mode="fft"
                ).to(device)
                mixer_conv_fir.load_state_dict(mixer_conv.state_dict())
                mixer_fft_fir.load_state_dict(mixer_conv.state_dict())
                mixer_conv_fir.eval()
                mixer_fft_fir.eval()
                with torch.no_grad():
                    y_cf = mixer_conv_fir(x)
                    y_ff = mixer_fft_fir(x)
                diff_fir = (y_cf - y_ff).abs().max().item()
                max_diff_seen = max(max_diff_seen, diff_fir)
                checked += 1
                assert torch.allclose(y_cf, y_ff, rtol=rtol, atol=atol), (
                    f"conv1d/fft mismatch (FIR=256) for seed={seed}, seq_len={T}: "
                    f"max_abs_diff={diff_fir:.3e}"
                )

    print(
        f"PASS: Verified {checked} conv/IIR equivalence cases on {device} | "
        f"max_abs_diff={max_diff_seen:.2e} (rtol={rtol}, atol={atol})"
    )


def test_recurrent_equivalence(
    d_model: int = 64,
    n_layers: int = 2,
    seq_len: int = 320,
    batch_size: int = 3,
    seeds: Tuple[int, ...] = (0, 42),
    device_str: str = "auto",
    rtol: float = 1e-4,
    atol: float = 1e-5,
) -> None:
    """
    Verifies that parallel forward, chunked prefill + step, and pure token-by-token
    O(1) IIR step produce identical outputs across sequences longer than 256 bytes
    with zero context truncation.
    """
    device = select_device(device_str)
    max_diff_seen = 0.0
    checked = 0

    for mode in ("conv1d", "fft"):
        for seed in seeds:
            torch.manual_seed(seed)

            # 1) Standalone CausalResonantMixer check
            mixer = CausalResonantMixer(
                d_model=d_model, max_kernel_len=None, conv_mode=mode
            ).to(device)
            mixer.eval()
            x = torch.randn(batch_size, seq_len, d_model, device=device)
            with torch.no_grad():
                y_par = mixer(x)
                y_c1, st = mixer.forward_with_state(x[:, :120, :])
                y_c2, st = mixer.forward_with_state(x[:, 120:250, :], state=st)
                step_outs = []
                for t in range(250, seq_len):
                    yt, st = mixer.step(x[:, t, :], state=st)
                    step_outs.append(yt)
                y_hybrid = torch.cat([y_c1, y_c2, torch.stack(step_outs, dim=1)], dim=1)

                st_pure = mixer.init_state(batch_size, device)
                pure_outs = []
                for t in range(seq_len):
                    yt, st_pure = mixer.step(x[:, t, :], state=st_pure)
                    pure_outs.append(yt)
                y_pure = torch.stack(pure_outs, dim=1)

            d1 = (y_par - y_hybrid).abs().max().item()
            d2 = (y_par - y_pure).abs().max().item()
            max_diff_seen = max(max_diff_seen, d1, d2)
            checked += 2
            assert torch.allclose(y_par, y_hybrid, rtol=rtol, atol=atol), (
                f"Mixer chunked prefill+step mismatch (mode={mode}, seed={seed}): diff={d1:.3e}"
            )
            assert torch.allclose(y_par, y_pure, rtol=rtol, atol=atol), (
                f"Mixer pure step mismatch (mode={mode}, seed={seed}): diff={d2:.3e}"
            )

            # 2) Full RawResonantPINNLM check (stem + stacked blocks + PINN trajectory feedback)
            model = RawResonantPINNLM(
                d_model=d_model,
                n_layers=n_layers,
                max_kernel_len=None,
                conv_mode=mode,
            ).to(device)
            model.eval()
            tokens = torch.randint(0, 256, (batch_size, seq_len), device=device, dtype=torch.long)
            with torch.no_grad():
                logits_par, _, _, _ = model(tokens, t_coord=None, compute_residual=False)

                l_pre, m_state = model.prefill(tokens[:, :150])
                l_steps = []
                for t in range(150, seq_len):
                    lt, m_state = model.step(tokens[:, t], state=m_state)
                    l_steps.append(lt)
                logits_hybrid = torch.cat([l_pre, torch.stack(l_steps, dim=1)], dim=1)

                m_pure = model.init_state(batch_size, device)
                l_pure = []
                for t in range(seq_len):
                    lt, m_pure = model.step(tokens[:, t], state=m_pure)
                    l_pure.append(lt)
                logits_pure = torch.stack(l_pure, dim=1)

            m_d1 = (logits_par - logits_hybrid).abs().max().item()
            m_d2 = (logits_par - logits_pure).abs().max().item()
            max_diff_seen = max(max_diff_seen, m_d1, m_d2)
            checked += 2
            assert torch.allclose(logits_par, logits_hybrid, rtol=rtol, atol=atol), (
                f"LM prefill+step mismatch (mode={mode}, seed={seed}): diff={m_d1:.3e}"
            )
            assert torch.allclose(logits_par, logits_pure, rtol=rtol, atol=atol), (
                f"LM pure step mismatch (mode={mode}, seed={seed}): diff={m_d2:.3e}"
            )

    print(
        f"PASS: Verified {checked} parallel-vs-O(1)-recurrent checks (T={seq_len}) on {device} | "
        f"max_abs_diff={max_diff_seen:.2e} (rtol={rtol}, atol={atol})"
    )


def run_all_self_tests(args: argparse.Namespace) -> None:
    print("=== Running Full Self-Test Suite ===")
    kernel_cap = args.kernel_len if args.kernel_len > 0 else None
    test_conv_equivalence(
        d_model=min(args.d_model, 64),
        batch_size=min(args.batch_size, 4),
        device_str=args.device,
    )
    test_recurrent_equivalence(
        d_model=min(args.d_model, 64),
        n_layers=min(args.layers, 2),
        batch_size=min(args.batch_size, 3),
        device_str=args.device,
    )
    test_causality(
        d_model=min(args.d_model, 64),
        n_layers=min(args.layers, 2),
        max_kernel_len=kernel_cap,
        batch_size=min(args.batch_size, 3),
        device_str=args.device,
    )
    test_pinn_system_identification(device_str=args.device)
    print("=== All Self-Tests Passed ===\n")


def run_conv_benchmark(args: argparse.Namespace) -> None:
    device = select_device(args.device)
    torch.manual_seed(args.seed)
    seq_lengths = [128, 512, 2048]
    batch_size = min(args.batch_size, 8)
    iters = 20

    print(
        f"Benchmarking CausalResonantMixer on {device} "
        f"(B={batch_size}, D={args.d_model}, iters={iters})"
    )
    print(
        f"{'seq_len':>8} | {'k_len':>6} | {'conv1d (ms)':>11} | "
        f"{'fft (ms)':>10} | {'step (us/tok)':>13} | {'max_diff':>10}"
    )
    print("-" * 74)

    for T in seq_lengths:
        k_len = min(T, args.kernel_len) if args.kernel_len > 0 else T
        kernel_cap = args.kernel_len if args.kernel_len > 0 else None
        mixer_conv = CausalResonantMixer(
            d_model=args.d_model, max_kernel_len=kernel_cap, conv_mode="conv1d"
        ).to(device)
        mixer_fft = CausalResonantMixer(
            d_model=args.d_model, max_kernel_len=kernel_cap, conv_mode="fft"
        ).to(device)
        mixer_fft.load_state_dict(mixer_conv.state_dict())
        mixer_conv.eval()
        mixer_fft.eval()

        x = torch.randn(batch_size, T, args.d_model, device=device)
        x_step = x[:, 0, :]
        with torch.no_grad():
            y_conv = mixer_conv(x)
            y_fft = mixer_fft(x)
            max_diff = (y_conv - y_fft).abs().max().item()

            state = mixer_conv.init_state(batch_size, device)
            for _ in range(3):
                _ = mixer_conv(x)
                _ = mixer_fft(x)
                _, state = mixer_conv.step(x_step, state=state)
            _sync_device(device)

            t0 = time.perf_counter()
            for _ in range(iters):
                _ = mixer_conv(x)
            _sync_device(device)
            conv_ms = (time.perf_counter() - t0) * 1000.0 / iters

            t0 = time.perf_counter()
            for _ in range(iters):
                _ = mixer_fft(x)
            _sync_device(device)
            fft_ms = (time.perf_counter() - t0) * 1000.0 / iters

            step_iters = 200
            t0 = time.perf_counter()
            for _ in range(step_iters):
                _, state = mixer_conv.step(x_step, state=state)
            _sync_device(device)
            step_us = (time.perf_counter() - t0) * 1e6 / step_iters

        print(
            f"{T:8d} | {k_len:6d} | {conv_ms:11.3f} | "
            f"{fft_ms:10.3f} | {step_us:13.2f} | {max_diff:10.2e}"
        )


def load_training_bytes(data_arg: str) -> Tuple[bytes, str]:
    """
    Loads raw training bytes from `data_arg` (defaulting to 'data.txt' in CWD or
    script directory). Falls back to DEFAULT_CORPUS only if no 'data.txt' is found.
    """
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
    """
    Separates parameters into decayed matrix/conv weights and non-decayed parameters
    (biases, LayerNorm weights, 0D/1D tensors, and physical oscillator parameters).
    """
    no_decay_names = {"raw_gamma", "omega", "phase", "raw_zeta", "raw_omega0"}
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

    param_groups: List[Dict[str, object]] = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    n_decay = sum(p.numel() for p in decay_params)
    n_no_decay = sum(p.numel() for p in no_decay_params)
    return param_groups, n_decay, n_no_decay


def train(args: argparse.Namespace) -> None:
    kernel_cap = args.kernel_len if args.kernel_len > 0 else None

    if args.test_pinn:
        test_pinn_system_identification(device_str=args.device)
        return

    if args.test_causality:
        test_causality(
            d_model=args.d_model,
            n_layers=args.layers,
            max_kernel_len=kernel_cap,
            batch_size=min(args.batch_size, 8),
            device_str=args.device,
        )
        return

    if args.test_conv:
        test_conv_equivalence(
            d_model=args.d_model,
            batch_size=min(args.batch_size, 8),
            device_str=args.device,
        )
        return

    if args.test_recurrent:
        test_recurrent_equivalence(
            d_model=args.d_model,
            n_layers=args.layers,
            batch_size=min(args.batch_size, 4),
            device_str=args.device,
        )
        return

    if args.benchmark:
        run_conv_benchmark(args)
        return

    if not args.skip_tests:
        run_all_self_tests(args)

    device = select_device(args.device)
    torch.manual_seed(args.seed)

    raw_bytes, data_source = load_training_bytes(args.data)
    tensor_data = torch.tensor(list(raw_bytes), dtype=torch.long)
    train_data, val_data = split_corpus_blocks(
        tensor_data, seq_len=args.seq_len, val_fraction=0.1, seed=args.seed
    )

    model = RawResonantPINNLM(
        d_model=args.d_model,
        n_layers=args.layers,
        max_kernel_len=kernel_cap,
        pinn_hidden=args.pinn_hidden,
        dt=args.dt,
        conv_mode=args.conv_mode,
    ).to(device)

    param_groups, n_decay, n_no_decay = build_optimizer_param_groups(
        model, weight_decay=args.weight_decay
    )
    optimizer = torch.optim.AdamW(param_groups, lr=args.lr)
    warmup_steps = min(max(10, args.steps // 10), args.steps)

    print(
        f"Device: {device} | data: {data_source} | conv_mode: {args.conv_mode} | "
        f"kernel_cap: {kernel_cap or 'untruncated-IIR'} | "
        f"Corpus bytes: {tensor_data.numel()} "
        f"(train: {train_data.numel()}, val: {val_data.numel()}) | "
        f"Params: {n_decay + n_no_decay:,} (decay: {n_decay:,}, no_decay: {n_no_decay:,})"
    )
    model.train()
    best_val_bpb = float("inf")
    t0 = time.time()

    for step in range(1, args.steps + 1):
        lr_mult = get_lr_multiplier(step, args.steps, warmup_steps)
        for group in optimizer.param_groups:
            group["lr"] = args.lr * lr_mult

        x, y = get_batch(train_data, args.batch_size, args.seq_len, device)
        t_coord = model.make_t_coord(args.batch_size, args.seq_len, device, requires_grad=True)

        optimizer.zero_grad(set_to_none=True)
        logits, _, residual, aux_loss = model(x, t_coord=t_coord, compute_residual=True)
        assert residual is not None and aux_loss is not None

        ce_loss = F.cross_entropy(logits.reshape(-1, 256), y.reshape(-1))
        pde_loss = residual.pow(2).mean()
        osc_loss = model.compute_oscillator_coupling_loss()
        loss = ce_loss + args.pinn_weight * (pde_loss + aux_loss + osc_loss)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()

        if step % args.log_every == 0 or step == 1:
            elapsed = time.time() - t0
            val_bpb = estimate_val_bpc(model, val_data, args.batch_size, args.seq_len, device)
            if val_bpb < best_val_bpb:
                best_val_bpb = val_bpb
                if args.save_path:
                    torch.save(
                        {
                            "model_state_dict": model.state_dict(),
                            "step": step,
                            "val_bpb": val_bpb,
                        },
                        args.save_path,
                    )
            zeta, omega0 = [p.item() for p in model.pinn_head.physical_params()]
            cur_lr = optimizer.param_groups[0]["lr"]
            print(
                f"step {step:4d}/{args.steps} | lr {cur_lr:.2e} | loss {loss.item():.4f} | "
                f"ce {ce_loss.item():.4f} | pde {pde_loss.item():.5f} | "
                f"osc {osc_loss.item():.4f} | val_bpb {val_bpb:.3f} | "
                f"zeta {zeta:.3f} w0 {omega0:.3f} | {elapsed:.1f}s"
            )

    if args.save_path:
        ckpt = torch.load(args.save_path, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model_state_dict"])

    sample = model.generate_bytes(
        prompt_bytes=args.prompt.encode("utf-8"),
        max_new_bytes=args.gen_bytes,
        temperature=args.temperature,
        device=device,
    )
    print("\n--- Generated Output (decoded UTF-8, errors replaced) ---")
    print(sample.decode("utf-8", errors="replace"))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a raw-byte Resonant + PINN language model prototype."
    )
    parser.add_argument(
        "--data",
        type=str,
        default="data.txt",
        help="Path to raw text/byte file (defaults to 'data.txt'; falls back to DEFAULT_CORPUS if missing).",
    )
    parser.add_argument("--device", type=str, default="auto", help="auto, cpu, cuda, or mps.")
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument("--d-model", type=int, default=192)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument(
        "--kernel-len",
        type=int,
        default=0,
        help="Optional FIR kernel cap for parallel forward (0 = exact untruncated IIR matching O(1) step).",
    )
    parser.add_argument(
        "--conv-mode",
        type=str,
        default="auto",
        choices=["auto", "conv1d", "fft", "scan"],
        help="Causal mixer sequence backend.",
    )
    parser.add_argument("--skip-tests", action="store_true", help="Skip pre-training self-tests.")
    parser.add_argument("--test-pinn", action="store_true", help="Verify PINNFieldHead learns zeta and omega0 and reduces PDE residual.")
    parser.add_argument("--test-causality", action="store_true", help="Verify mutating future bytes leaves earlier outputs unchanged.")
    parser.add_argument("--test-conv", action="store_true", help="Assert conv1d, fft, and scan IIR equivalence across seeds and lengths.")
    parser.add_argument("--test-recurrent", action="store_true", help="Assert parallel forward, chunked prefill, and O(1) step equivalence.")
    parser.add_argument("--benchmark", action="store_true", help="Benchmark conv1d, fft, and O(1) IIR step across sequence lengths.")
    parser.add_argument("--pinn-hidden", type=int, default=64)
    parser.add_argument("--dt", type=float, default=0.05, help="Continuous step size for PINN t_coord.")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--pinn-weight", type=float, default=0.05)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--save-path", type=str, default="best_shakespeare.pt", help="Optional path to save best checkpoint.")
    parser.add_argument("--prompt", type=str, default="First Citizen:\n")
    parser.add_argument("--gen-bytes", type=int, default=160)
    parser.add_argument("--temperature", type=float, default=0.8)
    return parser.parse_args()


if __name__ == "__main__":
    try:
        train(parse_args())
    except AssertionError as exc:
        print(f"\nFAIL: {exc}", file=sys.stderr)
        sys.exit(1)