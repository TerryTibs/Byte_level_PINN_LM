import argparse
import math
import os
import sys
import time
from bisect import bisect_right
import inspect
from contextlib import nullcontext
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import Byte_Level_PINN_LM25_wave_to_pinn as lm19

DOMAIN_TAGS = [
    "STORIES", "WIKI", "WEB_EDU", "TEXTBOOK", "CODE",
    "PHYSICS", "ML_LATEST", "ML_THEORY", "MATH", "CHAT",
]
TAG_TO_ID = {t: i for i, t in enumerate(DOMAIN_TAGS)}
UNKNOWN_DOM = len(DOMAIN_TAGS)

CAT_NAMES = ["alphanumeric", "whitespace  ", "punctuation ", "DOMAIN hdr  ", "END footer  "]
CAT_ALNUM, CAT_WS, CAT_PUNCT, CAT_HDR, CAT_END = 0, 1, 2, 3, 4


def _build_domain_events(source_bytes: bytes) -> List[Tuple[int, int, int]]:
    """Return (marker_start, marker_end_exclusive, domain_id) events for a corpus."""
    events: List[Tuple[int, int, int]] = []
    pos = 0
    while True:
        idx = source_bytes.find(b"<|DOMAIN:", pos)
        if idx < 0:
            break
        end_tag = source_bytes.find(b"|>", idx + 9, idx + 32)
        if end_tag < 0:
            pos = idx + 2
            continue
        tag = source_bytes[idx + 9 : end_tag].decode("ascii", errors="ignore")
        events.append((idx, end_tag + 2, TAG_TO_ID.get(tag, UNKNOWN_DOM)))
        pos = end_tag + 2
    return events


def _validation_block_source_offsets(
    source_length: int,
    validation_block_len: int,
    validation_block_count: int,
    seq_len: int,
    seed: int,
    val_fraction: float = 0.1,
) -> Tuple[List[int], bool]:
    """Reproduce split_corpus_blocks()'s exact source offsets.

    This avoids content-based matching, which cannot disambiguate identical blocks.
    Returns (offsets, is_non_heldout_fallback). The revised model rejects corpora
    that cannot supply two independent partitions, so fallback is always False.
    """
    min_block = seq_len + 1
    if source_length < 2 * min_block:
        raise ValueError(
            f"Corpus too short ({source_length} bytes) for an independent train/validation "
            f"split with seq_len={seq_len}; need at least {2 * min_block}."
        )

    block_size = min(source_length // 2, max(min_block, source_length // 20))
    n_blocks = source_length // block_size
    n_val = max(1, int(round(n_blocks * val_fraction)))
    n_val = min(n_val, n_blocks - 1)
    generator = torch.Generator().manual_seed(seed)
    validation_indices = torch.randperm(n_blocks, generator=generator)[:n_val].tolist()

    if validation_block_len != block_size or validation_block_count != n_val:
        raise RuntimeError(
            "Validation tensor shape does not match split_corpus_blocks(): "
            f"expected ({n_val}, {block_size}), got "
            f"({validation_block_count}, {validation_block_len})."
        )
    return [int(i) * block_size for i in validation_indices], False


def _classify_window_bytes(
    block_bytes: bytes,
    start: int,
    length: int,
    domain_events: List[Tuple[int, int, int]] | None = None,
    absolute_start: int | None = None,
) -> Tuple[List[int], List[int]]:
    """Classify bytes by active domain marker and byte category.

    When source offsets are supplied, the active domain is recovered from the full
    source corpus, including a DOMAIN marker that precedes the validation block.
    """
    if start < 0 or length < 1 or start + length > len(block_bytes):
        raise ValueError(
            f"Invalid window start/length: start={start}, length={length}, "
            f"block_len={len(block_bytes)}."
        )

    initial_dom = UNKNOWN_DOM
    initial_header_tail = 0
    if domain_events is not None and absolute_start is not None:
        event_i = bisect_right(domain_events, (absolute_start, sys.maxsize, sys.maxsize)) - 1
        if event_i >= 0:
            _, event_end, initial_dom = domain_events[event_i]
            if event_end > absolute_start:
                initial_header_tail = min(length, event_end - absolute_start)
    else:
        # Search the complete available block prefix; a domain can span >64 KB.
        prev_hdr = block_bytes.rfind(b"<|DOMAIN:", 0, start)
        if prev_hdr != -1:
            end_tag = block_bytes.find(b"|>", prev_hdr + 9, prev_hdr + 32)
            if end_tag != -1:
                tag = block_bytes[prev_hdr + 9 : end_tag].decode("ascii", errors="ignore")
                initial_dom = TAG_TO_ID.get(tag, UNKNOWN_DOM)

    win_end = start + length
    scan = block_bytes[start : min(len(block_bytes), win_end + 32)]
    dom_ids = [initial_dom] * length
    cats = [CAT_PUNCT] * length

    for i in range(length):
        b = scan[i]
        if b in (9, 10, 13, 32):
            cats[i] = CAT_WS
        elif (48 <= b <= 57) or (65 <= b <= 90) or (97 <= b <= 122):
            cats[i] = CAT_ALNUM
    if initial_header_tail:
        for j in range(initial_header_tail):
            cats[j] = CAT_HDR

    pos = 0
    while pos < length:
        idx = scan.find(b"<|", pos, length)
        if idx == -1:
            break
        if scan.startswith(b"<|DOMAIN:", idx):
            end_tag = scan.find(b"|>", idx + 9, idx + 32)
            if end_tag != -1:
                tag = scan[idx + 9 : end_tag].decode("ascii", errors="ignore")
                current_dom = TAG_TO_ID.get(tag, UNKNOWN_DOM)
                for j in range(idx, length):
                    dom_ids[j] = current_dom
                for j in range(idx, min(length, end_tag + 2)):
                    cats[j] = CAT_HDR
                pos = end_tag + 2
                continue
        elif scan.startswith(b"<|END|>", idx):
            for j in range(idx, min(length, idx + 7)):
                cats[j] = CAT_END
            pos = idx + 7
            continue
        pos = idx + 2

    return dom_ids, cats


@torch.no_grad()
def forward_with_internals(
    model: lm19.RawResonantPINNLM,
    raw_bytes: torch.Tensor,
    use_amp: bool,
) -> Tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
    torch.Tensor, torch.Tensor, torch.Tensor | None,
]:
    """Returns logits, phase-space states, adaptive modulation and wave taps.

    This mirrors RawResonantPINNLM.forward(), including the per-block wave-tap
    collection and its contribution to the PINN forcing.
    """
    amp_ctx = (
        torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
        if use_amp
        else nullcontext()
    )
    with amp_ctx:
        x_raw = model.byte_embed(raw_bytes)
        h = model.embed_drop(model.stem(x_raw))
        dg_layers = []
        for block in model.blocks:
            if isinstance(block, lm19.HierarchicalResonantBlock):
                h_norm = block.norm1(h)
                if block.adapt is not None:
                    mod = block.adapt(h_norm)
                    dg_layers.append(mod["delta_log_gamma"].float().mean(dim=-1))
                    h = h + block.resid_drop(block.mixer(h_norm, modulation=mod))
                else:
                    h = h + block.resid_drop(block.mixer(h_norm, modulation=None))
                h = h + block.resid_drop(block.mlp(block.norm2(h)))
            else:
                h = block(h)

        # The model's own forward() collects and clears these per-block taps here.
        wave_taps = model._collect_wave_taps()
        h = model.norm_out(h)
        u_state, v_state, err_u, hat_u_next = model.dynamics.compute_phase_space_rollout(
            h, x_raw, wave_taps=wave_taps
        )
        h_coupled = (
            model.dynamics.couple_hidden(h, u_state, v_state, err_u, hat_u_next)
            if model.use_feedback
            else h
        )
        logits = model.lm_head(h_coupled)

    dg_mean = (
        torch.stack(dg_layers, dim=0).mean(dim=0)
        if dg_layers
        else torch.zeros(raw_bytes.shape, device=raw_bytes.device, dtype=torch.float32)
    )
    return logits, u_state, v_state, err_u, hat_u_next, dg_mean, wave_taps


def sample_val_positions(val_data: torch.Tensor, seq_len: int, n_windows: int) -> List[Tuple[int, int]]:
    if val_data.ndim != 2:
        raise ValueError(f"val_data must be rank 2, got shape={tuple(val_data.shape)}")
    if seq_len < 1:
        raise ValueError(f"seq_len must be >= 1, got {seq_len}")
    if n_windows < 1:
        raise ValueError(f"n_windows must be >= 1, got {n_windows}")
    n_blocks, block_len = val_data.shape
    n_starts = block_len - seq_len
    if n_blocks < 1 or n_starts < 1:
        raise ValueError(
            f"No valid windows: validation shape={tuple(val_data.shape)}, seq_len={seq_len}."
        )
    total = n_blocks * n_starts
    count = min(total, n_windows)
    idxs = (torch.arange(count, dtype=torch.long) * total // count).tolist()
    return [(i // n_starts, i % n_starts) for i in idxs]


@torch.no_grad()
def eval_windows_bpb(
    model: lm19.RawResonantPINNLM,
    val_data: torch.Tensor,
    positions: List[Tuple[int, int]],
    seq_len: int,
    batch_size: int,
    device: torch.device,
    use_amp: bool,
    tail_k: int = 0,
) -> float:
    if seq_len < 1 or batch_size < 1:
        raise ValueError(f"seq_len and batch_size must be positive; got {seq_len}, {batch_size}.")
    if not positions:
        raise ValueError("No validation positions were selected; refusing to report a zero BPB.")
    if tail_k < 0 or tail_k > seq_len:
        raise ValueError(f"tail_k must be in [0, seq_len], got tail_k={tail_k}, seq_len={seq_len}.")
    n_blocks, block_len = val_data.shape
    for b_idx, s_pos in positions:
        if b_idx < 0 or b_idx >= n_blocks or s_pos < 0 or s_pos + seq_len >= block_len:
            raise ValueError(f"Invalid validation position {(b_idx, s_pos)} for seq_len={seq_len}.")
    total_nats = 0.0
    total_toks = 0
    for i in range(0, len(positions), batch_size):
        chunk = positions[i : i + batch_size]
        rows = [val_data[b, s : s + seq_len + 1] for b, s in chunk]
        batch = torch.stack(rows, dim=0).to(device=device, dtype=torch.long)
        x, y = batch[:, :-1], batch[:, 1:]
        amp_ctx = (
            torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
            if use_amp
            else nullcontext()
        )
        with amp_ctx:
            logits, *_ = model(x, t_coord=None, compute_residual=False)
        if tail_k > 0:
            logits = logits[:, -tail_k:, :]
            y = y[:, -tail_k:]
        vocab_size = logits.shape[-1]
        if vocab_size != 256:
            raise ValueError(f"Expected a 256-byte vocabulary, got logits vocab_size={vocab_size}.")
        ce = F.cross_entropy(logits.float().reshape(-1, vocab_size), y.reshape(-1), reduction="sum")
        total_nats += ce.item()
        total_toks += y.numel()
    return (total_nats / max(1, total_toks)) / math.log(2.0)


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Evaluate Byte_Level_PINN_LM23_wave_to_pinn checkpoints on the original held-out split."
    )
    ap.add_argument("--ckpt", default="model_63m_lm19_10dom_2g.pt")
    ap.add_argument("--data", default=None, help="Defaults to the corpus path recorded in the checkpoint's train_meta.")
    ap.add_argument("--clean-whitespace", action="store_true", help="Apply the source model's PDF-whitespace cleaner. Use only if training used --clean-whitespace.")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=None, help="Defaults to checkpoint train_meta.seed; must match training for the original held-out split.")
    ap.add_argument("--seq-len", type=int, default=None, help="Defaults to checkpoint train_meta.seq_len.")
    ap.add_argument("--allow-split-mismatch", action="store_true", help="Proceed despite mismatch with saved training split metadata; held-out status may be invalid.")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--n-windows", type=int, default=320)
    ap.add_argument("--n-extrap", type=int, default=32)
    ap.add_argument("--ntk-extrap", action="store_true", help="Apply NTK-aware RoPE scaling (T / seq_len) for T > seq_len during Test 3.")
    ap.add_argument("--out", default="eval_lm23_report.txt")
    args = ap.parse_args()

    device = lm19.select_device(args.device)
    use_amp = (device.type == "cuda") and torch.cuda.is_bf16_supported()

    print(f"Loading checkpoint: {args.ckpt}")
    # Checkpoint contains optimizer/RNG state too; load it on CPU to avoid wasting VRAM.
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    if not isinstance(ckpt, dict) or "config" not in ckpt or "model_state_dict" not in ckpt:
        raise ValueError("Checkpoint must contain 'config' and 'model_state_dict'.")
    train_meta = ckpt.get("train_meta", {}) or {}
    saved_seed = train_meta.get("seed")
    saved_seq_len = train_meta.get("seq_len")
    saved_data = train_meta.get("data")
    if args.seed is None:
        args.seed = int(saved_seed) if saved_seed is not None else 43
    if args.seq_len is None:
        args.seq_len = int(saved_seq_len) if saved_seq_len is not None else 1024
    saved_default_corpus = (saved_data == "DEFAULT_CORPUS")
    if args.data is None:
        if saved_default_corpus:
            args.data = ""
        else:
            candidates = [saved_data, os.path.basename(saved_data) if saved_data else None, "data_10domain_2g.txt"]
            args.data = next((candidate for candidate in candidates if candidate and os.path.isfile(candidate)), None)
            if args.data is None:
                raise FileNotFoundError(
                    "No --data file supplied and no usable corpus path was found in checkpoint train_meta. "
                    "Supply --data explicitly."
                )
    split_mismatches = []
    if saved_seed is not None and int(args.seed) != int(saved_seed):
        split_mismatches.append(f"seed {args.seed} != checkpoint training seed {saved_seed}")
    if saved_seq_len is not None and int(args.seq_len) != int(saved_seq_len):
        split_mismatches.append(f"seq_len {args.seq_len} != checkpoint training seq_len {saved_seq_len}")
    if saved_data and not saved_default_corpus:
        saved_data_norm = os.path.normcase(os.path.abspath(str(saved_data)))
        current_data_norm = os.path.normcase(os.path.abspath(str(args.data)))
        if saved_data_norm != current_data_norm:
            split_mismatches.append(f"data path {args.data!r} differs from checkpoint training data {saved_data!r}")
    if split_mismatches:
        message = "Validation split/data mismatch: " + "; ".join(split_mismatches) + ". This may include training bytes in evaluation."
        if not args.allow_split_mismatch:
            raise ValueError(message + " Use --allow-split-mismatch only if this is intentional.")
        print("WARNING: " + message)
    if saved_seed is None or saved_seq_len is None or saved_data is None:
        print("WARNING: checkpoint lacks complete train_meta; exact training/validation split reproduction cannot be verified.")
    print("NOTE: this model's train_meta does not record whitespace-cleaning mode; --clean-whitespace must match the original training command.")
    if args.seq_len < 6 or args.batch_size < 1 or args.n_windows < 1 or args.n_extrap < 1:
        raise ValueError(
            "--seq-len must be >= 6 (for burn-in and one-step forecast metrics); "
            "--batch-size, --n-windows and --n-extrap must be positive."
        )

    cfg = dict(ckpt["config"])
    # Defaults match the source model's resume/sample-only compatibility policy
    # for checkpoints created before these switches were added.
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
    cfg.setdefault("compile_scan", False)

    accepted = {
        name for name, param in inspect.signature(lm19.RawResonantPINNLM.__init__).parameters.items()
        if name != "self" and param.kind not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
    }
    unknown_cfg = sorted(set(cfg) - accepted)
    if unknown_cfg:
        raise ValueError(
            "Checkpoint config is not compatible with Byte_Level_PINN_LM23_wave_to_pinn.py. "
            f"Unsupported model config keys: {unknown_cfg}. This may be a checkpoint "
            "from a different LM23 variant; do not silently discard these fields."
        )
    model = lm19.RawResonantPINNLM(**cfg).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    n_params = sum(p.numel() for p in model.parameters())
    saved_val_bpb = ckpt.get("val_bpb")
    saved_val_text = f"{float(saved_val_bpb):.4f}" if isinstance(saved_val_bpb, (int, float)) else "unavailable"
    print(f"Loaded step={ckpt.get('step')} | ckpt val_bpb={saved_val_text} | params={n_params:,}")

    raw_bytes, src = lm19.load_training_bytes(args.data, clean_whitespace=args.clean_whitespace)
    tensor_data = torch.frombuffer(bytearray(raw_bytes), dtype=torch.uint8)
    _, val_data = lm19.split_corpus_blocks(tensor_data, seq_len=args.seq_len, val_fraction=0.1, seed=args.seed)
    val_block_bytes = [val_data[i].numpy().tobytes() for i in range(val_data.shape[0])]
    block_source_offsets, non_heldout_fallback = _validation_block_source_offsets(
        source_length=len(raw_bytes),
        validation_block_len=val_data.shape[1],
        validation_block_count=val_data.shape[0],
        seq_len=args.seq_len,
        seed=args.seed,
        val_fraction=0.1,
    )
    for block_i, (offset, block) in enumerate(zip(block_source_offsets, val_block_bytes)):
        if raw_bytes[offset : offset + len(block)] != block:
            raise RuntimeError(
                f"Validation block {block_i} does not match its deterministic source offset. "
                "Check corpus identity and whitespace preprocessing."
            )
    domain_events = _build_domain_events(raw_bytes)
    if non_heldout_fallback:
        raise RuntimeError("The revised model must not produce a non-held-out validation split.")
    del raw_bytes, tensor_data
    print(f"Validation blocks: {val_data.shape[0]} x {val_data.shape[1]:,} bytes from {src}")
    print(f"Source-domain markers indexed: {len(domain_events):,}; exact split offsets recovered: {len(block_source_offsets):,}")
    if args.clean_whitespace:
        print("Whitespace preprocessing: PDF-whitespace cleaner enabled.")
    else:
        print("Whitespace preprocessing: raw bytes preserved (source model default).")

    lines: List[str] = []
    def log(msg: str) -> None:
        print(msg)
        lines.append(msg)

    t0 = time.perf_counter()
    if val_data.ndim != 2:
        raise ValueError(f"Expected rank-2 validation blocks, got shape={tuple(val_data.shape)}.")
    if val_data.shape[1] <= args.seq_len:
        raise ValueError(
            f"Validation blocks are too short for seq_len={args.seq_len}: shape={tuple(val_data.shape)}."
        )
    can_extrapolate = val_data.shape[1] > 4096
    if not can_extrapolate:
        log(
            f"Context extrapolation skipped: validation block length {val_data.shape[1]} "
            "does not exceed 4096 bytes. Other diagnostics will still run."
        )
    positions = sample_val_positions(val_data, args.seq_len, args.n_windows)

    # The physics diagnostics use a hand-expanded forward pass; prove it matches
    # the model's ordinary forward() before trusting its internal-state metrics.
    probe_b, probe_s = positions[0]
    probe_batch = val_data[probe_b, probe_s : probe_s + args.seq_len + 1].unsqueeze(0).to(
        device=device, dtype=torch.long
    )
    probe_x = probe_batch[:, :-1]
    with torch.no_grad():
        probe_logits_internal, *_ = forward_with_internals(model, probe_x, use_amp)
        probe_amp_ctx = (
            torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)
            if use_amp
            else nullcontext()
        )
        with probe_amp_ctx:
            probe_logits_model, *_ = model(probe_x, t_coord=None, compute_residual=False)
    probe_max_diff = (probe_logits_internal.float() - probe_logits_model.float()).abs().max().item()
    probe_tol = 2e-3 if use_amp else 1e-5
    if not torch.allclose(probe_logits_internal.float(), probe_logits_model.float(), atol=probe_tol, rtol=probe_tol):
        raise RuntimeError(
            "forward_with_internals() does not match model.forward(): "
            f"max_abs_diff={probe_max_diff:.6g}, tolerance={probe_tol}. "
            "The internal-state diagnostics would not be trustworthy."
        )
    log(f"Internal-forward equivalence: PASS (max_abs_diff={probe_max_diff:.3g})")

    # ---- Test 1, 2 & 5: per-domain bpb, boundary reset/surprise, mode diversity & forecast MSE ----
    log("\n=== 1. Per-Domain Held-Out val_bpb & Physics Surprise ===")
    log("  Alignment: val_bpb is assigned by target-byte domain; physics metrics by input-byte domain.")
    dom_nats = [0.0] * (len(DOMAIN_TAGS) + 1)
    dom_cnt = [0] * (len(DOMAIN_TAGS) + 1)
    dom_err = [0.0] * (len(DOMAIN_TAGS) + 1)
    dom_dg = [0.0] * (len(DOMAIN_TAGS) + 1)
    dom_pcnt = [0] * (len(DOMAIN_TAGS) + 1)

    cat_err = [0.0] * len(CAT_NAMES)
    cat_dg = [0.0] * len(CAT_NAMES)
    cat_cnt = [0] * len(CAT_NAMES)

    n_modes = model.dynamics.n_modes
    sum_u = torch.zeros(n_modes, dtype=torch.float64)
    sum_uu = torch.zeros(n_modes, n_modes, dtype=torch.float64)
    total_u_toks = 0

    mse_full = 0.0
    mse_lin = 0.0
    mse_unforced = 0.0
    mse_persist = 0.0
    mse_cnt = 0

    # Save weights for linear / unforced forecasting checks
    orig_rc = model.dynamics.raw_coeffs.detach().clone()
    orig_fw = model.dynamics.input_force.weight.detach().clone()
    orig_fb = model.dynamics.input_force.bias.detach().clone()

    for i in range(0, len(positions), args.batch_size):
        chunk = positions[i : i + args.batch_size]
        rows = [val_data[b, s : s + args.seq_len + 1] for b, s in chunk]
        batch = torch.stack(rows, dim=0).to(device=device, dtype=torch.long)
        x, y = batch[:, :-1], batch[:, 1:]

        with torch.no_grad():
            logits, u_state, v_state, err_u, hat_u_next, dg_mean, wave_taps = forward_with_internals(model, x, use_amp)
            vocab_size = logits.shape[-1]
            if vocab_size != 256:
                raise ValueError(f"Expected a 256-byte vocabulary, got logits vocab_size={vocab_size}.")
            token_nll = F.cross_entropy(logits.float().reshape(-1, vocab_size), y.reshape(-1), reduction="none").view(x.shape).cpu()
            err_mag = err_u.abs().mean(dim=-1).cpu()
            dg_cpu = dg_mean.cpu()

            # Forecast comparisons on t = 4 .. T-2
            if x.shape[1] > 5:
                u_t = u_state[:, 4:-1, :]
                v_t = v_state[:, 4:-1, :]
                u_nxt = u_state[:, 5:, :]
                x_raw = model.byte_embed(x)
                f_full = model.dynamics._combine_forcing(x_raw, wave_taps)
                f_t = f_full[:, 4:-1, :]

                mse_full += (hat_u_next[:, 4:-1, :] - u_nxt).pow(2).sum().item()
                mse_persist += (u_t - u_nxt).pow(2).sum().item()

                with torch.no_grad():
                    model.dynamics.raw_coeffs.zero_()
                try:
                    hat_lin, _ = model.dynamics.rollout_step(u_t, v_t, f_t)
                finally:
                    with torch.no_grad():
                        model.dynamics.raw_coeffs.copy_(orig_rc)
                mse_lin += (hat_lin - u_nxt).pow(2).sum().item()

                hat_free, _ = model.dynamics.rollout_step(u_t, v_t, torch.zeros_like(f_t))
                mse_unforced += (hat_free - u_nxt).pow(2).sum().item()
                mse_cnt += u_nxt.numel()

            # Mode covariance accumulation
            u_flat = u_state[:, 4:, :].reshape(-1, n_modes).double().cpu()
            sum_u += u_flat.sum(dim=0)
            sum_uu += u_flat.T @ u_flat
            total_u_toks += u_flat.shape[0]

        for r_idx, (b_idx, s_pos) in enumerate(chunk):
            # logits at x_t score y_t=x_(t+1), so BPB uses target-byte domain IDs.
            # Physics states and adaptive modulation are aligned to input byte x_t.
            d_ids_input, c_ids_input = _classify_window_bytes(
                val_block_bytes[b_idx], s_pos, args.seq_len,
                domain_events=domain_events,
                absolute_start=block_source_offsets[b_idx] + s_pos,
            )
            d_ids_target, _ = _classify_window_bytes(
                val_block_bytes[b_idx], s_pos + 1, args.seq_len,
                domain_events=domain_events,
                absolute_start=block_source_offsets[b_idx] + s_pos + 1,
            )
            d_input_t = torch.tensor(d_ids_input, dtype=torch.long)
            d_target_t = torch.tensor(d_ids_target, dtype=torch.long)
            c_t = torch.tensor(c_ids_input, dtype=torch.long)
            nll_r = token_nll[r_idx]
            err_r = err_mag[r_idx]
            dg_r = dg_cpu[r_idx]

            for d_id in d_target_t.unique().tolist():
                m_target = d_target_t == d_id
                dom_nats[d_id] += nll_r[m_target].sum().item()
                dom_cnt[d_id] += int(m_target.sum().item())

            for d_id in d_input_t.unique().tolist():
                m_input = d_input_t == d_id
                m_skip = m_input.clone()
                m_skip[:4] = False
                if m_skip.any():
                    dom_err[d_id] += err_r[m_skip].sum().item()
                    dom_dg[d_id] += dg_r[m_skip].sum().item()
                    dom_pcnt[d_id] += int(m_skip.sum().item())

            c_skip = c_t[4:]
            e_skip = err_r[4:]
            g_skip = dg_r[4:]
            for c_id in range(len(CAT_NAMES)):
                m = c_skip == c_id
                if m.any():
                    cat_err[c_id] += e_skip[m].sum().item()
                    cat_dg[c_id] += g_skip[m].sum().item()
                    cat_cnt[c_id] += int(m.sum().item())

    all_bpb = (sum(dom_nats) / max(1, sum(dom_cnt))) / math.log(2.0)
    dom_bpbs = []
    for i, tag in enumerate(DOMAIN_TAGS):
        if dom_cnt[i] == 0:
            log(f"  {tag:10s}: (no tokens sampled)")
            continue
        bpb = (dom_nats[i] / dom_cnt[i]) / math.log(2.0)
        dom_bpbs.append(bpb)
        e_mean = dom_err[i] / max(1, dom_pcnt[i])
        g_mean = dom_dg[i] / max(1, dom_pcnt[i])
        log(f"  {tag:10s}: val_bpb {bpb:.3f} | n={dom_cnt[i]:7,} | mean|err_u| {e_mean:.4f} | mean_dg {g_mean:+.3f}")
    if dom_cnt[UNKNOWN_DOM] > 0:
        unknown_bpb = (dom_nats[UNKNOWN_DOM] / dom_cnt[UNKNOWN_DOM]) / math.log(2.0)
        log(f"  {'UNKNOWN':10s}: val_bpb {unknown_bpb:.3f} | n={dom_cnt[UNKNOWN_DOM]:7,} (unrecognised/missing domain marker)")
    log(f"  OVERALL   : val_bpb {all_bpb:.3f} (macro-avg {sum(dom_bpbs)/max(1,len(dom_bpbs)):.3f})")

    log("\n=== 2. Boundary Reset & Physics Surprise Probe (all val bytes, t>=4) ===")
    for c_id, name in enumerate(CAT_NAMES):
        if cat_cnt[c_id] > 0:
            log(
                f"  {name} (n={cat_cnt[c_id]:7,}): "
                f"mean|err_u| {cat_err[c_id]/cat_cnt[c_id]:.4f} | "
                f"mean_delta_log_gamma {cat_dg[c_id]/cat_cnt[c_id]:+.3f}"
            )

    # ---- Test 3: True length extrapolation (same final 512 bytes!) ----
    log("\n=== 3. Context-Length Extrapolation (identical final 512 target bytes) ===")
    if can_extrapolate:
        extrap_pos = sample_val_positions(val_data, 4096, args.n_extrap)
        attn_blocks = [b for b in model.blocks if isinstance(b, lm19.CausalAttentionBlock)]
        if args.ntk_extrap and not attn_blocks:
            log("  WARNING: --ntk-extrap requested, but the checkpoint has no causal attention blocks; RoPE scaling is a no-op.")
        orig_inv_freqs = [b.inv_freq.detach().clone() for b in attn_blocks]
        for T in (512, 1024, 2048, 4096):
            shifted = [(b, s + (4096 - T)) for b, s in extrap_pos]
            bs = 1 if T >= 4096 else (2 if T >= 2048 else 4)
            ntk_scale = (float(T) / float(args.seq_len)) if (args.ntk_extrap and T > args.seq_len) else 1.0
            try:
                if ntk_scale > 1.0:
                    for b, orig_f in zip(attn_blocks, orig_inv_freqs):
                        if b.head_dim > 2:
                            exponent = torch.arange(
                                0, b.head_dim, 2, device=orig_f.device, dtype=orig_f.dtype
                            ) / float(b.head_dim - 2)
                            # Scale the trained frequencies, preserving any training-time base.
                            b.inv_freq.copy_(orig_f * (ntk_scale ** (-exponent)))
                tail_bpb = eval_windows_bpb(model, val_data, shifted, T, bs, device, use_amp, tail_k=512)
                full_bpb = eval_windows_bpb(model, val_data, shifted, T, bs, device, use_amp, tail_k=0)
            finally:
                for b, orig_f in zip(attn_blocks, orig_inv_freqs):
                    b.inv_freq.copy_(orig_f)
            tag = f" [ntk={ntk_scale:.1f}x]" if ntk_scale > 1.0 else ""
            log(f"  T={T:4d} (bs={bs}){tag}: tail-512 bpb {tail_bpb:.4f} | full-window bpb {full_bpb:.4f}")

    # ---- Test 4: Inference-time causal physics ablations ----
    log("\n=== 4. Inference-Time Causal Physics Ablations (same 80 val windows) ===")
    ab_pos = sample_val_positions(val_data, args.seq_len, 80)
    base_bpb = eval_windows_bpb(model, val_data, ab_pos, args.seq_len, args.batch_size, device, use_amp)
    log(f"  baseline (normal)         : {base_bpb:.4f} (delta +0.0000)")

    if model.use_feedback:
        def _run_slice_mute(label: str, lo: int, hi: int) -> None:
            def _hook(_mod, inp):
                feat = inp[0].clone()
                feat[..., lo:hi] = 0.0
                return (feat,)
            h = model.dynamics.field_feedback.register_forward_pre_hook(_hook)
            try:
                b = eval_windows_bpb(model, val_data, ab_pos, args.seq_len, args.batch_size, device, use_amp)
            finally:
                h.remove()
            log(f"  {label:26s}: {b:.4f} (delta {b - base_bpb:+.4f})")

        M = n_modes
        feedback_in = getattr(model.dynamics.field_feedback, "in_features", None)
        if feedback_in is not None and feedback_in != 4 * M:
            raise RuntimeError(
                f"Feedback feature width mismatch: expected {4 * M}, got {feedback_in}; "
                "the four feature-group ablations are not valid for this model."
            )
        _run_slice_mute("mute u_t", 0, M)
        _run_slice_mute("mute v_t*dt", M, 2 * M)
        _run_slice_mute("mute err_u (surprise)", 2 * M, 3 * M)
        _run_slice_mute("mute hat_u_{t+1} (fcst)", 3 * M, 4 * M)

        orig_fb_flag = model.use_feedback
        try:
            model.use_feedback = False
            b_nofb = eval_windows_bpb(model, val_data, ab_pos, args.seq_len, args.batch_size, device, use_amp)
        finally:
            model.use_feedback = orig_fb_flag
        log(f"  {'mute all feedback':26s}: {b_nofb:.4f} (delta {b_nofb - base_bpb:+.4f})")
    else:
        log("  Feedback ablations skipped: checkpoint has use_feedback=False.")

    try:
        with torch.no_grad():
            model.dynamics.raw_coeffs.zero_()
        b_lin = eval_windows_bpb(model, val_data, ab_pos, args.seq_len, args.batch_size, device, use_amp)
    finally:
        with torch.no_grad():
            model.dynamics.raw_coeffs.copy_(orig_rc)
    log(f"  {'zero nonlinear c_k':26s}: {b_lin:.4f} (delta {b_lin - base_bpb:+.4f})")

    orig_wave_fw = (
        model.dynamics.wave_force.weight.detach().clone()
        if model.dynamics.wave_force is not None else None
    )
    if orig_wave_fw is not None:
        try:
            with torch.no_grad():
                model.dynamics.wave_force.weight.zero_()
            b_nowave = eval_windows_bpb(model, val_data, ab_pos, args.seq_len, args.batch_size, device, use_amp)
        finally:
            with torch.no_grad():
                model.dynamics.wave_force.weight.copy_(orig_wave_fw)
        log(f"  {'zero wave forcing only':26s}: {b_nowave:.4f} (delta {b_nowave - base_bpb:+.4f})")

    try:
        with torch.no_grad():
            model.dynamics.input_force.weight.zero_()
            model.dynamics.input_force.bias.zero_()
            if model.dynamics.wave_force is not None:
                model.dynamics.wave_force.weight.zero_()
        b_nof = eval_windows_bpb(model, val_data, ab_pos, args.seq_len, args.batch_size, device, use_amp)
    finally:
        with torch.no_grad():
            model.dynamics.input_force.weight.copy_(orig_fw)
            model.dynamics.input_force.bias.copy_(orig_fb)
            if orig_wave_fw is not None:
                model.dynamics.wave_force.weight.copy_(orig_wave_fw)
    log(f"  {'zero all forcing f(x,wave)':26s}: {b_nof:.4f} (delta {b_nof - base_bpb:+.4f})")

    # ---- Test 5: ODE 1-step forecasting & mode diversity ----
    log("\n=== 5. ODE 1-Step Latent Forecast MSE (lower is better) ===")
    log(f"  Full nonlinear ODE (LM23) : {mse_full / max(1, mse_cnt):.5f}")
    log(f"  Linear ODE (c_k = 0; same forcing): {mse_lin / max(1, mse_cnt):.5f}")
    log(f"  Unforced ODE (f = 0)      : {mse_unforced / max(1, mse_cnt):.5f}")
    log(f"  Naive persistence (u_t)   : {mse_persist / max(1, mse_cnt):.5f}")

    mean_u = sum_u / max(1, total_u_toks)
    cov_u = (sum_uu / max(1, total_u_toks)) - torch.outer(mean_u, mean_u)
    var_u = cov_u.diag().clamp(min=0.0)
    std_u = torch.sqrt(var_u)
    active_modes = std_u > 1e-8
    denom = torch.outer(std_u, std_u)
    corr = cov_u / denom.clamp(min=1e-12)
    corr[~(active_modes[:, None] & active_modes[None, :])] = float("nan")
    for mode_i in range(n_modes):
        if active_modes[mode_i]:
            corr[mode_i, mode_i] = 1.0
    offdiag_mask = ~torch.eye(n_modes, dtype=torch.bool)
    valid_pair_mask = offdiag_mask & active_modes[:, None] & active_modes[None, :]
    valid_offdiag = corr.abs()[valid_pair_mask]
    mean_off = valid_offdiag.mean().item() if valid_offdiag.numel() else 0.0
    max_off = valid_offdiag.max().item() if valid_offdiag.numel() else 0.0
    zeta_t, omega0_t = model.dynamics.physical_params()

    log("\n=== 6. Mode Diversity (std & correlation of u_state) ===")
    log("  zeta   : " + ", ".join(f"{v:.3f}" for v in zeta_t.cpu().tolist()))
    log("  omega0 : " + ", ".join(f"{v:.3f}" for v in omega0_t.cpu().tolist()))
    log("  std(u) : " + ", ".join(f"{v:.3f}" for v in std_u.tolist()))
    log(f"  active modes (std > 1e-8): {int(active_modes.sum().item())}/{n_modes}")
    log(f"  off-diag |corr|: mean={mean_off:.3f} | max={max_off:.3f} (active mode pairs only)")
    for r in range(n_modes):
        log(f"    m{r}: " + " ".join(f"{corr[r, c]:+.2f}" if torch.isfinite(corr[r, c]) else "  n/a" for c in range(n_modes)))

    log(f"\nDiagnostics completed in {time.perf_counter() - t0:.1f}s")
    out_dir = os.path.dirname(os.path.abspath(args.out))
    os.makedirs(out_dir, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"Saved report to {args.out}")


if __name__ == "__main__":
    main()
