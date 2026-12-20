import argparse
import os
import random
import re
import sys


ML_CATS = {"cs.LG", "cs.AI", "cs.CL", "cs.CV", "cs.NE", "stat.ML", "stat.TH", "stat.ME"}

DOMAIN_TAGS = {
    "simplestories":    "STORIES",
    "wikipedia_en":     "WIKI",
    "fineweb_edu":      "WEB_EDU",
    "cosmopedia":       "TEXTBOOK",
    "codeparrot":       "CODE",
    "physics_papers":   "PHYSICS",
    "ml_papers_latest": "ML_LATEST",
    "ml_theory_papers": "ML_THEORY",
    "finemath":         "MATH",
    "smoltalk":         "CHAT",
}

_RE_REFS_HEADING = re.compile(
    r"\n(?:#{1,4}\s*|\*\*)?(?:references|bibliography)\s*(?:\*\*)?\s*(?:\n|:|$)",
    flags=re.IGNORECASE,
)


def _passes_quality(text: str, min_len: int, max_len: int, min_ascii: float) -> bool:
    if len(text) < min_len or len(text) > max_len:
        return False
    # Prevent accidental injection of synthetic boundary/domain headers
    if "<|DOMAIN:" in text or "<|END|>" in text:
        return False
    ascii_chars = sum(1 for ch in text if 9 <= ord(ch) <= 126)
    return (ascii_chars / max(1, len(text))) >= min_ascii


def clean_prose(text: str, min_len: int = 150, max_len: int = 25000, min_ascii: float = 0.94) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\u00a0", " ")
    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in text.split("\n")]
    text = "\n".join(lines).strip()
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text if _passes_quality(text, min_len, max_len, min_ascii) else ""


def clean_indented_doc(text: str, min_len: int = 120, max_len: int = 20000, min_ascii: float = 0.95) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\u00a0", " ")
    lines = [ln.rstrip() for ln in text.split("\n")]
    text = "\n".join(lines).strip()
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text if _passes_quality(text, min_len, max_len, min_ascii) else ""


def clean_arxiv_paper(row: dict, ml_only: bool = False) -> str:
    if ml_only:
        cats = {
            c.strip()
            for c in str(row.get("categories", "")).replace(",", " ").replace(";", " ").split()
        }
        if not (cats & ML_CATS):
            return ""
    title = str(row.get("title", "")).strip()
    abstract = str(row.get("abstract", "")).strip()
    body = str(row.get("text", "")).strip()
    # Trim trailing References/Bibliography heading only (avoid matching mid-sentence "References to...")
    body = _RE_REFS_HEADING.split(body, maxsplit=1)[0]
    if len(body) > 14000:
        body = body[:14000].rsplit("\n", 1)[0]
    parts = [p for p in (title, f"Abstract: {abstract}" if abstract else "", body) if p]
    return clean_indented_doc("\n\n".join(parts), min_len=150, max_len=18000, min_ascii=0.94)


def format_row(name: str, row: dict) -> str:
    if name == "simplestories":
        return clean_prose(str(row.get("story", "")))
    if name == "wikipedia_en":
        title = str(row.get("title", "")).strip()
        body = str(row.get("text", "")).strip()
        return clean_prose(f"{title}\n\n{body}" if title and body else body)
    if name == "fineweb_edu":
        return clean_prose(str(row.get("text", "")))
    if name == "cosmopedia":
        txt = row.get("text", "")
        if not isinstance(txt, str) or not txt:
            str_vals = [v for v in row.values() if isinstance(v, str)]
            txt = max(str_vals, key=len) if str_vals else ""
        return clean_prose(txt)
    if name == "codeparrot":
        return clean_indented_doc(str(row.get("content", "")))
    if name == "physics_papers":
        return clean_arxiv_paper(row, ml_only=False)
    if name in ("ml_papers_latest", "ml_theory_papers"):
        return clean_arxiv_paper(row, ml_only=True)
    if name == "finemath":
        return clean_indented_doc(str(row.get("text", "")), min_len=150, max_len=25000, min_ascii=0.94)
    if name == "smoltalk":
        msgs = row.get("messages", [])
        if not isinstance(msgs, list) or not msgs:
            return ""
        turns = []
        for m in msgs:
            if isinstance(m, dict):
                role = str(m.get("role", "")).strip().capitalize()
                content = str(m.get("content", "")).strip()
                if role and content:
                    turns.append(f"{role}: {content}")
        return clean_indented_doc("\n\n".join(turns))
    return ""


def wrap_doc(name: str, cleaned: str) -> tuple[bytes, int]:
    tag = DOMAIN_TAGS[name]
    header = f"<|DOMAIN:{tag}|>\n"
    footer = "\n<|END|>\n"
    doc_bytes = (header + cleaned + footer).encode("utf-8")
    tag_bytes = len(header) + len(footer)
    return doc_bytes, tag_bytes


def open_stream(load_dataset, repo: str, subset, data_files, fallback_subset=None):
    if data_files is not None:
        try:
            return iter(load_dataset(repo, data_files=data_files, split="train", streaming=True))
        except Exception as exc:
            if fallback_subset is None:
                raise
            print(f"  data_files fallback for {repo} ({exc}) -> subset={fallback_subset}")
            return iter(load_dataset(repo, fallback_subset, split="train", streaming=True))
    return iter(load_dataset(repo, subset, split="train", streaming=True))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--per-domain-mb",
        type=float,
        default=200.0,
        help="MiB per domain (10 domains -> 2000 MiB / ~2.0 GiB default).",
    )
    ap.add_argument("--out", default="data_10domain_2g.txt")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    try:
        from datasets import load_dataset
    except ImportError:
        print("Install datasets first: .\\.venv\\Scripts\\pip install datasets", file=sys.stderr)
        sys.exit(1)

    target_per_domain = int(args.per_domain_mb * 1024 * 1024)
    specs = [
        ("simplestories",    "SimpleStories/SimpleStories",   None,            None, None),
        ("wikipedia_en",     "wikimedia/wikipedia",           "20231101.en",   None, None),
        ("fineweb_edu",      "HuggingFaceFW/fineweb-edu",     "sample-10BT",   None, None),
        ("cosmopedia",       "HuggingFaceTB/cosmopedia-100k", None,            None, None),
        ("codeparrot",       "codeparrot/codeparrot-clean",   None,            None, None),
        (
            "physics_papers",
            "ragarwal/arxiv-markdown",
            None,
            [
                "physics/2026/*.parquet", "physics/2025/*.parquet",
                "quant-ph/2026/*.parquet", "quant-ph/2025/*.parquet",
                "physics/2024/*.parquet", "quant-ph/2024/*.parquet",
            ],
            "physics",
        ),
        (
            "ml_papers_latest",
            "ragarwal/arxiv-markdown",
            None,
            ["cs/2026/*.parquet", "cs/2025/*.parquet"],
            "cs",
        ),
        (
            "ml_theory_papers",
            "ragarwal/arxiv-markdown",
            None,
            ["cs/2024/*.parquet", "stat/2025/*.parquet", "stat/2024/*.parquet", "cs/2023/*.parquet"],
            "stat",
        ),
        ("finemath",         "HuggingFaceTB/finemath",        "finemath-4plus", None, None),
        ("smoltalk",         "HuggingFaceTB/smoltalk",        "all",            None, None),
    ]

    arxiv_domains = {"physics_papers", "ml_papers_latest", "ml_theory_papers"}
    seen_arxiv_ids: set[str] = set()
    dup_arxiv_skipped = 0

    streams = {}
    written_per = {}
    tag_bytes_per = {}
    docs_per = {}
    for name, repo, subset, data_files, fb in specs:
        print(f"Opening stream: {name:17s} <- {repo} ({subset or data_files})")
        streams[name] = open_stream(load_dataset, repo, subset, data_files, fb)
        written_per[name] = 0
        tag_bytes_per[name] = 0
        docs_per[name] = 0

    out_dir = os.path.dirname(os.path.abspath(args.out))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    rng = random.Random(args.seed)
    buffer: list[bytes] = []
    total_written = 0
    total_tag_bytes = 0
    total_target = target_per_domain * len(specs)

    with open(args.out, "wb") as f:
        active = [s[0] for s in specs]
        while active:
            next_active = []
            for name in active:
                if written_per[name] >= target_per_domain:
                    continue
                it = streams[name]
                doc_bytes = None
                doc_tag_bytes = 0
                for row in it:
                    if name in arxiv_domains:
                        aid = str(row.get("arxiv_id", "")).strip()
                        if aid and aid in seen_arxiv_ids:
                            dup_arxiv_skipped += 1
                            continue
                    cleaned = format_row(name, row)
                    if cleaned:
                        if name in arxiv_domains:
                            aid = str(row.get("arxiv_id", "")).strip()
                            if aid:
                                seen_arxiv_ids.add(aid)
                        doc_bytes, doc_tag_bytes = wrap_doc(name, cleaned)
                        break
                if doc_bytes is None:
                    print(
                        f"\nWARNING: stream ended early for {name} at "
                        f"{written_per[name] / (1024**2):.1f} / {args.per_domain_mb:.1f} MiB"
                    )
                    continue
                written_per[name] += len(doc_bytes)
                tag_bytes_per[name] += doc_tag_bytes
                docs_per[name] += 1
                total_written += len(doc_bytes)
                total_tag_bytes += doc_tag_bytes
                buffer.append(doc_bytes)
                if written_per[name] < target_per_domain:
                    next_active.append(name)

            if len(buffer) >= 400:
                rng.shuffle(buffer)
                f.writelines(buffer)
                buffer.clear()
                print(
                    f"  total {total_written / (1024**2):6.1f} / {total_target / (1024**2):.0f} MiB | "
                    + " ".join(f"{DOMAIN_TAGS[s[0]][:4]}={written_per[s[0]]/(1024**2):.0f}M" for s in specs),
                    end="\r",
                )
            active = next_active

        if buffer:
            rng.shuffle(buffer)
            f.writelines(buffer)

    tag_pct = 100.0 * total_tag_bytes / max(1, total_written)
    print(f"\nDone: {args.out} ({total_written / (1024**2):.2f} MiB total | tags {tag_pct:.2f}% | arXiv dups skipped {dup_arxiv_skipped:,})")
    short = []
    for name, *_ in specs:
        mb = written_per[name] / (1024**2)
        dpct = 100.0 * tag_bytes_per[name] / max(1, written_per[name])
        print(f"  {name:18s} [{DOMAIN_TAGS[name]:9s}]: {mb:6.2f} MiB | {docs_per[name]:6,} docs | tags {dpct:.2f}%")
        if written_per[name] < target_per_domain:
            short.append(name)
    if short:
        print(f"WARNING: domains below target ({args.per_domain_mb:.0f} MiB): {', '.join(short)}")


if __name__ == "__main__":
    main()