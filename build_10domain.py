import argparse
import random
import re
import sys


ML_CATS = {"cs.LG", "cs.AI", "cs.CL", "cs.CV", "cs.NE", "stat.ML", "stat.TH", "stat.ME"}


def clean_prose(text: str, max_len: int = 25000) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\u00a0", " ")
    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in text.split("\n")]
    text = "\n".join(lines).strip()
    text = re.sub(r"\n{3,}", "\n\n", text)
    if len(text) < 150 or len(text) > max_len:
        return ""
    ascii_chars = sum(1 for ch in text if 9 <= ord(ch) <= 126)
    if ascii_chars / max(1, len(text)) < 0.94:
        return ""
    return text


def clean_code_doc(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\u00a0", " ")
    lines = [ln.rstrip() for ln in text.split("\n")]
    text = "\n".join(lines).strip()
    text = re.sub(r"\n{3,}", "\n\n", text)
    if len(text) < 120 or len(text) > 20000:
        return ""
    ascii_chars = sum(1 for ch in text if 9 <= ord(ch) <= 126)
    if ascii_chars / max(1, len(text)) < 0.95:
        return ""
    return text


def clean_arxiv_paper(row: dict, ml_only: bool = False) -> str:
    if ml_only:
        cats = {c.strip() for c in str(row.get("categories", "")).replace(",", " ").replace(";", " ").split()}
        if not (cats & ML_CATS):
            return ""
    title = str(row.get("title", "")).strip()
    abstract = str(row.get("abstract", "")).strip()
    body = str(row.get("text", "")).strip()
    # Trim trailing bibliography/references section to maximize dense content
    body = re.split(r"\n(?:#{1,4}\s*|\*\*)?(?:references|bibliography)\b", body, maxsplit=1, flags=re.IGNORECASE)[0]
    if len(body) > 14000:
        body = body[:14000].rsplit("\n", 1)[0]
    parts = [p for p in (title, f"Abstract: {abstract}" if abstract else "", body) if p]
    return clean_prose("\n\n".join(parts), max_len=18000)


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
        return clean_code_doc(str(row.get("content", "")))
    if name == "physics_papers":
        return clean_arxiv_paper(row, ml_only=False)
    if name in ("ml_papers_latest", "ml_theory_papers"):
        return clean_arxiv_paper(row, ml_only=True)
    if name == "finemath":
        return clean_prose(str(row.get("text", "")))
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
        return clean_code_doc("\n\n".join(turns))
    return ""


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
        default=80.0,
        help="MB per domain (10 domains -> 800 MB default; use 100 for 1 GB).",
    )
    ap.add_argument("--out", default="data_10domain_800m.txt")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    try:
        from datasets import load_dataset
    except ImportError:
        print("Install datasets first: .\\.venv\\Scripts\\pip install datasets", file=sys.stderr)
        sys.exit(1)

    target_per_domain = int(args.per_domain_mb * 1024 * 1024)
    specs = [
        ("simplestories",   "SimpleStories/SimpleStories",    None,            None, None),
        ("wikipedia_en",    "wikimedia/wikipedia",            "20231101.en",   None, None),
        ("fineweb_edu",     "HuggingFaceFW/fineweb-edu",      "sample-10BT",   None, None),
        ("cosmopedia",      "HuggingFaceTB/cosmopedia-100k",  None,            None, None),
        ("codeparrot",      "codeparrot/codeparrot-clean",    None,            None, None),
        ("physics_papers",  "ragarwal/arxiv-markdown",        None,            ["physics/2026/*.parquet", "physics/2025/*.parquet", "quant-ph/2026/*.parquet", "quant-ph/2025/*.parquet"], "physics"),
        ("ml_papers_latest","ragarwal/arxiv-markdown",        None,            ["cs/2026/*.parquet", "cs/2025/*.parquet"], "cs"),
        ("ml_theory_papers","ragarwal/arxiv-markdown",        None,            ["cs/2024/*.parquet", "stat/2025/*.parquet", "stat/2024/*.parquet", "cs/2023/*.parquet"], "stat"),
        ("finemath",        "HuggingFaceTB/finemath",         "finemath-4plus",None, None),
        ("smoltalk",        "HuggingFaceTB/smoltalk",         "all",           None, None),
    ]

    streams = {}
    written_per = {}
    docs_per = {}
    for name, repo, subset, data_files, fb in specs:
        print(f"Opening stream: {name:17s} <- {repo} ({subset or data_files})")
        streams[name] = open_stream(load_dataset, repo, subset, data_files, fb)
        written_per[name] = 0
        docs_per[name] = 0

    rng = random.Random(args.seed)
    buffer = []
    total_written = 0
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
                for row in it:
                    cleaned = format_row(name, row)
                    if cleaned:
                        # Triple newline separates distinct documents from intra-doc paragraphs
                        doc_bytes = (cleaned + "\n\n\n").encode("utf-8")
                        break
                if doc_bytes is None:
                    print(f"\nStream ended early for {name} at {written_per[name] / (1024**2):.1f} MB")
                    continue
                written_per[name] += len(doc_bytes)
                docs_per[name] += 1
                total_written += len(doc_bytes)
                buffer.append(doc_bytes)
                if written_per[name] < target_per_domain:
                    next_active.append(name)

            if len(buffer) >= 400:
                rng.shuffle(buffer)
                f.writelines(buffer)
                buffer.clear()
                print(
                    f"  total {total_written / (1024**2):6.1f} / {total_target / (1024**2):.0f} MB | "
                    + " ".join(f"{s[0][:5]}={written_per[s[0]]/(1024**2):.0f}M" for s in specs),
                    end="\r",
                )
            active = next_active

        if buffer:
            rng.shuffle(buffer)
            f.writelines(buffer)

    print(f"\nDone: {args.out} ({total_written / (1024**2):.2f} MB total)")
    for name, *_ in specs:
        print(f"  {name:18s}: {written_per[name] / (1024**2):6.2f} MB | {docs_per[name]:,} docs")


if __name__ == "__main__":
    main()
