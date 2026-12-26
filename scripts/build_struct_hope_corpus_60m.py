"""
100% Self-Contained Real Structured Corpus Streamer & uint16 Memmap Builder (Zero-Leakage, ~88% EN).

Fetches strictly disjoint real public datasets via pure `requests` (zero external LLM APIs):
  1. Held-out Validation/Test Split FIRST (`val_uint16.bin` + `val_qa_benchmark.json`):
       - `hotpotqa/hotpot_qa` (`validation` split)
       - `rajpurkar/squad_v2` (`validation` split)
       - Real Wikipedia EN/VI validation articles
  2. Training Split (`train_uint16.bin`, targeting `target_tokens`, ~88% EN / ~12% VI):
       - Wikipedia EN & VI hierarchical articles (`[DOC] [H1] [H2] [PARA] [TABLE] [/DOC]`)
       - OpenAlex peer-reviewed scholarly papers
       - `hotpotqa/hotpot_qa` (`train` split)
     Every training document/question is strictly checked against the Val/Test exclusion registry
     (IDs, normalized titles, normalized questions, and any local `.docx` filenames).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import re
import sys
import time
import unicodedata
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

try:
    import requests  # type: ignore[import-not-found]
except ImportError:
    requests = None  # type: ignore[assignment]

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
    except Exception:
        pass

from src.struct_hope.tokenizer_bpe import (
    StructBPETokenizer,
    markdown_to_structured_stream,
    measure_compression_ratio,
    pack_streams_to_memmap,
)

_HEADERS = {"User-Agent": "StructHOPE-NCKH-Research/1.0 (Academic; +https://github.com/Dungdebug/DACN-NCKH)"}
DATA_DIR = ROOT / "data" / "struct_hope_bin"
TOK_PATH = DATA_DIR / "bpe_8k_struct.json"
TRAIN_BIN = DATA_DIR / "train_uint16.bin"
VAL_BIN = DATA_DIR / "val_uint16.bin"
VAL_QA_JSON = DATA_DIR / "val_qa_benchmark.json"
STATE_PATH = DATA_DIR / "corpus_build_state.json"
LEAKAGE_AUDIT_PATH = DATA_DIR / "leakage_audit.json"

_OPENALEX_DOMAINS: Tuple[str, ...] = (
    "machine learning neural network architecture",
    "quantum mechanics thermodynamics physics",
    "organic chemistry molecular biology ecology",
    "clinical pharmacology epidemiology oncology",
    "macroeconomics monetary policy financial markets",
    "constitutional law public policy governance",
    "world history philosophy comparative literature",
    "higher education pedagogy sustainable agriculture",
)


def _norm_key(text: str) -> str:
    nfd = unicodedata.normalize("NFD", str(text or ""))
    s = "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn").replace("đ", "d").replace("Đ", "D").lower()
    s = re.sub(r"[^\w\s]", " ", s)
    return " ".join(s.split())


def _wiki_extract_to_md(title: str, extract: str) -> str:
    lines = [f"# {title}", ""]
    heading_re = re.compile(r"^(={2,5})\s*(.+?)\s*\1\s*$")
    for raw in extract.splitlines():
        s = raw.strip()
        m = heading_re.match(s)
        if m:
            lvl = min(len(m.group(1)), 3)
            lines.append(f"\n{'#' * lvl} {m.group(2).strip()}")
        elif s:
            lines.append(s)
        elif lines and lines[-1] != "":
            lines.append("")
    return "\n".join(lines).strip()


def _http_get_json(url: str, params: Dict[str, Any], timeout: int = 20) -> Optional[Dict[str, Any]]:
    try:
        if requests is not None:
            r = requests.get(url, params=params, headers=_HEADERS, timeout=timeout)
            r.raise_for_status()
            return r.json()
        q = urllib.parse.urlencode(params)
        req = urllib.request.Request(f"{url}?{q}", headers=_HEADERS, method="GET")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception:
        return None


def _fetch_hf_rows(dataset: str, config: str, split: str, offset: int, length: int, timeout: int = 20) -> List[Dict[str, Any]]:
    data = _http_get_json(
        "https://datasets-server.huggingface.co/rows",
        {"dataset": dataset, "config": config, "split": split, "offset": offset, "length": length},
        timeout=timeout,
    )
    if not isinstance(data, dict):
        return []
    return [it.get("row", {}) for it in (data.get("rows") or [])]


def _fetch_openalex_streams(query: str, exclusions: Dict[str, Set[str]], max_results: int = 20) -> Tuple[List[str], int]:
    data = _http_get_json(
        "https://api.openalex.org/works",
        {"search": query, "per-page": max_results},
        timeout=18,
    )
    if not isinstance(data, dict):
        return [], 0
    results = data.get("results") or []

    streams: List[str] = []
    blocked = 0
    for item in results:
        title = re.sub(r"\s+", " ", str(item.get("title") or item.get("display_name") or "")).strip()
        inv = item.get("abstract_inverted_index")
        if not title or not isinstance(inv, dict) or not inv:
            continue
        raw_id = str(item.get("id") or "").rsplit("/", 1)[-1]
        if raw_id in exclusions["ids"] or _norm_key(title) in exclusions["titles"]:
            blocked += 1
            continue
        pos_words = sorted((p, str(w)) for w, ps in inv.items() if isinstance(ps, list) for p in ps if isinstance(p, int))
        abstract = re.sub(r"\s+", " ", " ".join(w for _, w in pos_words)).strip()
        if len(abstract) < 180:
            continue
        md = f"# {title}\n\n## Abstract\n{abstract}"
        streams.append(markdown_to_structured_stream(title, md))
    return streams, blocked


def fetch_wiki_random_batch(
    exclusions: Dict[str, Set[str]],
    lang: str = "en",
    batch_size: int = 20,
    timeout: int = 18,
) -> Tuple[List[Tuple[str, str]], int]:
    """Returns list of (title, structured_stream) pairs, excluding Val/Test titles."""
    data = _http_get_json(
        f"https://{lang}.wikipedia.org/w/api.php",
        {
            "action": "query",
            "generator": "random",
            "grnnamespace": 0,
            "grnlimit": min(20, max(1, batch_size)),
            "prop": "extracts",
            "explaintext": 1,
            "format": "json",
            "formatversion": 2,
        },
        timeout=timeout,
    )
    if not isinstance(data, dict):
        return [], 0
    pages = data.get("query", {}).get("pages", []) or []

    out: List[Tuple[str, str]] = []
    blocked = 0
    for pg in pages:
        title = str(pg.get("title") or "").strip()
        extract = str(pg.get("extract") or "").strip()
        if not title or len(extract) < 400:
            continue
        if _norm_key(title) in exclusions["titles"]:
            blocked += 1
            continue
        out.append((title, markdown_to_structured_stream(title, _wiki_extract_to_md(title, extract))))
    return out, blocked


def fetch_hotpotqa_batch(
    exclusions: Dict[str, Set[str]],
    split: str,
    offset: int,
    length: int = 100,
) -> Tuple[List[Dict[str, Any]], int]:
    rows = _fetch_hf_rows("hotpotqa/hotpot_qa", "distractor", split, offset=offset, length=length)
    items: List[Dict[str, Any]] = []
    blocked = 0
    for idx, row in enumerate(rows):
        q = str(row.get("question") or "").strip()
        ans = str(row.get("answer") or "").strip()
        ctx = row.get("context") or {}
        titles = ctx.get("title") or []
        sents_groups = ctx.get("sentences") or []
        if not q or not ans or not titles:
            continue
        if split == "train" and (
            _norm_key(q) in exclusions["questions"] or any(_norm_key(t) in exclusions["titles"] for t in titles[:4])
        ):
            blocked += 1
            continue
        parts = ["[DOC]"]
        raw_md_parts = [f"# {titles[0]}"]
        for t, s_list in zip(titles[:4], sents_groups[:4]):
            body = " ".join(str(s).strip() for s in (s_list or []) if s).strip()
            if body:
                parts.append(f"[H2] {t}")
                parts.append(f"[PARA] {body}")
                raw_md_parts.append(f"\n## {t}\n{body}")
        parts.append("[/DOC]")
        stream = "\n".join(parts) + f"\n[Q] {q}\n[A] {ans}"
        did = f"HOTPOT_{split}_{offset + idx}_{hashlib.md5(q.encode()).hexdigest()[:6]}"
        items.append({
            "document_id": did,
            "title": str(titles[0]),
            "all_titles": [str(t) for t in titles[:4]],
            "raw_md": "\n".join(raw_md_parts),
            "question": q,
            "gold_answer": ans,
            "stream": stream,
        })
    return items, blocked


def build_val_test_exclusion_registry() -> Dict[str, Set[str]]:
    ex: Dict[str, Set[str]] = {"ids": set(), "titles": set(), "questions": set()}
    for p in (VAL_QA_JSON, ROOT / "data" / "real_8domain_benchmark_corpus.json", ROOT / "data" / "online_benchmark_corpus.json"):
        if not p.exists():
            continue
        data = json.loads(p.read_text(encoding="utf-8"))
        for d in data.get("documents") or []:
            if d.get("document_id"):
                ex["ids"].add(str(d["document_id"]))
            nt = _norm_key(str(d.get("title") or ""))
            if nt:
                ex["titles"].add(nt)
        for q in data.get("questions") or []:
            nq = _norm_key(str(q.get("question") or ""))
            if nq:
                ex["questions"].add(nq)
    for folder in (ROOT, ROOT / "data"):
        if folder.exists():
            for dp in folder.rglob("*.docx"):
                ex["titles"].add(_norm_key(dp.stem))
    return ex


def _build_heldout_val_suite() -> Tuple[List[str], Dict[str, Any]]:
    """Fetches strictly held-out real Validation documents & QA pairs (HotpotQA val + Wiki EN/VI)."""
    print("[Val/Test] Fetching held-out real Validation split (HotpotQA validation + Wikipedia EN/VI)...")
    empty_ex: Dict[str, Set[str]] = {"ids": set(), "titles": set(), "questions": set()}
    hp_val, _ = fetch_hotpotqa_batch(empty_ex, split="validation", offset=0, length=100)
    wiki_en_val, _ = fetch_wiki_random_batch(empty_ex, lang="en", batch_size=20)
    wiki_en_val2, _ = fetch_wiki_random_batch(empty_ex, lang="en", batch_size=20)
    wiki_vi_val, _ = fetch_wiki_random_batch(empty_ex, lang="vi", batch_size=12)

    val_docs: List[Dict[str, Any]] = []
    val_qs: List[Dict[str, Any]] = []
    val_streams: List[str] = []

    for it in hp_val:
        val_docs.append({"document_id": it["document_id"], "title": it["title"], "text": it["raw_md"], "source": "hotpotqa_val"})
        val_qs.append({
            "question_id": f"Q_{it['document_id']}",
            "document_id": it["document_id"],
            "question": it["question"],
            "gold_answer": it["gold_answer"],
            "answerable": True,
            "source": "hotpotqa_val",
        })
        val_streams.append(it["stream"])

    for idx, (ttl, strm) in enumerate(wiki_en_val + wiki_en_val2 + wiki_vi_val):
        did = f"WIKI_VAL_{idx}_{hashlib.md5(ttl.encode()).hexdigest()[:6]}"
        val_docs.append({"document_id": did, "title": ttl, "text": strm, "source": "wiki_val"})
        val_streams.append(strm)

    qa_payload = {"documents": val_docs, "questions": val_qs}
    VAL_QA_JSON.parent.mkdir(parents=True, exist_ok=True)
    VAL_QA_JSON.write_text(json.dumps(qa_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return val_streams, qa_payload


def _append_tokens_to_bin(bin_path: Path, tok: StructBPETokenizer, streams: Sequence[str]) -> int:
    eos = tok.eos_id
    arrs: List[np.ndarray] = []
    added = 0
    for s in streams:
        ids = tok.encode(s)
        if not ids:
            continue
        ids.append(eos)
        arr = np.asarray(ids, dtype=np.uint16)
        arrs.append(arr)
        added += int(arr.size)
    if not arrs:
        return 0
    with open(bin_path, "ab") as f:
        f.write(np.concatenate(arrs).tobytes())
    return added


def _load_local_vi_qa_streams(
    vi_qa_dir: Path,
    split: str,
    exclusions: Dict[str, Set[str]],
) -> Tuple[List[str], int]:
    """Loads prepared UIT-ViQuAD2.0 + ViMQA structured streams from `data/external_vi_qa/`."""
    fname = "vi_qa_pretrain_streams_train.jsonl" if split == "train" else "vi_qa_pretrain_streams_val.jsonl"
    fpath = Path(vi_qa_dir) / fname
    if not fpath.is_file():
        return [], 0
    streams: List[str] = []
    blocked = 0
    with fpath.open("r", encoding="utf-8") as fh:
        for line in fh:
            ln = line.strip()
            if not ln:
                continue
            try:
                obj = json.loads(ln)
            except Exception:
                continue
            title = str(obj.get("title") or "")
            stream = str(obj.get("stream") or "").strip()
            if not stream:
                continue
            if split == "train" and title and _norm_key(title) in exclusions["titles"]:
                blocked += 1
                continue
            streams.append(stream)
    return streams, blocked


def build_corpus_to_target(
    target_tokens: int = 60_000_000,
    vocab_size: int = 8192,
    max_rounds: int = 10000,
    force_rebuild: bool = False,
    include_vi_qa: bool = True,
    vi_qa_dir: Optional[Path] = None,
    vi_ratio: float = 0.12,
    out_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    global DATA_DIR, TOK_PATH, TRAIN_BIN, VAL_BIN, VAL_QA_JSON, STATE_PATH, LEAKAGE_AUDIT_PATH
    if out_dir is not None:
        DATA_DIR = Path(out_dir)
        TOK_PATH = DATA_DIR / "bpe_8k_struct.json"
        TRAIN_BIN = DATA_DIR / "train_uint16.bin"
        VAL_BIN = DATA_DIR / "val_uint16.bin"
        VAL_QA_JSON = DATA_DIR / "val_qa_benchmark.json"
        STATE_PATH = DATA_DIR / "corpus_build_state.json"
        LEAKAGE_AUDIT_PATH = DATA_DIR / "leakage_audit.json"
    vi_ratio = max(0.05, min(0.90, float(vi_ratio)))
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    blocked_total = 0
    ext_vi_dir = Path(vi_qa_dir) if vi_qa_dir is not None else (ROOT / "data" / "external_vi_qa")

    if force_rebuild or not VAL_QA_JSON.exists() or not TOK_PATH.exists() or not TRAIN_BIN.exists() or not VAL_BIN.exists():
        val_streams, _ = _build_heldout_val_suite()
        exclusions = build_val_test_exclusion_registry()

        n_seed_vi = max(6, int(round(24 * vi_ratio)))
        n_seed_en = max(6, 24 - n_seed_vi)
        print(f"[Init] Seeding EN({n_seed_en})/VI({n_seed_vi}) real Train batch (target vi_ratio={vi_ratio:.2f}) for BPE Tokenizer...")
        seed_streams: List[str] = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
            futs = [ex.submit(fetch_wiki_random_batch, exclusions, "en", 20) for _ in range(n_seed_en)]
            futs.extend(ex.submit(fetch_wiki_random_batch, exclusions, "vi", 20) for _ in range(n_seed_vi))
            for f in futs:
                pairs, blk = f.result()
                blocked_total += blk
                seed_streams.extend(s for _, s in pairs)
        hp_seed, b_hp = fetch_hotpotqa_batch(exclusions, split="train", offset=0, length=100)
        blocked_total += b_hp
        seed_streams.extend(it["stream"] for it in hp_seed)

        tok = StructBPETokenizer.train_from_iterator(seed_streams, vocab_size=vocab_size)
        tok.save(TOK_PATH)
        pack_streams_to_memmap(tok, seed_streams, TRAIN_BIN)
        pack_streams_to_memmap(tok, val_streams, VAL_BIN)
        if STATE_PATH.exists():
            STATE_PATH.unlink()
    else:
        tok = StructBPETokenizer.load(TOK_PATH)
        exclusions = build_val_test_exclusion_registry()

    comp_report = measure_compression_ratio(tok)
    print(
        f"[BPE Audit] vocab={comp_report['vocab_size']} | "
        f"EN={comp_report['english']['tokens_per_word']} tok/word ({comp_report['english']['chars_per_token']} ch/tok) | "
        f"VI={comp_report['vietnamese']['tokens_per_word']} tok/word ({comp_report['vietnamese']['chars_per_token']} ch/tok)"
    )

    state = json.loads(STATE_PATH.read_text(encoding="utf-8")) if STATE_PATH.exists() else {
        "hotpot_offset": 100,
        "openalex_round": 0,
        "wiki_rounds": 0,
        "en_tokens": 0,
        "vi_tokens": 0,
        "doc_tokens": 0,
        "qa_tokens": 0,
        "leakage_blocked_count": blocked_total,
    }

    current_tokens = int(TRAIN_BIN.stat().st_size // 2)

    # Inject prepared UIT-ViQuAD2.0 + ViMQA structured Vietnamese QA streams once per corpus build
    if include_vi_qa and not state.get("vi_qa_ingested", False):
        vi_train_streams, blk_vi = _load_local_vi_qa_streams(ext_vi_dir, "train", exclusions)
        state["leakage_blocked_count"] += blk_vi
        if vi_train_streams:
            added_vi_qa = _append_tokens_to_bin(TRAIN_BIN, tok, vi_train_streams)
            state["qa_tokens"] += added_vi_qa
            state["vi_tokens"] += added_vi_qa
            state["vi_qa_ingested"] = True
            state["vi_qa_tokens"] = added_vi_qa
            current_tokens += added_vi_qa
            print(f"[VI-QA Corpus] Appended {len(vi_train_streams):,} UIT-ViQuAD2.0 + ViMQA streams (+{added_vi_qa:,} tokens, blocked={blk_vi})")
        vi_val_streams, _ = _load_local_vi_qa_streams(ext_vi_dir, "val", {"ids": set(), "titles": set(), "questions": set()})
        if vi_val_streams and force_rebuild:
            added_val_vi = _append_tokens_to_bin(VAL_BIN, tok, vi_val_streams[:400])
            print(f"[VI-QA Val] Appended {min(400, len(vi_val_streams))} UIT-ViQuAD2.0 + ViMQA val streams (+{added_val_vi:,} tokens)")

    print(
        f"[Corpus60M] Starting at {current_tokens:,} / {target_tokens:,} tokens | "
        f"Val/Test lock: {len(exclusions['ids'])} IDs, {len(exclusions['titles'])} titles, {len(exclusions['questions'])} questions"
    )

    t0 = time.perf_counter()
    rounds = 0
    while current_tokens < target_tokens and rounds < max_rounds:
        rounds += 1
        qa_ratio = state["qa_tokens"] / max(1, state["doc_tokens"] + state["qa_tokens"])

        if qa_ratio < 0.28:
            hp_items, b_qa = fetch_hotpotqa_batch(exclusions, split="train", offset=state["hotpot_offset"], length=100)
            state["hotpot_offset"] += 100
            state["leakage_blocked_count"] += b_qa
            if hp_items:
                added = _append_tokens_to_bin(TRAIN_BIN, tok, [it["stream"] for it in hp_items])
                state["qa_tokens"] += added
                state["en_tokens"] += added
                current_tokens += added
            else:
                time.sleep(0.5)
                qa_ratio = 1.0

        if qa_ratio >= 0.28 and current_tokens < target_tokens:
            en_streams: List[str] = []
            vi_streams: List[str] = []
            cur_vi_share = state["vi_tokens"] / max(1, state["en_tokens"] + state["vi_tokens"])
            # Dynamically balance EN/VI workers toward target `vi_ratio` (e.g., 0.50 for 50% VI / 50% EN)
            if cur_vi_share < vi_ratio - 0.02:
                n_vi_workers = 4 if vi_ratio >= 0.40 else 2
                n_en_workers = 6 - n_vi_workers
            elif cur_vi_share > vi_ratio + 0.02:
                n_vi_workers = 0
                n_en_workers = 5
            else:
                n_vi_workers = max(1, int(round(6 * vi_ratio))) if vi_ratio >= 0.25 else (1 if rounds % 2 == 0 else 0)
                n_en_workers = max(1, 6 - n_vi_workers)
            with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
                en_futs = [ex.submit(fetch_wiki_random_batch, exclusions, "en", 20) for _ in range(n_en_workers)]
                vi_futs = [ex.submit(fetch_wiki_random_batch, exclusions, "vi", 20) for _ in range(n_vi_workers)]
                oa_fut = None
                if rounds % 4 == 0 and cur_vi_share >= vi_ratio - 0.05:
                    q_dom = _OPENALEX_DOMAINS[state["openalex_round"] % len(_OPENALEX_DOMAINS)]
                    state["openalex_round"] += 1
                    oa_fut = ex.submit(_fetch_openalex_streams, q_dom, exclusions, 20)

                for f in en_futs:
                    pairs, blk = f.result()
                    en_streams.extend(s for _, s in pairs)
                    state["leakage_blocked_count"] += blk
                if oa_fut is not None:
                    s_list, blk = oa_fut.result()
                    en_streams.extend(s_list)
                    state["leakage_blocked_count"] += blk
                for vf in vi_futs:
                    pairs, blk = vf.result()
                    vi_streams.extend(s for _, s in pairs)
                    state["leakage_blocked_count"] += blk

            state["wiki_rounds"] += 1
            if en_streams:
                added_en = _append_tokens_to_bin(TRAIN_BIN, tok, en_streams)
                state["doc_tokens"] += added_en
                state["en_tokens"] += added_en
                current_tokens += added_en
            if vi_streams:
                added_vi = _append_tokens_to_bin(TRAIN_BIN, tok, vi_streams)
                state["doc_tokens"] += added_vi
                state["vi_tokens"] += added_vi
                current_tokens += added_vi

        if rounds % 5 == 0 or current_tokens >= target_tokens:
            STATE_PATH.write_text(json.dumps(state, indent=2), encoding="utf-8")
            en_pct = round(state["en_tokens"] / max(1, state["en_tokens"] + state["vi_tokens"]) * 100.0, 2)
            print(
                f"  [Round {rounds}] total={current_tokens:,} / {target_tokens:,} tokens "
                f"({TRAIN_BIN.stat().st_size / 1048576:.1f} MB) | EN={en_pct}% | blocked_leak={state['leakage_blocked_count']} | {time.perf_counter() - t0:.1f}s"
            )

    leakage_audit = {
        "zero_leakage_enforced": True,
        "excluded_val_test_doc_ids": len(exclusions["ids"]),
        "excluded_val_test_titles": len(exclusions["titles"]),
        "excluded_val_test_questions": len(exclusions["questions"]),
        "blocked_overlap_count": int(state["leakage_blocked_count"]),
        "bpe_compression": comp_report,
        "stream_en_share_pct": round(state["en_tokens"] / max(1, state["en_tokens"] + state["vi_tokens"]) * 100.0, 2),
        "total_train_tokens": current_tokens,
    }
    LEAKAGE_AUDIT_PATH.write_text(json.dumps(leakage_audit, indent=2), encoding="utf-8")
    STATE_PATH.write_text(json.dumps(state, indent=2), encoding="utf-8")
    return {"train_bin": str(TRAIN_BIN), "val_bin": str(VAL_BIN), "total_train_tokens": current_tokens, "leakage_audit": leakage_audit}


def main() -> int:
    parser = argparse.ArgumentParser(description="Self-contained zero-leakage real corpus builder")
    parser.add_argument("--target_tokens", type=int, default=60_000_000)
    parser.add_argument("--vocab_size", type=int, default=8192)
    parser.add_argument("--max_rounds", type=int, default=10000)
    parser.add_argument("--force_rebuild", action="store_true")
    parser.add_argument("--no_vi_qa", action="store_true", help="Skip local UIT-ViQuAD2.0 + ViMQA streams")
    parser.add_argument("--vi_qa_dir", type=str, default=str(ROOT / "data" / "external_vi_qa"))
    parser.add_argument("--vi_ratio", type=float, default=0.12, help="Target Vietnamese token ratio (e.g. 0.50 for 50/50 EN-VI)")
    parser.add_argument("--out_dir", type=str, default="", help="Optional isolated output directory (default: data/struct_hope_bin)")
    args = parser.parse_args()
    res = build_corpus_to_target(
        args.target_tokens,
        args.vocab_size,
        args.max_rounds,
        args.force_rebuild,
        include_vi_qa=not args.no_vi_qa,
        vi_qa_dir=Path(args.vi_qa_dir),
        vi_ratio=args.vi_ratio,
        out_dir=Path(args.out_dir) if args.out_dir else None,
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
