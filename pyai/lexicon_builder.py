"""Pure-stdlib SQLite + FTS5 compiler for full-scale English lexicon and WordNet packs.

Builds fast, disk-backed, read-only local packs (recommended inside gitignored
``local_packs/``) so PyAI can query 50k–155k+ words and synsets with minimal RAM
and zero Git repository bloat.

Supported inputs (no third-party dependencies):
- **POS + inflection lexicon**: TSV/CSV (``word,lemma,pos,features``), UniMorph
  TSV (``lemma\\tform\\tfeatures``), or JSONL objects.
- **WordNet semantic pack**: Official Princeton WordNet / Open English WordNet
  ``data.noun``, ``data.verb``, ``data.adj``, ``data.adv`` files (exact hex
  ``w_cnt``/``lex_id`` and decimal ``p_cnt`` parsing), or JSONL synsets.

CLI usage:
    python3 -m pyai.lexicon_builder lexicon --input unimorph_eng.tsv --out local_packs/english_lexicon.db
    python3 -m pyai.lexicon_builder wordnet --input /path/to/wordnet/dict --out local_packs/english_wordnet.db
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
from pathlib import Path
import sqlite3
from typing import Any, Iterator

from .packs import fts_available
from .spelling import build_sqlite_delete_index

_WN_POINTER_MAP: dict[str, str] = {
    "!": "antonym",
    "@": "hypernym",
    "@i": "instance_hypernym",
    "~": "hyponym",
    "~i": "instance_hyponym",
    "#m": "member_holonym",
    "#s": "substance_holonym",
    "#p": "part_holonym",
    "%m": "member_meronym",
    "%s": "substance_meronym",
    "%p": "part_meronym",
    "=": "attribute",
    "+": "derivation",
    ";c": "domain_topic",
    "-c": "domain_member_topic",
    ";r": "domain_region",
    "-r": "domain_member_region",
    ";u": "domain_usage",
    "-u": "domain_member_usage",
    "*": "entailment",
    ">": "cause",
    "^": "also_see",
    "$": "verb_group",
    "&": "similar",
    "<": "participle",
    "\\": "pertainym",
}

_WN_FILES: tuple[tuple[str, str], ...] = (
    ("data.noun", "n"),
    ("data.verb", "v"),
    ("data.adj", "a"),
    ("data.adv", "r"),
)

_POS_LABELS: dict[str, str] = {
    "n": "noun",
    "v": "verb",
    "a": "adjective",
    "s": "adjective",
    "r": "adverb",
    "N": "noun",
    "V": "verb",
    "ADJ": "adjective",
    "ADV": "adverb",
    "PROPN": "proper_noun",
    "PRON": "pronoun",
    "DET": "determiner",
    "ADP": "preposition",
    "CONJ": "conjunction",
    "CCONJ": "coordinating_conjunction",
    "SCONJ": "subordinating_conjunction",
    "AUX": "auxiliary_verb",
    "INTJ": "interjection",
}


def _open_text(path: Path):
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8", errors="replace")
    return path.open("r", encoding="utf-8", errors="replace")


def _normalize_pos_tag(raw_tag: str) -> str:
    cleaned = raw_tag.strip()
    if cleaned in _POS_LABELS:
        return _POS_LABELS[cleaned]
    low = cleaned.lower()
    return _POS_LABELS.get(low, low)


def _iter_lexicon_rows(input_path: Path, fmt: str) -> Iterator[tuple[str, str, str, str]]:
    """Yield normalized ``(word, lemma, pos, features)`` tuples."""
    resolved_fmt = fmt
    if resolved_fmt == "auto":
        name = input_path.name.lower()
        if name.endswith(".jsonl") or name.endswith(".jsonl.gz"):
            resolved_fmt = "jsonl"
        elif name.endswith(".json") or name.endswith(".json.gz"):
            resolved_fmt = "json"
        elif "unimorph" in name:
            resolved_fmt = "unimorph"
        elif name.endswith(".csv") or name.endswith(".csv.gz"):
            resolved_fmt = "csv"
        else:
            resolved_fmt = "tsv"

    with _open_text(input_path) as fh:
        if resolved_fmt == "jsonl":
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                word = str(obj.get("word") or obj.get("form") or "").strip().lower()
                lemma = str(obj.get("lemma") or word).strip().lower()
                pos = _normalize_pos_tag(str(obj.get("pos", "unknown")))
                feats = obj.get("features", "")
                if isinstance(feats, (list, tuple)):
                    feats = ";".join(str(x) for x in feats)
                if word:
                    yield word, lemma, pos, str(feats).strip()
            return

        if resolved_fmt == "json":
            payload = json.load(fh)
            if isinstance(payload, dict) and "lemmas" in payload:
                for lemma, info in payload["lemmas"].items():
                    pos_list = info.get("pos", ["unknown"])
                    pos = ";".join(str(p) for p in pos_list)
                    yield lemma.lower(), lemma.lower(), pos, "base"
                    for form_key, form_val in info.get("forms", {}).items():
                        vals = form_val if isinstance(form_val, list) else [form_val]
                        for val in vals:
                            yield str(val).lower(), lemma.lower(), pos, str(form_key)
                return
            if isinstance(payload, list):
                for obj in payload:
                    word = str(obj.get("word") or obj.get("form") or "").strip().lower()
                    lemma = str(obj.get("lemma") or word).strip().lower()
                    pos = _normalize_pos_tag(str(obj.get("pos", "unknown")))
                    feats = str(obj.get("features", "")).strip()
                    if word:
                        yield word, lemma, pos, feats
                return
            raise ValueError("Unsupported JSON lexicon structure.")

        if resolved_fmt == "unimorph":
            for line in fh:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                parts = line.split("\t")
                if len(parts) < 3:
                    continue
                lemma, form, feats = parts[0].strip().lower(), parts[1].strip().lower(), parts[2].strip()
                pos_token = feats.split(";", 1)[0] if feats else "unknown"
                yield form, lemma, _normalize_pos_tag(pos_token), feats
            return

        delimiter = "," if resolved_fmt == "csv" else "\t"
        reader = csv.reader(fh, delimiter=delimiter)
        for idx, row in enumerate(reader):
            if not row or row[0].startswith("#"):
                continue
            if idx == 0 and row[0].strip().lower() in {"word", "form", "lemma"}:
                continue
            if len(row) < 3:
                continue
            word = row[0].strip().lower()
            lemma = row[1].strip().lower() or word
            pos = _normalize_pos_tag(row[2])
            feats = row[3].strip() if len(row) >= 4 else ""
            if word:
                yield word, lemma, pos, feats


def build_pos_lexicon_db(
    input_path: str | Path,
    out_db_path: str | Path,
    *,
    fmt: str = "auto",
    max_rows: int | None = None,
    build_deletes: bool = False,
    write_manifest: bool = True,
) -> dict[str, object]:
    """Stream a POS + inflection dataset into a normalized SQLite (+FTS5) pack DB."""
    src = Path(input_path).resolve()
    out = Path(out_db_path).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        out.unlink()

    use_fts = fts_available()
    spell_vocab: dict[str, int] = {}
    conn = sqlite3.connect(str(out))
    try:
        conn.execute("PRAGMA journal_mode = OFF")
        conn.execute("PRAGMA synchronous = OFF")
        conn.execute(
            "CREATE TABLE lexicon_entries ("
            "word TEXT NOT NULL, lemma TEXT NOT NULL, pos TEXT NOT NULL, features TEXT NOT NULL)"
        )
        conn.execute("CREATE INDEX idx_lex_word ON lexicon_entries(word)")
        conn.execute("CREATE INDEX idx_lex_lemma ON lexicon_entries(lemma)")
        if use_fts:
            conn.execute(
                "CREATE VIRTUAL TABLE pack_docs USING fts5("
                "doc_id UNINDEXED, category, title, body)"
            )

        batch_rows: list[tuple[str, str, str, str]] = []
        batch_docs: list[tuple[str, str, str, str]] = []
        total = 0
        for word, lemma, pos, feats in _iter_lexicon_rows(src, fmt):
            batch_rows.append((word, lemma, pos, feats))
            if build_deletes:
                spell_vocab[word] = spell_vocab.get(word, 0) + 1
                spell_vocab[lemma] = spell_vocab.get(lemma, 0) + 1
            if use_fts:
                batch_docs.append((f"lex:{total}", "lexicon", word, f"{lemma} {pos} {feats}"))
            total += 1
            if len(batch_rows) >= 2000:
                conn.executemany("INSERT INTO lexicon_entries VALUES (?, ?, ?, ?)", batch_rows)
                batch_rows.clear()
                if use_fts:
                    conn.executemany("INSERT INTO pack_docs VALUES (?, ?, ?, ?)", batch_docs)
                    batch_docs.clear()
            if max_rows is not None and total >= max_rows:
                break

        if batch_rows:
            conn.executemany("INSERT INTO lexicon_entries VALUES (?, ?, ?, ?)", batch_rows)
        if use_fts and batch_docs:
            conn.executemany("INSERT INTO pack_docs VALUES (?, ?, ?, ?)", batch_docs)
        spell_stats: dict[str, int] = {}
        if build_deletes:
            spell_stats = build_sqlite_delete_index(conn, spell_vocab)
        conn.commit()
    finally:
        conn.close()

    manifest_path: str | None = None
    if write_manifest:
        manifest = {
            "pack_id": "english_lexicon_local",
            "version": "1.0",
            "domain": "english_language",
            "schema_version": "1.0",
            "description": f"User-built disk-backed English POS and inflection lexicon ({total} rows).",
            "fts_db": out.name,
            "requires_network": False,
            "limitations": "Built from external user-supplied dataset; verify source license before redistribution.",
            "skills": [
                {
                    "name": "local_english_lexicon_index",
                    "description": "Disk-backed POS, lemma, and inflection lookup table.",
                    "origin": "domain_pack",
                    "domains": ["english", "linguistics"],
                    "confidence_basis": "exact_rule",
                    "deterministic": True,
                    "requires_network": False,
                }
            ],
            "commands": [],
            "checks": [],
            "data": {"row_count": total, "fts5": use_fts, "delete_index": build_deletes},
        }
        mp = out.with_suffix(".json")
        mp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        manifest_path = str(mp)

    return {
        "db_path": str(out),
        "manifest_path": manifest_path,
        "rows_indexed": total,
        "fts5": use_fts,
        "delete_index": build_deletes,
        "spell_words_indexed": spell_stats.get("words_indexed", 0),
        "size_bytes": out.stat().st_size,
    }


def _parse_wordnet_data_line(
    line: str,
    default_pos: str,
) -> tuple[str, str, list[str], str, list[str], list[tuple[str, str, str, int, int]]] | None:
    """Parse one Princeton WordNet / Open English WordNet ``data.*`` record.

    Returns ``(synset_id, pos, lemmas, gloss, examples, relations)`` where each
    relation is ``(rel_type, target_synset_id, target_pos, src_idx, dst_idx)``.
    """
    if not line or line.startswith("  ") or "|" not in line:
        return None
    head, gloss_raw = line.split("|", 1)
    parts = head.split()
    if len(parts) < 5:
        return None
    offset = parts[0]
    ss_type = parts[2]
    norm_pos = "a" if ss_type == "s" else ss_type
    if norm_pos not in ("n", "v", "a", "r"):
        norm_pos = default_pos
    synset_id = f"{norm_pos}:{offset}"

    w_cnt = int(parts[3], 16)
    cursor = 4
    lemmas: list[str] = []
    for _ in range(w_cnt):
        if cursor + 1 >= len(parts):
            break
        lemmas.append(parts[cursor].replace("_", " "))
        cursor += 2  # word + hex lex_id

    if cursor >= len(parts):
        return None
    p_cnt = int(parts[cursor], 10)
    cursor += 1
    relations: list[tuple[str, str, str, int, int]] = []
    for _ in range(p_cnt):
        if cursor + 3 >= len(parts):
            break
        symbol = parts[cursor]
        target_offset = parts[cursor + 1]
        target_pos = "a" if parts[cursor + 2] == "s" else parts[cursor + 2]
        src_dst = parts[cursor + 3]
        cursor += 4
        rel_type = _WN_POINTER_MAP.get(symbol, f"ptr:{symbol}")
        src_idx = int(src_dst[:2], 16) if len(src_dst) == 4 else 0
        dst_idx = int(src_dst[2:], 16) if len(src_dst) == 4 else 0
        relations.append((rel_type, f"{target_pos}:{target_offset}", target_pos, src_idx, dst_idx))

    segments = [seg.strip() for seg in gloss_raw.strip().split(";") if seg.strip()]
    examples: list[str] = []
    gloss_parts: list[str] = []
    for seg in segments:
        if seg.startswith('"') and seg.endswith('"'):
            examples.append(seg.strip('"'))
        else:
            gloss_parts.append(seg)
    gloss = "; ".join(gloss_parts) if gloss_parts else gloss_raw.strip()
    return synset_id, norm_pos, lemmas, gloss, examples, relations


def _iter_wordnet_records(input_path: Path) -> Iterator[tuple[str, str, list[str], str, list[str], list[tuple[str, str, str, int, int]]]]:
    """Yield synset records from a WordNet dict directory or JSONL dump."""
    if input_path.is_dir():
        for filename, default_pos in _WN_FILES:
            data_file = input_path / filename
            if not data_file.exists():
                gz_file = input_path / f"{filename}.gz"
                if gz_file.exists():
                    data_file = gz_file
                else:
                    continue
            with _open_text(data_file) as fh:
                for line in fh:
                    parsed = _parse_wordnet_data_line(line, default_pos)
                    if parsed is not None:
                        yield parsed
        return

    if input_path.name.lower().endswith((".jsonl", ".jsonl.gz")):
        with _open_text(input_path) as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                sid = str(obj["id"])
                pos = str(obj.get("pos", "n"))
                lemmas = [str(x) for x in obj.get("lemmas", [])]
                gloss = str(obj.get("gloss", ""))
                examples = [str(x) for x in obj.get("examples", [])]
                rels: list[tuple[str, str, str, int, int]] = []
                for rel_type, targets in (obj.get("relations") or {}).items():
                    for tgt in targets:
                        tgt_pos = str(tgt).split(":", 1)[0] if ":" in str(tgt) else pos
                        rels.append((str(rel_type), str(tgt), tgt_pos, 0, 0))
                yield sid, pos, lemmas, gloss, examples, rels
        return

    # Single WordNet data.* file
    default_pos = "n"
    for suffix, pos in ((".verb", "v"), (".adj", "a"), (".adv", "r")):
        if suffix in input_path.name.lower():
            default_pos = pos
    with _open_text(input_path) as fh:
        for line in fh:
            parsed = _parse_wordnet_data_line(line, default_pos)
            if parsed is not None:
                yield parsed


def build_wordnet_db(
    input_path: str | Path,
    out_db_path: str | Path,
    *,
    max_synsets: int | None = None,
    write_manifest: bool = True,
) -> dict[str, object]:
    """Compile Princeton WordNet / Open English WordNet files into SQLite (+FTS5)."""
    src = Path(input_path).resolve()
    out = Path(out_db_path).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        out.unlink()

    use_fts = fts_available()
    conn = sqlite3.connect(str(out))
    synset_count = 0
    lemma_count = 0
    rel_count = 0
    try:
        conn.execute("PRAGMA journal_mode = OFF")
        conn.execute("PRAGMA synchronous = OFF")
        conn.execute(
            "CREATE TABLE synsets ("
            "synset_id TEXT PRIMARY KEY, pos TEXT NOT NULL, gloss TEXT NOT NULL, examples_json TEXT NOT NULL)"
        )
        conn.execute(
            "CREATE TABLE lemmas ("
            "lemma_lower TEXT NOT NULL, lemma TEXT NOT NULL, synset_id TEXT NOT NULL, pos TEXT NOT NULL)"
        )
        conn.execute(
            "CREATE TABLE relations ("
            "src_id TEXT NOT NULL, rel_type TEXT NOT NULL, dst_id TEXT NOT NULL, "
            "src_word_idx INTEGER NOT NULL, dst_word_idx INTEGER NOT NULL)"
        )
        conn.execute("CREATE INDEX idx_wn_lemma ON lemmas(lemma_lower)")
        conn.execute("CREATE INDEX idx_wn_rel_src ON relations(src_id, rel_type)")
        conn.execute("CREATE INDEX idx_wn_rel_dst ON relations(dst_id, rel_type)")
        if use_fts:
            conn.execute(
                "CREATE VIRTUAL TABLE pack_docs USING fts5("
                "doc_id UNINDEXED, category, title, body)"
            )

        b_syn: list[tuple[str, str, str, str]] = []
        b_lem: list[tuple[str, str, str, str]] = []
        b_rel: list[tuple[str, str, str, int, int]] = []
        b_doc: list[tuple[str, str, str, str]] = []

        for sid, pos, lemmas, gloss, examples, rels in _iter_wordnet_records(src):
            b_syn.append((sid, pos, gloss, json.dumps(examples, ensure_ascii=False)))
            for lemma in lemmas:
                b_lem.append((lemma.lower(), lemma, sid, pos))
                lemma_count += 1
            for rel_type, dst_id, _dst_pos, s_idx, d_idx in rels:
                b_rel.append((sid, rel_type, dst_id, s_idx, d_idx))
                rel_count += 1
            if use_fts:
                b_doc.append((sid, f"synset:{pos}", ", ".join(lemmas), f"{gloss} {' '.join(examples)}"))
            synset_count += 1

            if len(b_syn) >= 2000:
                conn.executemany("INSERT OR IGNORE INTO synsets VALUES (?, ?, ?, ?)", b_syn)
                conn.executemany("INSERT INTO lemmas VALUES (?, ?, ?, ?)", b_lem)
                conn.executemany("INSERT INTO relations VALUES (?, ?, ?, ?, ?)", b_rel)
                if use_fts:
                    conn.executemany("INSERT INTO pack_docs VALUES (?, ?, ?, ?)", b_doc)
                b_syn.clear()
                b_lem.clear()
                b_rel.clear()
                b_doc.clear()
            if max_synsets is not None and synset_count >= max_synsets:
                break

        if b_syn:
            conn.executemany("INSERT OR IGNORE INTO synsets VALUES (?, ?, ?, ?)", b_syn)
            conn.executemany("INSERT INTO lemmas VALUES (?, ?, ?, ?)", b_lem)
            conn.executemany("INSERT INTO relations VALUES (?, ?, ?, ?, ?)", b_rel)
            if use_fts:
                conn.executemany("INSERT INTO pack_docs VALUES (?, ?, ?, ?)", b_doc)
        conn.commit()
    finally:
        conn.close()

    manifest_path: str | None = None
    if write_manifest:
        manifest = {
            "pack_id": "english_wordnet_local",
            "version": "1.0",
            "domain": "english_language",
            "schema_version": "1.0",
            "description": f"User-built disk-backed WordNet semantic pack ({synset_count} synsets, {lemma_count} lemmas).",
            "fts_db": out.name,
            "requires_network": False,
            "limitations": "Built from external user-supplied WordNet data; keep local_packs/ out of Git and respect dataset license.",
            "skills": [
                {
                    "name": "local_english_wordnet_index",
                    "description": "Disk-backed synset, gloss, and hypernym/antonym/meronym semantic graph.",
                    "origin": "domain_pack",
                    "domains": ["english", "linguistics", "semantics"],
                    "confidence_basis": "exact_rule",
                    "deterministic": True,
                    "requires_network": False,
                }
            ],
            "commands": [],
            "checks": [],
            "data": {"synset_count": synset_count, "lemma_count": lemma_count, "relation_count": rel_count, "fts5": use_fts},
        }
        mp = out.with_suffix(".json")
        mp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        manifest_path = str(mp)

    return {
        "db_path": str(out),
        "manifest_path": manifest_path,
        "synsets_indexed": synset_count,
        "lemmas_indexed": lemma_count,
        "relations_indexed": rel_count,
        "fts5": use_fts,
        "size_bytes": out.stat().st_size,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compile full-scale local English lexicon or WordNet SQLite FTS5 packs.")
    sub = parser.add_subparsers(dest="kind", required=True)

    lex = sub.add_parser("lexicon", help="Build SQLite+FTS5 POS & inflection lexicon from TSV/CSV/UniMorph/JSONL.")
    lex.add_argument("--input", required=True, help="Path to source file (.tsv, .csv, .jsonl, .json, optionally .gz).")
    lex.add_argument("--out", default="local_packs/english_lexicon.db", help="Output SQLite DB path.")
    lex.add_argument("--format", choices=("auto", "tsv", "csv", "unimorph", "jsonl", "json"), default="auto")
    lex.add_argument("--max-rows", type=int, default=None)
    lex.add_argument("--build-deletes", action="store_true", help="Also build portable SQLite SymSpell delete index tables.")

    wn = sub.add_parser("wordnet", help="Build SQLite+FTS5 WordNet pack from dict dir (data.*) or JSONL.")
    wn.add_argument("--input", required=True, help="Path to WordNet dict directory, data.* file, or JSONL.")
    wn.add_argument("--out", default="local_packs/english_wordnet.db", help="Output SQLite DB path.")
    wn.add_argument("--max-synsets", type=int, default=None)

    args = parser.parse_args(argv)
    if args.kind == "lexicon":
        stats = build_pos_lexicon_db(
            args.input,
            args.out,
            fmt=args.format,
            max_rows=args.max_rows,
            build_deletes=args.build_deletes,
        )
    else:
        stats = build_wordnet_db(args.input, args.out, max_synsets=args.max_synsets)
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
