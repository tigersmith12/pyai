"""Compact WordNet-style semantic pack with optional full-scale local DB upgrade.

Ships ~57 curated synsets across everyday, language, logic, math, science,
coding, writing, and music concepts, with explicit glosses, examples, and
bidirectional relation traversal (``hypernym``, ``hyponym``, ``antonym``,
``meronym``, ``holonym``, ``similar``, ``domain_topic``).

When a user builds ``local_packs/english_wordnet.db`` from Open English WordNet
or Princeton WordNet via ``python3 -m pyai.lexicon_builder wordnet``, lookups,
relations, lowest-common-hypernym paths, and FTS5 search automatically run
read-only against the full ~117k-synset disk database with near-zero RAM.

Pure Python standard library only; zero neural dependencies.
"""

from __future__ import annotations

from collections import deque
import json
from pathlib import Path
import re
import sqlite3
from typing import Any

from .packs import (
    DomainPack,
    build_fts_index,
    fts_available,
    load_json_pack,
    open_readonly_sqlite,
    search_fts_index,
)

_DATA_PATH = Path(__file__).resolve().parent / "data" / "english_wordnet.json"
_DEFAULT_LOCAL_DB = Path("local_packs") / "english_wordnet.db"
_INVERSE_REL: dict[str, str] = {
    "hypernym": "hyponym",
    "hyponym": "hypernym",
    "meronym": "holonym",
    "holonym": "meronym",
    "part_meronym": "part_holonym",
    "part_holonym": "part_meronym",
    "member_meronym": "member_holonym",
    "member_holonym": "member_meronym",
    "substance_meronym": "substance_holonym",
    "substance_holonym": "substance_meronym",
}


def _local_db_path(data: dict[str, Any]) -> Path | None:
    override = data.get("local_db_path")
    candidate = Path(str(override)) if override else _DEFAULT_LOCAL_DB
    return candidate if candidate.exists() else None


def _starter_index(
    data: dict[str, Any],
) -> tuple[dict[str, dict[str, Any]], dict[str, list[str]], dict[str, dict[str, list[str]]]]:
    by_id: dict[str, dict[str, Any]] = {}
    by_lemma: dict[str, list[str]] = {}
    adj: dict[str, dict[str, list[str]]] = {}
    for syn in data.get("synsets", []):
        sid = str(syn["id"])
        by_id[sid] = syn
        adj.setdefault(sid, {})
        for lemma in syn.get("lemmas", []):
            key = str(lemma).strip().lower()
            by_lemma.setdefault(key, []).append(sid)
    for sid, syn in by_id.items():
        for rel_type, targets in (syn.get("relations") or {}).items():
            for tgt in targets:
                tgt_s = str(tgt)
                adj[sid].setdefault(rel_type, [])
                if tgt_s not in adj[sid][rel_type]:
                    adj[sid][rel_type].append(tgt_s)
                inv = _INVERSE_REL.get(rel_type)
                if inv and tgt_s in by_id:
                    adj[tgt_s].setdefault(inv, [])
                    if sid not in adj[tgt_s][inv]:
                        adj[tgt_s][inv].append(sid)
    return by_id, by_lemma, adj


def _db_lookup_synsets(conn: sqlite3.Connection, query: str) -> list[dict[str, Any]]:
    q = query.strip()
    q_low = q.lower()
    if ":" in q and conn.execute("SELECT 1 FROM synsets WHERE synset_id = ?", (q,)).fetchone():
        sids = [q]
    else:
        rows = conn.execute(
            "SELECT DISTINCT synset_id FROM lemmas WHERE lemma_lower = ? LIMIT 12",
            (q_low,),
        ).fetchall()
        sids = [r[0] for r in rows]
    results: list[dict[str, Any]] = []
    for sid in sids:
        row = conn.execute(
            "SELECT synset_id, pos, gloss, examples_json FROM synsets WHERE synset_id = ?",
            (sid,),
        ).fetchone()
        if not row:
            continue
        lem_rows = conn.execute("SELECT lemma FROM lemmas WHERE synset_id = ?", (sid,)).fetchall()
        results.append({
            "id": row[0],
            "pos": row[1],
            "lemmas": [r[0] for r in lem_rows],
            "gloss": row[2],
            "examples": json.loads(row[3]),
        })
    return results


def _handle_lookup_synset(args: dict[str, Any], data: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    query = str(args["query"]).strip()
    db_path = _local_db_path(data)
    if db_path is not None:
        conn = open_readonly_sqlite(db_path)
        try:
            hits = _db_lookup_synsets(conn, query)
        finally:
            conn.close()
        if hits:
            return f"Found {len(hits)} synset(s) for {query!r} (source=local_db).", {
                "found": True,
                "query": query,
                "source": "local_db",
                "count": len(hits),
                "synsets": hits,
            }
        return f"No synset matched {query!r} in local WordNet DB.", {
            "found": False,
            "query": query,
            "source": "local_db",
            "count": 0,
            "synsets": [],
        }

    by_id, by_lemma, _ = _starter_index(data)
    if query in by_id:
        sids = [query]
    else:
        sids = by_lemma.get(query.lower(), [])
    hits = [
        {
            "id": sid,
            "pos": by_id[sid]["pos"],
            "lemmas": list(by_id[sid]["lemmas"]),
            "gloss": by_id[sid]["gloss"],
            "examples": list(by_id[sid].get("examples", [])),
        }
        for sid in sids
    ]
    if hits:
        return f"Found {len(hits)} synset(s) for {query!r} (source=starter_wordnet).", {
            "found": True,
            "query": query,
            "source": "starter_wordnet",
            "count": len(hits),
            "synsets": hits,
        }
    return f"No synset matched {query!r} in starter WordNet.", {
        "found": False,
        "query": query,
        "source": "starter_wordnet",
        "count": 0,
        "synsets": [],
    }


def _handle_relations(args: dict[str, Any], data: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    word = str(args["word"]).strip()
    rel_filter = str(args.get("relation", "all")).strip().lower()
    db_path = _local_db_path(data)
    if db_path is not None:
        conn = open_readonly_sqlite(db_path)
        try:
            hits = _db_lookup_synsets(conn, word)
            if not hits:
                return f"No synset matched {word!r}.", {"found": False, "word": word, "relations": {}, "source": "local_db"}
            sid = hits[0]["id"]
            if rel_filter == "all":
                rows = conn.execute(
                    "SELECT rel_type, dst_id FROM relations WHERE src_id = ? LIMIT 100",
                    (sid,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT rel_type, dst_id FROM relations WHERE src_id = ? AND rel_type LIKE ? LIMIT 100",
                    (sid, f"%{rel_filter}%"),
                ).fetchall()
            grouped: dict[str, list[dict[str, Any]]] = {}
            for rtype, dst in rows:
                lem_rows = conn.execute("SELECT lemma FROM lemmas WHERE synset_id = ? LIMIT 4", (dst,)).fetchall()
                grouped.setdefault(rtype, []).append({"id": dst, "lemmas": [r[0] for r in lem_rows]})
        finally:
            conn.close()
        total = sum(len(v) for v in grouped.values())
        return f"{sid} has {total} relation link(s) matching {rel_filter!r} (source=local_db).", {
            "found": True,
            "word": word,
            "synset_id": sid,
            "source": "local_db",
            "relations": grouped,
        }

    by_id, by_lemma, adj = _starter_index(data)
    sids = [word] if word in by_id else by_lemma.get(word.lower(), [])
    if not sids:
        return f"No synset matched {word!r}.", {"found": False, "word": word, "relations": {}, "source": "starter_wordnet"}
    sid = sids[0]
    raw_rels = adj.get(sid, {})
    grouped_starter: dict[str, list[dict[str, Any]]] = {}
    for rtype, targets in sorted(raw_rels.items()):
        if rel_filter != "all" and rtype != rel_filter:
            continue
        grouped_starter[rtype] = [
            {"id": tgt, "lemmas": list(by_id[tgt]["lemmas"]) if tgt in by_id else []}
            for tgt in sorted(targets)
        ]
    total = sum(len(v) for v in grouped_starter.values())
    return f"{sid} has {total} relation link(s) matching {rel_filter!r} (source=starter_wordnet).", {
        "found": True,
        "word": word,
        "synset_id": sid,
        "source": "starter_wordnet",
        "relations": grouped_starter,
    }


def _bfs_hypernyms(start_id: str, get_parents) -> dict[str, int]:
    dist: dict[str, int] = {start_id: 0}
    queue: deque[tuple[str, int]] = deque([(start_id, 0)])
    while queue:
        cur, d = queue.popleft()
        if d >= 20:
            continue
        for parent in get_parents(cur):
            if parent not in dist:
                dist[parent] = d + 1
                queue.append((parent, d + 1))
    return dist


def _handle_compare(args: dict[str, Any], data: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    a_raw = str(args["concept_a"]).strip()
    b_raw = str(args["concept_b"]).strip()
    db_path = _local_db_path(data)
    if db_path is not None:
        conn = open_readonly_sqlite(db_path)
        try:
            a_hits = _db_lookup_synsets(conn, a_raw)
            b_hits = _db_lookup_synsets(conn, b_raw)
            if not a_hits or not b_hits:
                return "One or both concepts were not found.", {
                    "connected": False,
                    "concept_a": a_raw,
                    "concept_b": b_raw,
                    "source": "local_db",
                }
            a_id, b_id = a_hits[0]["id"], b_hits[0]["id"]

            def _db_parents(sid: str) -> list[str]:
                rows = conn.execute(
                    "SELECT dst_id FROM relations WHERE src_id = ? AND rel_type IN ('hypernym', 'instance_hypernym')",
                    (sid,),
                ).fetchall()
                return [r[0] for r in rows]

            a_anc = _bfs_hypernyms(a_id, _db_parents)
            b_anc = _bfs_hypernyms(b_id, _db_parents)
            common = set(a_anc) & set(b_anc)
            if not common:
                return f"No common hypernym found between {a_id} and {b_id}.", {
                    "connected": False,
                    "concept_a": a_id,
                    "concept_b": b_id,
                    "source": "local_db",
                }
            lch = min(common, key=lambda cid: (a_anc[cid] + b_anc[cid], cid))
            dist = a_anc[lch] + b_anc[lch]
            lem_rows = conn.execute("SELECT lemma FROM lemmas WHERE synset_id = ? LIMIT 4", (lch,)).fetchall()
            lch_lemmas = [r[0] for r in lem_rows]
        finally:
            conn.close()
        return f"Lowest common hypernym of {a_id} and {b_id} is {lch} ({lch_lemmas}) at distance {dist}.", {
            "connected": True,
            "concept_a": a_id,
            "concept_b": b_id,
            "lowest_common_hypernym": lch,
            "lch_lemmas": lch_lemmas,
            "distance": dist,
            "path_similarity": round(1.0 / (1.0 + dist), 4),
            "source": "local_db",
        }

    by_id, by_lemma, adj = _starter_index(data)
    a_id = a_raw if a_raw in by_id else (by_lemma.get(a_raw.lower(), [None])[0])
    b_id = b_raw if b_raw in by_id else (by_lemma.get(b_raw.lower(), [None])[0])
    if not a_id or not b_id:
        return "One or both concepts were not found in starter WordNet.", {
            "connected": False,
            "concept_a": a_raw,
            "concept_b": b_raw,
            "source": "starter_wordnet",
        }
    a_anc = _bfs_hypernyms(a_id, lambda sid: adj.get(sid, {}).get("hypernym", []))
    b_anc = _bfs_hypernyms(b_id, lambda sid: adj.get(sid, {}).get("hypernym", []))
    common = set(a_anc) & set(b_anc)
    if not common:
        return f"No common hypernym found between {a_id} and {b_id}.", {
            "connected": False,
            "concept_a": a_id,
            "concept_b": b_id,
            "source": "starter_wordnet",
        }
    lch = min(common, key=lambda cid: (a_anc[cid] + b_anc[cid], cid))
    dist = a_anc[lch] + b_anc[lch]
    lch_lemmas = list(by_id[lch]["lemmas"]) if lch in by_id else []
    return f"Lowest common hypernym of {a_id} and {b_id} is {lch} ({lch_lemmas}) at distance {dist}.", {
        "connected": True,
        "concept_a": a_id,
        "concept_b": b_id,
        "lowest_common_hypernym": lch,
        "lch_lemmas": lch_lemmas,
        "distance": dist,
        "path_similarity": round(1.0 / (1.0 + dist), 4),
        "source": "starter_wordnet",
    }


def _build_wn_docs(data: dict[str, Any]) -> list[tuple[str, str, str, str]]:
    docs: list[tuple[str, str, str, str]] = []
    for syn in data.get("synsets", []):
        docs.append((
            str(syn["id"]),
            f"synset:{syn['pos']}",
            ", ".join(str(x) for x in syn.get("lemmas", [])),
            f"{syn.get('gloss', '')} {' '.join(str(e) for e in syn.get('examples', []))}",
        ))
    return docs


def _handle_search(args: dict[str, Any], data: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    query = str(args["query"]).strip()
    limit = int(args.get("limit", 8))

    db_path = _local_db_path(data)
    if db_path is not None and fts_available():
        conn = open_readonly_sqlite(db_path)
        try:
            matches = search_fts_index(conn, query, limit=limit)
        finally:
            conn.close()
        return f"Found {len(matches)} synset match(es) for {query!r} via local_db_fts5.", {
            "query": query,
            "engine": "local_db_fts5",
            "count": len(matches),
            "matches": matches,
        }

    docs = _build_wn_docs(data)
    if fts_available():
        conn = sqlite3.connect(":memory:")
        try:
            build_fts_index(conn, docs)
            matches = search_fts_index(conn, query, limit=limit)
        finally:
            conn.close()
        engine = "sqlite_fts5"
    else:
        q_tokens = re.findall(r"[a-z0-9_]+", query.lower())
        scored: list[tuple[int, dict[str, object]]] = []
        for doc_id, cat, title, body in docs:
            hay = f"{doc_id} {title} {body}".lower()
            score = sum(hay.count(tok) for tok in q_tokens)
            if score > 0:
                scored.append((score, {"doc_id": doc_id, "category": cat, "title": title, "body": body, "rank": -float(score)}))
        scored.sort(key=lambda item: (-item[0], str(item[1]["doc_id"])))
        matches = [item[1] for item in scored[:limit]]
        engine = "token_fallback"

    return f"Found {len(matches)} synset match(es) for {query!r} via {engine}.", {
        "query": query,
        "engine": engine,
        "count": len(matches),
        "matches": matches,
    }


def build_english_wordnet_pack(
    *,
    data_path: str | Path | None = None,
    local_db_path: str | Path | None = None,
) -> DomainPack:
    """Load the compact WordNet-style semantic pack (with optional local DB upgrade)."""
    handlers = {
        "lookup_synset": _handle_lookup_synset,
        "find_word_relations": _handle_relations,
        "compare_concepts": _handle_compare,
        "search_wordnet": _handle_search,
    }
    pack = load_json_pack(
        _DATA_PATH if data_path is None else data_path,
        provenance="builtin",
        extra_handlers=handlers,
    )
    if local_db_path is not None:
        pack.data["local_db_path"] = str(local_db_path)
    return pack
