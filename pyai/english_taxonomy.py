"""Basic offline English taxonomy domain pack backed by pure-data JSON + FTS5.

Loaded through ``pyai.packs.load_json_pack()`` so the repository's first domain
pack exercises the exact same zero-trust loader, schema checks, safety gates,
and deterministic ``PackCheck`` probes available to user-supplied packs.

Scope is deliberately honest: a foundational taxonomy hierarchy (parts of
speech, phrases, clauses/sentences, registers, morphology, semantic relations),
a compact ~110-word starter seed lexicon, and conservative prefix/suffix rules.
It is NOT a full dictionary, constituency parser, or neural POS tagger.

Pure Python standard library only; zero neural dependencies.
"""

from __future__ import annotations

from pathlib import Path
import re
import sqlite3
from typing import Any

from .packs import (
    DomainPack,
    PackRegistry,
    build_fts_index,
    fts_available,
    load_json_pack,
    search_fts_index,
)
from .protocol import CommandRegistry, default_command_registry

_DATA_PATH = Path(__file__).resolve().parent / "data" / "english_taxonomy.json"
_WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")
_CONTRACTION_RE = re.compile(r"\b(?:n't|'re|'ve|'ll|'m|'d|'s)\b", re.I)
_WH_STARTERS = {"who", "what", "when", "where", "why", "how", "which"}
_AUX_STARTERS = {"do", "does", "did", "is", "are", "was", "were", "can", "could", "will", "would", "should", "have", "has", "may", "might"}
_SUBORDINATORS = {"because", "although", "if", "when", "while", "unless", "since", "though"}
_COORDINATORS = {"and", "but", "or", "nor", "yet", "so", "for"}
_FUNCTION_CLASSES = {
    "determiner",
    "pronoun",
    "preposition",
    "conjunction",
    "coordinating_conjunction",
    "subordinating_conjunction",
    "auxiliary_verb",
    "modal_auxiliary",
}


def _normalize_key(value: str) -> str:
    return re.sub(r"[\s\-]+", "_", value.strip().lower())


def _index_nodes(data: dict[str, Any]) -> tuple[dict[str, dict[str, Any]], dict[str, str], dict[str, list[str]]]:
    nodes_by_id: dict[str, dict[str, Any]] = {}
    alias_map: dict[str, str] = {}
    children_map: dict[str, list[str]] = {"root": []}
    for node in data.get("nodes", []):
        nid = str(node["id"])
        nodes_by_id[nid] = node
        alias_map[_normalize_key(nid)] = nid
        alias_map[_normalize_key(str(node["label"]))] = nid
        for alias in node.get("aliases", []):
            alias_map[_normalize_key(str(alias))] = nid
        children_map.setdefault(nid, [])
    for nid, node in nodes_by_id.items():
        parent = node.get("parent")
        parent_key = "root" if parent is None else str(parent)
        children_map.setdefault(parent_key, []).append(nid)
    return nodes_by_id, alias_map, children_map


def _ancestor_chain(nodes_by_id: dict[str, dict[str, Any]], nid: str) -> list[str]:
    chain: list[str] = []
    seen: set[str] = set()
    cur = nodes_by_id[nid].get("parent")
    while cur is not None and cur not in seen:
        seen.add(cur)
        chain.append(str(cur))
        parent_node = nodes_by_id.get(str(cur))
        cur = parent_node.get("parent") if parent_node else None
    chain.reverse()
    return chain


def _handle_lookup(args: dict[str, Any], data: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    raw_term = str(args["term"]).strip()
    key = _normalize_key(raw_term)
    nodes_by_id, alias_map, children_map = _index_nodes(data)
    nid = alias_map.get(key)
    if nid is None:
        return (
            f"No taxonomy node matched {raw_term!r}.",
            {"found": False, "term": raw_term, "top_level_branches": children_map.get("root", [])},
        )
    node = nodes_by_id[nid]
    ancestors = _ancestor_chain(nodes_by_id, nid)
    children = sorted(children_map.get(nid, []))
    summary = f"{nid} ({node['label']}): {node['definition']}"
    return summary, {
        "found": True,
        "id": nid,
        "label": node["label"],
        "definition": node["definition"],
        "aliases": list(node.get("aliases", [])),
        "examples": list(node.get("examples", [])),
        "ancestors": ancestors,
        "children": children,
    }


def _handle_list_children(args: dict[str, Any], data: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    raw_parent = str(args.get("parent", "root")).strip() or "root"
    nodes_by_id, alias_map, children_map = _index_nodes(data)
    parent_id = "root" if _normalize_key(raw_parent) == "root" else alias_map.get(_normalize_key(raw_parent))
    if parent_id is None:
        return f"Unknown parent node {raw_parent!r}.", {"found": False, "parent": raw_parent, "children": []}
    child_ids = sorted(children_map.get(parent_id, []))
    items = [
        {"id": cid, "label": nodes_by_id[cid]["label"], "definition": nodes_by_id[cid]["definition"]}
        for cid in child_ids
    ]
    return f"{parent_id} has {len(items)} child node(s): {', '.join(child_ids) or '(leaf)'}.", {
        "found": True,
        "parent": parent_id,
        "count": len(items),
        "children": items,
    }


def _classify_word_internal(raw_word: str, data: dict[str, Any]) -> dict[str, Any]:
    word = raw_word.strip().lower()
    lexicon: dict[str, dict[str, Any]] = data.get("lexicon", {})
    if word in lexicon:
        entry = lexicon[word]
        pos_list = list(entry.get("pos", []))
        return {
            "word": word,
            "evidence": "seed_lexicon",
            "pos_guesses": pos_list,
            "word_class": entry.get("word_class", "content_word"),
            "hypernyms": list(entry.get("hypernyms", [])),
            "hyponyms": list(entry.get("hyponyms", [])),
            "synonyms": list(entry.get("synonyms", [])),
            "antonyms": list(entry.get("antonyms", [])),
            "meronyms": list(entry.get("meronyms", [])),
            "holonyms": list(entry.get("holonyms", [])),
            "register": entry.get("register", "neutral"),
            "affixes": {"prefix": None, "suffix": None, "stem_guess": word},
        }

    # Conservative affix heuristic: require a plausible stem >= 3 chars so short words
    # like "in" or "ring" aren't misread as affixed forms.
    matched_prefix: dict[str, Any] | None = None
    matched_suffix: dict[str, Any] | None = None
    stem = word
    for suf in sorted(data.get("suffixes", []), key=lambda s: -len(s["affix"])):
        aff = str(suf["affix"])
        if len(stem) - len(aff) >= 3 and stem.endswith(aff):
            matched_suffix = suf
            stem = stem[: -len(aff)]
            break
    for pre in sorted(data.get("prefixes", []), key=lambda p: -len(p["affix"])):
        aff = str(pre["affix"])
        if len(stem) - len(aff) >= 3 and stem.startswith(aff):
            matched_prefix = pre
            stem = stem[len(aff) :]
            break

    # Also check naive plural "-s" on words with >= 4 letters (e.g. "dogs" -> "dog").
    if matched_suffix is None and len(word) >= 4 and word.endswith("s") and not word.endswith("ss"):
        singular = word[:-1]
        if singular in lexicon:
            base = lexicon[singular]
            pos_list = list(base.get("pos", []))
            if any("noun" in p for p in pos_list) or any("verb" in p for p in pos_list):
                return {
                    "word": word,
                    "evidence": "affix_heuristic",
                    "pos_guesses": pos_list,
                    "word_class": base.get("word_class", "content_word"),
                    "hypernyms": list(base.get("hypernyms", [])),
                    "synonyms": list(base.get("synonyms", [])),
                    "antonyms": list(base.get("antonyms", [])),
                    "register": base.get("register", "neutral"),
                    "affixes": {"prefix": None, "suffix": "s", "stem_guess": singular},
                }

    if matched_suffix is not None or matched_prefix is not None:
        pos_guesses = list(matched_suffix["pos"]) if matched_suffix is not None else []
        affix_info = {
            "prefix": matched_prefix["affix"] if matched_prefix else None,
            "prefix_meaning": matched_prefix["meaning"] if matched_prefix else None,
            "suffix": matched_suffix["affix"] if matched_suffix else None,
            "suffix_note": matched_suffix["note"] if matched_suffix else None,
            "stem_guess": stem,
        }
        inferred_class = (
            "content_word"
            if any(p not in _FUNCTION_CLASSES for p in pos_guesses)
            else "unknown"
        )
        return {
            "word": word,
            "evidence": "affix_heuristic",
            "pos_guesses": pos_guesses,
            "word_class": inferred_class if pos_guesses else "content_word",
            "hypernyms": [],
            "synonyms": [],
            "antonyms": [],
            "register": "neutral",
            "affixes": affix_info,
        }

    return {
        "word": word,
        "evidence": "unknown",
        "pos_guesses": [],
        "word_class": "unknown",
        "hypernyms": [],
        "synonyms": [],
        "antonyms": [],
        "register": "unknown",
        "affixes": {"prefix": None, "suffix": None, "stem_guess": word},
    }


def _handle_classify_word(args: dict[str, Any], data: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    raw_word = str(args["word"]).strip()
    if not raw_word or not re.fullmatch(r"[A-Za-z'-]+", raw_word):
        return (
            f"Input {raw_word!r} is not a single alphabetic English word.",
            {"word": raw_word, "evidence": "invalid", "pos_guesses": []},
        )
    info = _classify_word_internal(raw_word, data)
    pos_text = ", ".join(info["pos_guesses"]) or "unclassified"
    summary = f"{info['word']!r} -> {pos_text} (evidence={info['evidence']})."
    return summary, info


def _handle_analyze_text(args: dict[str, Any], data: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    text = str(args["text"]).strip()
    tokens = _WORD_RE.findall(text)
    lowered = [tok.lower() for tok in tokens]
    analyses = [_classify_word_internal(tok, data) for tok in lowered]

    content_count = sum(1 for a in analyses if a["word_class"] == "content_word")
    function_count = sum(1 for a in analyses if a["word_class"] == "function_word")
    unknown_count = sum(1 for a in analyses if a["evidence"] == "unknown")

    # Surface sentence-type / mood cue (explicitly heuristic).
    stripped = text.rstrip()
    first = lowered[0] if lowered else ""
    if stripped.endswith("?"):
        sentence_type = "interrogative"
    elif stripped.endswith("!"):
        sentence_type = "exclamative"
    elif first in _WH_STARTERS or first in _AUX_STARTERS:
        sentence_type = "interrogative"
    elif analyses and any("verb" in p for p in analyses[0]["pos_guesses"]):
        sentence_type = "imperative"
    else:
        sentence_type = "declarative"

    has_subordinator = any(tok in _SUBORDINATORS for tok in lowered)
    has_coordinator = any(tok in _COORDINATORS for tok in lowered)
    if has_subordinator and has_coordinator:
        structure_cue = "compound_complex_candidate"
    elif has_subordinator:
        structure_cue = "complex_candidate"
    elif has_coordinator and "," in text:
        structure_cue = "compound_candidate"
    else:
        structure_cue = "simple_candidate"

    # Surface register cues.
    formal_hits = sorted(set(lowered) & set(data.get("formal_markers", [])))
    informal_hits = sorted(set(lowered) & set(data.get("informal_markers", [])))
    technical_hits = sorted(set(lowered) & set(data.get("technical_markers", [])))
    has_contraction = bool(_CONTRACTION_RE.search(text))
    register_cues: list[str] = []
    if formal_hits and not has_contraction:
        register_cues.append("formal")
    if informal_hits or has_contraction:
        register_cues.append("informal")
    if technical_hits:
        register_cues.append("technical")
    if not register_cues:
        register_cues.append("neutral")

    total = len(analyses)
    ratio = round(content_count / total, 3) if total else 0.0
    summary = (
        f"Analyzed {total} token(s): sentence_type_cue={sentence_type}, "
        f"structure_cue={structure_cue}, register_cues={register_cues}, "
        f"content={content_count}, function={function_count}, unknown={unknown_count}."
    )
    return summary, {
        "token_count": total,
        "sentence_type_cue": sentence_type,
        "structure_cue": structure_cue,
        "register_cues": register_cues,
        "content_word_count": content_count,
        "function_word_count": function_count,
        "unknown_word_count": unknown_count,
        "content_word_ratio": ratio,
        "markers": {
            "formal": formal_hits,
            "informal": informal_hits,
            "technical": technical_hits,
            "has_contraction": has_contraction,
        },
        "tokens": [
            {
                "word": a["word"],
                "pos_guesses": a["pos_guesses"],
                "word_class": a["word_class"],
                "evidence": a["evidence"],
            }
            for a in analyses
        ],
    }


def _build_docs(data: dict[str, Any]) -> list[tuple[str, str, str, str]]:
    docs: list[tuple[str, str, str, str]] = []
    for node in data.get("nodes", []):
        body = " ".join((
            str(node.get("definition", "")),
            " ".join(str(a) for a in node.get("aliases", [])),
            " ".join(str(e) for e in node.get("examples", [])),
            f"parent:{node.get('parent') or 'root'}",
        ))
        docs.append((str(node["id"]), "taxonomy", str(node["label"]), body))
    for word, entry in sorted(data.get("lexicon", {}).items()):
        parts = [
            " ".join(entry.get("pos", [])),
            str(entry.get("word_class", "")),
            " ".join(entry.get("hypernyms", [])),
            " ".join(entry.get("synonyms", [])),
            " ".join(entry.get("antonyms", [])),
        ]
        docs.append((f"lex:{word}", "lexicon", word, " ".join(p for p in parts if p)))
    return docs


def _handle_search(args: dict[str, Any], data: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    query = str(args["query"]).strip()
    limit = int(args.get("limit", 8))
    category = args.get("category")
    docs = _build_docs(data)

    if fts_available():
        conn = sqlite3.connect(":memory:")
        try:
            build_fts_index(conn, docs)
            matches = search_fts_index(conn, query, limit=limit, category=category)
        finally:
            conn.close()
        engine = "sqlite_fts5"
    else:
        q_tokens = re.findall(r"[a-z0-9_]+", query.lower())
        scored: list[tuple[int, dict[str, object]]] = []
        for doc_id, cat, title, body in docs:
            if category and cat != category:
                continue
            hay = f"{doc_id} {title} {body}".lower()
            score = sum(hay.count(tok) for tok in q_tokens)
            if score > 0:
                scored.append((score, {"doc_id": doc_id, "category": cat, "title": title, "body": body, "rank": -float(score)}))
        scored.sort(key=lambda item: (-item[0], str(item[1]["doc_id"])))
        matches = [item[1] for item in scored[:limit]]
        engine = "token_fallback"

    return f"Found {len(matches)} match(es) for {query!r} via {engine}.", {
        "query": query,
        "engine": engine,
        "count": len(matches),
        "matches": matches,
    }


def build_english_taxonomy_pack(*, data_path: str | Path | None = None) -> DomainPack:
    """Load the built-in English taxonomy pack from pure-data JSON and attach read-only handlers."""
    handlers = {
        "lookup_taxonomy": _handle_lookup,
        "list_taxonomy_children": _handle_list_children,
        "classify_english_word": _handle_classify_word,
        "analyze_english_text": _handle_analyze_text,
        "search_taxonomy": _handle_search,
    }
    return load_json_pack(
        _DATA_PATH if data_path is None else data_path,
        provenance="builtin",
        extra_handlers=handlers,
    )


def default_pack_registry(*, base_registry: CommandRegistry | None = None) -> PackRegistry:
    """Return PyAI's default ``PackRegistry`` loaded with built-in verified packs."""
    from .english_lexicon import build_english_lexicon_pack
    from .english_wordnet import build_english_wordnet_pack

    registry = PackRegistry(base_registry=base_registry or default_command_registry())
    registry.register(build_english_taxonomy_pack(), verify=True)
    registry.register(build_english_lexicon_pack(), verify=True)
    registry.register(build_english_wordnet_pack(), verify=True)
    return registry
