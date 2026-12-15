"""Compact English POS + inflection lexicon pack with optional disk-backed DB upgrade.

Combines:
- Full paradigms for ~95 high-frequency irregular verbs, ~37 irregular nouns,
  and core irregular adjectives/adverbs plus closed-class/core words.
- Deterministic English spelling rules for regular inflections and lemmatization
  (``plural``, ``third_person``, ``past``, ``past_participle``,
  ``present_participle``, ``comparative``, ``superlative``).
- Automatic read-only lookup into ``local_packs/english_lexicon.db`` (built via
  ``python3 -m pyai.lexicon_builder lexicon``) when present, scaling seamlessly
  to 50k-100k+ word lexicons with near-zero RAM overhead.

Pure Python standard library only; zero neural dependencies.
"""

from __future__ import annotations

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
from .spelling import (
    SymSpellIndex,
    has_sqlite_delete_index,
    should_skip_token,
    suggest_from_sqlite,
)

_DATA_PATH = Path(__file__).resolve().parent / "data" / "english_lexicon.json"
_DEFAULT_LOCAL_DB = Path("local_packs") / "english_lexicon.db"
_VOWELS = frozenset("aeiou")
_SIBILANTS = ("s", "sh", "ch", "x", "z")


def _is_cvc(word: str) -> bool:
    """Return True when a short word ends in consonant-vowel-consonant (double final consonant)."""
    if len(word) < 3 or len(word) > 5:
        return False
    a, b, c = word[-3], word[-2], word[-1]
    return a not in _VOWELS and b in _VOWELS and c not in _VOWELS and c not in ("w", "x", "y")


def _local_db_path(data: dict[str, Any]) -> Path | None:
    override = data.get("local_db_path")
    candidate = Path(str(override)) if override else _DEFAULT_LOCAL_DB
    return candidate if candidate.exists() else None


def _reverse_irregular_maps(
    data: dict[str, Any],
) -> tuple[dict[str, tuple[str, str]], dict[str, str], dict[str, tuple[str, str]]]:
    verb_rev: dict[str, tuple[str, str]] = {}
    for lemma, forms in data.get("irregular_verbs", {}).items():
        verb_rev[lemma] = (lemma, "base")
        for slot, form in forms.items():
            if slot == "extra":
                for ex in form:
                    verb_rev[str(ex)] = (lemma, "variant")
            else:
                verb_rev[str(form)] = (lemma, str(slot))
    noun_rev: dict[str, str] = {}
    for lemma, plural in data.get("irregular_nouns", {}).items():
        noun_rev[lemma] = lemma
        noun_rev[str(plural)] = lemma
    adj_rev: dict[str, tuple[str, str]] = {}
    for lemma, forms in data.get("irregular_adjectives", {}).items():
        adj_rev[lemma] = (lemma, "base")
        for slot, form in forms.items():
            adj_rev[str(form)] = (lemma, str(slot))
    return verb_rev, noun_rev, adj_rev


def _inflect_regular_plural(lemma: str) -> str:
    if lemma.endswith("y") and len(lemma) >= 2 and lemma[-2] not in _VOWELS:
        return lemma[:-1] + "ies"
    if lemma.endswith(_SIBILANTS):
        return lemma + "es"
    return lemma + "s"


def _inflect_regular_past(lemma: str) -> str:
    if lemma.endswith("e"):
        return lemma + "d"
    if lemma.endswith("y") and len(lemma) >= 2 and lemma[-2] not in _VOWELS:
        return lemma[:-1] + "ied"
    if _is_cvc(lemma):
        return lemma + lemma[-1] + "ed"
    return lemma + "ed"


def _inflect_regular_ing(lemma: str) -> str:
    if lemma.endswith("ie") and len(lemma) >= 3:
        return lemma[:-2] + "ying"
    if lemma.endswith("e") and not lemma.endswith("ee"):
        return lemma[:-1] + "ing"
    if _is_cvc(lemma):
        return lemma + lemma[-1] + "ing"
    return lemma + "ing"


def _inflect_regular_degree(lemma: str, suffix: str) -> str:
    if lemma.endswith("e"):
        return lemma + suffix[1:]
    if lemma.endswith("y") and len(lemma) >= 2 and lemma[-2] not in _VOWELS:
        return lemma[:-1] + "i" + suffix
    if _is_cvc(lemma):
        return lemma + lemma[-1] + suffix
    return lemma + suffix


def _handle_inflect(args: dict[str, Any], data: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    lemma = str(args["lemma"]).strip().lower()
    form = str(args["form"]).strip().lower()
    if not lemma or not re.fullmatch(r"[a-z'-]+", lemma):
        return f"Invalid lemma {lemma!r}.", {"lemma": lemma, "form": form, "result": "", "source": "invalid"}

    if form == "plural":
        irr = data.get("irregular_nouns", {})
        if lemma in irr:
            res, src = str(irr[lemma]), "irregular_table"
        else:
            res, src = _inflect_regular_plural(lemma), "regular_rule"
    elif form in ("third_person", "past", "past_participle", "present_participle"):
        irr_v = data.get("irregular_verbs", {})
        if lemma in irr_v and form in irr_v[lemma]:
            res, src = str(irr_v[lemma][form]), "irregular_table"
        elif form == "third_person":
            res, src = _inflect_regular_plural(lemma), "regular_rule"
        elif form in ("past", "past_participle"):
            res, src = _inflect_regular_past(lemma), "regular_rule"
        else:
            res, src = _inflect_regular_ing(lemma), "regular_rule"
    else:
        irr_a = data.get("irregular_adjectives", {})
        if lemma in irr_a and form in irr_a[lemma]:
            res, src = str(irr_a[lemma][form]), "irregular_table"
        else:
            res, src = _inflect_regular_degree(lemma, "er" if form == "comparative" else "est"), "regular_rule"

    return f"{lemma!r} ({form}) -> {res!r} ({src}).", {
        "lemma": lemma,
        "form": form,
        "result": res,
        "source": src,
    }


def _handle_lookup(args: dict[str, Any], data: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    word = str(args["word"]).strip().lower()
    if not word:
        return "Empty word.", {"found": False, "word": word}

    # Check disk-backed local full lexicon DB first if user compiled one.
    db_path = _local_db_path(data)
    if db_path is not None:
        conn = open_readonly_sqlite(db_path)
        try:
            rows = conn.execute(
                "SELECT word, lemma, pos, features FROM lexicon_entries WHERE word = ? OR lemma = ? LIMIT 25",
                (word, word),
            ).fetchall()
        finally:
            conn.close()
        if rows:
            pos_tags = sorted({row[2] for row in rows})
            lemma = rows[0][1]
            forms = [{"word": r[0], "lemma": r[1], "pos": r[2], "features": r[3]} for r in rows]
            return f"{word!r} -> lemma={lemma!r}, pos={pos_tags} (source=local_db).", {
                "found": True,
                "word": word,
                "lemma": lemma,
                "pos": pos_tags,
                "forms": forms,
                "source": "local_db",
            }

    verb_rev, noun_rev, adj_rev = _reverse_irregular_maps(data)
    core_words = data.get("core_words", {})
    pos_set: set[str] = set(core_words.get(word, []))
    lemma = word
    paradigm: dict[str, Any] = {}
    matched = bool(pos_set)

    if word in verb_rev:
        lemma, _slot = verb_rev[word]
        pos_set.add("verb")
        paradigm = dict(data["irregular_verbs"][lemma])
        matched = True
    elif word in noun_rev:
        lemma = noun_rev[word]
        pos_set.add("noun")
        paradigm = {"plural": data["irregular_nouns"][lemma]}
        matched = True
    elif word in adj_rev:
        lemma, _slot = adj_rev[word]
        pos_set.add("adjective")
        paradigm = dict(data["irregular_adjectives"][lemma])
        matched = True

    if matched:
        pos_list = sorted(pos_set)
        return f"{word!r} -> lemma={lemma!r}, pos={pos_list} (source=starter_lexicon).", {
            "found": True,
            "word": word,
            "lemma": lemma,
            "pos": pos_list,
            "paradigm": paradigm,
            "source": "starter_lexicon",
        }
    return f"{word!r} was not found in the starter lexicon.", {
        "found": False,
        "word": word,
        "lemma": word,
        "pos": [],
        "source": "unknown",
    }


def _handle_lemmatize(args: dict[str, Any], data: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    word = str(args["word"]).strip().lower()
    pos_hint = str(args.get("pos", "any")).strip().lower()
    if not word:
        return "Empty word.", {"word": word, "lemma": "", "rule": "invalid"}

    db_path = _local_db_path(data)
    if db_path is not None:
        conn = open_readonly_sqlite(db_path)
        try:
            row = conn.execute(
                "SELECT lemma, pos FROM lexicon_entries WHERE word = ? LIMIT 1",
                (word,),
            ).fetchone()
        finally:
            conn.close()
        if row:
            return f"{word!r} -> {row[0]!r} (rule=local_db).", {
                "word": word,
                "lemma": row[0],
                "pos": row[1],
                "rule": "local_db",
            }

    verb_rev, noun_rev, adj_rev = _reverse_irregular_maps(data)
    if pos_hint in ("verb", "any") and word in verb_rev:
        lem, _ = verb_rev[word]
        return f"{word!r} -> {lem!r} (rule=irregular_table).", {"word": word, "lemma": lem, "rule": "irregular_table"}
    if pos_hint in ("noun", "any") and word in noun_rev:
        lem = noun_rev[word]
        return f"{word!r} -> {lem!r} (rule=irregular_table).", {"word": word, "lemma": lem, "rule": "irregular_table"}
    if pos_hint in ("adjective", "adverb", "any") and word in adj_rev:
        lem, _ = adj_rev[word]
        return f"{word!r} -> {lem!r} (rule=irregular_table).", {"word": word, "lemma": lem, "rule": "irregular_table"}

    # Regular rule-based lemmatization
    if pos_hint in ("verb", "any"):
        if len(word) > 5 and word.endswith("ying"):
            lem = word[:-4] + "ie"
            return f"{word!r} -> {lem!r} (rule=ying_to_ie).", {"word": word, "lemma": lem, "rule": "ying_to_ie"}
        if len(word) > 5 and word.endswith("ing"):
            base = word[:-3]
            if len(base) >= 3 and base[-1] == base[-2] and base[-1] not in _VOWELS:
                base = base[:-1]
            return f"{word!r} -> {base!r} (rule=strip_ing).", {"word": word, "lemma": base, "rule": "strip_ing"}
        if len(word) > 4 and word.endswith("ied"):
            lem = word[:-3] + "y"
            return f"{word!r} -> {lem!r} (rule=ied_to_y).", {"word": word, "lemma": lem, "rule": "ied_to_y"}
        if len(word) > 4 and word.endswith("ed"):
            base = word[:-2]
            if len(base) >= 3 and base[-1] == base[-2] and base[-1] not in _VOWELS:
                base = base[:-1]
            return f"{word!r} -> {base!r} (rule=strip_ed).", {"word": word, "lemma": base, "rule": "strip_ed"}

    if pos_hint in ("noun", "verb", "any"):
        if len(word) > 4 and word.endswith("ies"):
            lem = word[:-3] + "y"
            return f"{word!r} -> {lem!r} (rule=ies_to_y).", {"word": word, "lemma": lem, "rule": "ies_to_y"}
        if len(word) > 4 and word.endswith(("ches", "shes", "xes", "zes", "sses")):
            lem = word[:-2]
            return f"{word!r} -> {lem!r} (rule=strip_es).", {"word": word, "lemma": lem, "rule": "strip_es"}
        if len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us", "is")):
            lem = word[:-1]
            return f"{word!r} -> {lem!r} (rule=strip_s).", {"word": word, "lemma": lem, "rule": "strip_s"}

    if pos_hint in ("adjective", "adverb", "any"):
        if len(word) > 5 and word.endswith("est"):
            base = word[:-3]
            if base.endswith("i"):
                base = base[:-1] + "y"
            return f"{word!r} -> {base!r} (rule=strip_est).", {"word": word, "lemma": base, "rule": "strip_est"}
        if len(word) > 4 and word.endswith("er"):
            base = word[:-2]
            if base.endswith("i"):
                base = base[:-1] + "y"
            return f"{word!r} -> {base!r} (rule=strip_er).", {"word": word, "lemma": base, "rule": "strip_er"}

    return f"{word!r} -> {word!r} (rule=identity).", {"word": word, "lemma": word, "rule": "identity"}


def _build_lex_docs(data: dict[str, Any]) -> list[tuple[str, str, str, str]]:
    docs: list[tuple[str, str, str, str]] = []
    for lemma, forms in sorted(data.get("irregular_verbs", {}).items()):
        vals = " ".join(str(v) if not isinstance(v, list) else " ".join(v) for v in forms.values())
        docs.append((f"v:{lemma}", "verb", lemma, f"verb irregular {vals}"))
    for lemma, plural in sorted(data.get("irregular_nouns", {}).items()):
        docs.append((f"n:{lemma}", "noun", lemma, f"noun irregular plural {plural}"))
    for lemma, forms in sorted(data.get("irregular_adjectives", {}).items()):
        vals = " ".join(str(v) for v in forms.values())
        docs.append((f"a:{lemma}", "adjective", lemma, f"adjective irregular {vals}"))
    for word, pos_list in sorted(data.get("core_words", {}).items()):
        docs.append((f"c:{word}", "core", word, " ".join(pos_list)))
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
        return f"Found {len(matches)} match(es) for {query!r} via local_db_fts5.", {
            "query": query,
            "engine": "local_db_fts5",
            "count": len(matches),
            "matches": matches,
        }

    docs = _build_lex_docs(data)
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

    return f"Found {len(matches)} match(es) for {query!r} via {engine}.", {
        "query": query,
        "engine": engine,
        "count": len(matches),
        "matches": matches,
    }


def _collect_starter_vocab(data: dict[str, Any]) -> dict[str, int]:
    """Collect starter lexicon vocabulary with simple higher weight on core words."""
    vocab: dict[str, int] = {}
    for word in data.get("core_words", {}):
        vocab[str(word).lower()] = 3
    for lemma, forms in data.get("irregular_verbs", {}).items():
        vocab[str(lemma).lower()] = max(vocab.get(str(lemma).lower(), 0), 2)
        for slot, val in forms.items():
            if slot == "extra":
                for ex in val:
                    vocab[str(ex).lower()] = max(vocab.get(str(ex).lower(), 0), 2)
            else:
                vocab[str(val).lower()] = max(vocab.get(str(val).lower(), 0), 2)
    for lemma, plural in data.get("irregular_nouns", {}).items():
        vocab[str(lemma).lower()] = max(vocab.get(str(lemma).lower(), 0), 2)
        vocab[str(plural).lower()] = max(vocab.get(str(plural).lower(), 0), 2)
    for lemma, forms in data.get("irregular_adjectives", {}).items():
        vocab[str(lemma).lower()] = max(vocab.get(str(lemma).lower(), 0), 2)
        for val in forms.values():
            vocab[str(val).lower()] = max(vocab.get(str(val).lower(), 0), 2)
    return vocab


def _handle_suggest_spelling(args: dict[str, Any], data: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    raw_word = str(args["word"]).strip()
    max_distance = int(args.get("max_distance", 2))
    limit = int(args.get("limit", 5))
    include_phonetic = bool(args.get("include_phonetic", True))

    skip_reason = should_skip_token(raw_word)
    if skip_reason is not None:
        return (
            f"Skipped spelling suggestion for {raw_word!r} (reason={skip_reason}).",
            {
                "word": raw_word,
                "skipped": True,
                "skip_reason": skip_reason,
                "exact_match": False,
                "source": "guardrail",
                "suggestions": [],
            },
        )

    db_path = _local_db_path(data)
    if db_path is not None:
        conn = open_readonly_sqlite(db_path)
        try:
            if has_sqlite_delete_index(conn):
                suggestions = suggest_from_sqlite(
                    conn,
                    raw_word,
                    max_distance=max_distance,
                    max_results=limit,
                    include_phonetic=include_phonetic,
                )
                source = "local_db_symspell"
                exact = bool(suggestions and suggestions[0].method == "exact")
                if exact:
                    summary = f"{raw_word!r} is spelled as a known lexicon word (source={source})."
                elif suggestions:
                    top = ", ".join(s.word for s in suggestions)
                    summary = f"Suggestions for {raw_word!r}: {top} (source={source})."
                else:
                    summary = f"No close spelling suggestion found for {raw_word!r} (source={source})."
                return summary, {
                    "word": raw_word,
                    "skipped": False,
                    "exact_match": exact,
                    "source": source,
                    "suggestions": [s.to_dict() for s in suggestions],
                }
        finally:
            conn.close()

    index = SymSpellIndex(max_distance=2)
    index.build(_collect_starter_vocab(data))
    suggestions = index.suggest(
        raw_word,
        max_distance=max_distance,
        max_results=limit,
        include_phonetic=include_phonetic,
    )
    source = "starter_symspell"
    exact = bool(suggestions and suggestions[0].method == "exact")
    if exact:
        summary = f"{raw_word!r} is spelled as a known lexicon word (source={source})."
    elif suggestions:
        top = ", ".join(s.word for s in suggestions)
        summary = f"Suggestions for {raw_word!r}: {top} (source={source})."
    else:
        summary = f"No close spelling suggestion found for {raw_word!r} (source={source})."
    return summary, {
        "word": raw_word,
        "skipped": False,
        "exact_match": exact,
        "source": source,
        "suggestions": [s.to_dict() for s in suggestions],
    }


def build_english_lexicon_pack(
    *,
    data_path: str | Path | None = None,
    local_db_path: str | Path | None = None,
) -> DomainPack:
    """Load the compact English POS + inflection lexicon pack (with optional local DB upgrade)."""
    handlers = {
        "lookup_lexicon": _handle_lookup,
        "lemmatize_word": _handle_lemmatize,
        "inflect_word": _handle_inflect,
        "search_lexicon": _handle_search,
        "suggest_spelling": _handle_suggest_spelling,
    }
    pack = load_json_pack(
        _DATA_PATH if data_path is None else data_path,
        provenance="builtin",
        extra_handlers=handlers,
    )
    if local_db_path is not None:
        pack.data["local_db_path"] = str(local_db_path)
    return pack
