"""Pure-stdlib spelling suggestion engine (SymSpell delete index + Damerau-Levenshtein + Soundex).

Implements well-known open algorithms with zero third-party dependencies and
zero neural weights:

1. **Symmetric Delete index** (SymSpell algorithm, MIT-licensed concept):
   precomputes delete-only edits up to ``max_distance`` (bounded by
   ``prefix_length``) so candidate lookup avoids enumerating insertions,
   substitutions, and transpositions across the full dictionary.
2. **Optimal String Alignment / Damerau-Levenshtein distance**: scores only
   the shortlisted candidates for insertions, deletions, substitutions, and
   adjacent transpositions (e.g. ``teh -> the``, ``recieve -> receive``).
3. **Soundex & digraph-normalized phonetic fallback**: recovers sound-alike
   misspellings (e.g. ``fantom -> phantom``, ``definately -> definitely``)
   when edit distance alone exceeds ``max_distance``.
4. **Optional entropy-DAG context tie-breaker**: when given a fitted
   ``FactorialLogicEngine`` and preceding token history, scores candidate
   words by exact surprisal ``I(w | ctx) = -log2 P(w | ctx)``.
5. **Conservative skip guardrails**: never rewrites numbers, URLs, code
   identifiers, contractions, or mid-sentence capitalized proper nouns;
   always returns explicit suggestions with ``evidence="spelling_suggestion"``
   so ``SafetyPolicy`` continues to inspect raw input first.

Pure Python standard library only; zero neural dependencies.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import re
import sqlite3
from typing import Any, Iterable

_ALPHA_WORD_RE = re.compile(r"^[A-Za-z]+$")
_URL_RE = re.compile(r"^(?:https?://|www\.|\S+@\S+\.\S+)", re.I)
_CODE_IDENT_RE = re.compile(r"[_/\\.:]|^[a-z]+[A-Z]")

_SOUNDEX_MAP: dict[str, str] = {
    **{c: "1" for c in "bfpv"},
    **{c: "2" for c in "cgjkqsxz"},
    **{c: "3" for c in "dt"},
    "l": "4",
    "m": "5",
    "n": "5",
    "r": "6",
}


def damerau_levenshtein(a: str, b: str, *, max_distance: int | None = None) -> int:
    """Compute true Damerau-Levenshtein distance (ins, del, sub, adjacent swap)."""
    if a == b:
        return 0
    la, lb = len(a), len(b)
    if max_distance is not None and abs(la - lb) > max_distance:
        return max_distance + 1
    if la == 0:
        return lb
    if lb == 0:
        return la

    # Lowrance-Wagner DP table with last-seen character map handles restricted + adjacent swaps.
    inf = la + lb
    da: dict[str, int] = {}
    d = [[0] * (lb + 2) for _ in range(la + 2)]
    d[0][0] = inf
    for i in range(la + 1):
        d[i + 1][0] = inf
        d[i + 1][1] = i
    for j in range(lb + 1):
        d[0][j + 1] = inf
        d[1][j + 1] = j

    for i in range(1, la + 1):
        db = 0
        row_min = inf
        ai = a[i - 1]
        for j in range(1, lb + 1):
            bj = b[j - 1]
            i1 = da.get(bj, 0)
            j1 = db
            cost = 0 if ai == bj else 1
            if cost == 0:
                db = j
            val = min(
                d[i][j] + cost,          # substitution / match
                d[i + 1][j] + 1,         # insertion
                d[i][j + 1] + 1,         # deletion
                d[i1][j1] + (i - i1 - 1) + 1 + (j - j1 - 1),  # transposition
            )
            d[i + 1][j + 1] = val
            if val < row_min:
                row_min = val
        da[ai] = i
        if max_distance is not None and row_min > max_distance:
            return max_distance + 1

    return d[la + 1][lb + 1]


def soundex(word: str) -> str:
    """Return classic 4-character American Soundex code (or '' for non-alpha)."""
    cleaned = re.sub(r"[^a-z]", "", word.lower())
    if not cleaned:
        return ""
    first = cleaned[0].upper()
    digits: list[str] = []
    prev = _SOUNDEX_MAP.get(cleaned[0], "")
    for ch in cleaned[1:]:
        if ch in ("h", "w"):
            # Classic American Soundex: H and W are transparent and do not separate identical codes.
            continue
        code = _SOUNDEX_MAP.get(ch, "")
        if code and code != prev:
            digits.append(code)
        prev = code
        if len(digits) == 3:
            break
    return (first + "".join(digits) + "000")[:4]


def phonetic_key(word: str) -> str:
    """Soundex with lightweight English leading-digraph normalization (ph->f, kn->n, wr->r)."""
    w = re.sub(r"[^a-z]", "", word.lower())
    if not w:
        return ""
    for src, dst in (("ph", "f"), ("kn", "n"), ("gn", "n"), ("wr", "r"), ("wh", "w")):
        if w.startswith(src):
            w = dst + w[len(src):]
            break
    w = w.replace("ph", "f").replace("ght", "t")
    return soundex(w)


def generate_deletes(word: str, *, max_distance: int = 2, prefix_length: int = 7) -> set[str]:
    """Generate delete-only edits up to ``max_distance`` on ``word[:prefix_length]``."""
    base = word.lower()[:prefix_length]
    deletes: set[str] = set()
    if max_distance <= 0 or not base:
        return deletes
    frontier: set[str] = {base}
    for _ in range(max_distance):
        next_frontier: set[str] = set()
        for item in frontier:
            if len(item) <= 1:
                continue
            for idx in range(len(item)):
                deleted = item[:idx] + item[idx + 1:]
                if deleted not in deletes:
                    deletes.add(deleted)
                    next_frontier.add(deleted)
        frontier = next_frontier
        if not frontier:
            break
    return deletes


def should_skip_token(token: str, *, allow_capitalized: bool = False) -> str | None:
    """Return a skip reason for tokens that spelling suggestion must not touch."""
    raw = token.strip()
    if not raw:
        return "empty"
    if _URL_RE.search(raw):
        return "url_or_email"
    if any(ch.isdigit() for ch in raw):
        return "numeric"
    if "'" in raw:
        return "contraction"
    if _CODE_IDENT_RE.search(raw):
        return "code_identifier"
    if not _ALPHA_WORD_RE.fullmatch(raw):
        return "non_alphabetic"
    if not allow_capitalized and raw[0].isupper():
        return "proper_noun_or_capitalized"
    return None


@dataclass(frozen=True)
class SpellingSuggestion:
    """One ranked, auditable spelling candidate (never silently applied)."""

    word: str
    distance: int
    method: str  # "exact" | "symspell_delete" | "phonetic"
    frequency: int = 1
    context_surprisal_bits: float | None = None
    evidence: str = "spelling_suggestion"

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _rank_with_context(
    candidates: list[SpellingSuggestion],
    engine: Any | None,
    history: Iterable[str] | None,
) -> list[SpellingSuggestion]:
    """Optionally attach exact ``FactorialLogicEngine`` surprisal ``-log2 P(w | ctx)``."""
    if engine is None or history is None:
        return candidates
    hist_list = list(history)
    pred = engine.predict_distribution(hist_list)
    scored: list[SpellingSuggestion] = []
    for cand in candidates:
        scored.append(
            SpellingSuggestion(
                word=cand.word,
                distance=cand.distance,
                method=cand.method,
                frequency=cand.frequency,
                context_surprisal_bits=round(pred.surprisal_of(cand.word), 4),
                evidence=cand.evidence,
            )
        )
    # Primary: edit distance; secondary: lower surprisal (more predictable in context); tertiary: frequency.
    scored.sort(
        key=lambda s: (
            s.distance,
            s.context_surprisal_bits if s.context_surprisal_bits is not None else float("inf"),
            -s.frequency,
            s.word,
        )
    )
    return scored


class SymSpellIndex:
    """In-memory pure-Python symmetric delete + phonetic suggestion index."""

    def __init__(self, *, max_distance: int = 2, prefix_length: int = 7) -> None:
        if not 1 <= max_distance <= 3:
            raise ValueError("max_distance must be between 1 and 3")
        self.max_distance = max_distance
        self.prefix_length = prefix_length
        self._words: dict[str, int] = {}
        self._deletes: dict[str, set[str]] = {}
        self._phonetic: dict[str, set[str]] = {}

    def build(self, words: Iterable[str] | dict[str, int]) -> int:
        """Populate the index from an iterable of words or a ``{word: frequency}`` mapping."""
        self._words.clear()
        self._deletes.clear()
        self._phonetic.clear()
        items = words.items() if isinstance(words, dict) else ((w, 1) for w in words)
        for raw_word, freq in items:
            word = str(raw_word).strip().lower()
            if not word or not _ALPHA_WORD_RE.fullmatch(word):
                continue
            prev = self._words.get(word, 0)
            self._words[word] = max(prev, int(freq))
            if prev > 0:
                continue
            pk = word[: self.prefix_length]
            self._deletes.setdefault(pk, set()).add(word)
            for key in generate_deletes(word, max_distance=self.max_distance, prefix_length=self.prefix_length):
                self._deletes.setdefault(key, set()).add(word)
            ph = phonetic_key(word)
            if ph:
                self._phonetic.setdefault(ph, set()).add(word)
        return len(self._words)

    def __contains__(self, word: str) -> bool:
        return word.strip().lower() in self._words

    def suggest(
        self,
        word: str,
        *,
        max_distance: int | None = None,
        max_results: int = 5,
        include_phonetic: bool = True,
        engine: Any | None = None,
        history: Iterable[str] | None = None,
    ) -> list[SpellingSuggestion]:
        """Return ranked candidate corrections for a lowercase alphabetic word."""
        query = word.strip().lower()
        dist_cap = self.max_distance if max_distance is None else min(max_distance, self.max_distance)
        if not query:
            return []
        if query in self._words:
            return [SpellingSuggestion(word=query, distance=0, method="exact", frequency=self._words[query])]

        lookup_keys = {query[: self.prefix_length]}
        lookup_keys.update(
            generate_deletes(query, max_distance=dist_cap, prefix_length=self.prefix_length)
        )
        candidates: dict[str, tuple[int, str]] = {}
        for key in lookup_keys:
            for cand in self._deletes.get(key, ()):
                if cand in candidates:
                    continue
                d = damerau_levenshtein(query, cand, max_distance=dist_cap)
                if d <= dist_cap:
                    candidates[cand] = (d, "symspell_delete")

        if include_phonetic and len(candidates) < max_results:
            ph = phonetic_key(query)
            if ph:
                # Allow slightly wider edit distance for phonetic matches (e.g. 'fantom' -> 'phantom').
                ph_cap = max(dist_cap + 1, 3)
                for cand in self._phonetic.get(ph, ()):
                    if cand in candidates:
                        continue
                    d = damerau_levenshtein(query, cand, max_distance=ph_cap)
                    if d <= ph_cap:
                        candidates[cand] = (d, "phonetic")

        ranked = [
            SpellingSuggestion(
                word=cand,
                distance=dist,
                method=method,
                frequency=self._words.get(cand, 1),
            )
            for cand, (dist, method) in candidates.items()
        ]
        ranked.sort(key=lambda s: (s.distance, -s.frequency, s.word))
        ranked = _rank_with_context(ranked, engine, history)
        return ranked[: max(1, int(max_results))]


def has_sqlite_delete_index(conn: sqlite3.Connection) -> bool:
    """Return True if ``conn`` contains the SymSpell ``spell_deletes`` + ``spell_words`` tables."""
    row = conn.execute(
        "SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name IN ('spell_words', 'spell_deletes')"
    ).fetchone()
    return bool(row and row[0] == 2)


def build_sqlite_delete_index(
    conn: sqlite3.Connection,
    words: Iterable[str] | dict[str, int],
    *,
    max_distance: int = 2,
    prefix_length: int = 7,
) -> dict[str, int]:
    """Build portable SQLite ``spell_words`` and ``spell_deletes`` tables (no spellfix1 needed)."""
    conn.execute("DROP TABLE IF EXISTS spell_deletes")
    conn.execute("DROP TABLE IF EXISTS spell_words")
    conn.execute(
        "CREATE TABLE spell_words ("
        "word TEXT PRIMARY KEY, freq INTEGER NOT NULL, phonetic TEXT NOT NULL)"
    )
    conn.execute(
        "CREATE TABLE spell_deletes ("
        "del_key TEXT NOT NULL, word TEXT NOT NULL)"
    )

    items = words.items() if isinstance(words, dict) else ((w, 1) for w in words)
    seen: dict[str, int] = {}
    for raw_word, freq in items:
        w = str(raw_word).strip().lower()
        if not w or not _ALPHA_WORD_RE.fullmatch(w):
            continue
        if w not in seen or int(freq) > seen[w]:
            seen[w] = int(freq)

    word_rows: list[tuple[str, int, str]] = []
    del_rows: list[tuple[str, str]] = []
    for w, freq in seen.items():
        word_rows.append((w, freq, phonetic_key(w)))
        keys = {w[:prefix_length]}
        keys.update(generate_deletes(w, max_distance=max_distance, prefix_length=prefix_length))
        for k in keys:
            del_rows.append((k, w))
        if len(del_rows) >= 10000:
            conn.executemany("INSERT INTO spell_deletes VALUES (?, ?)", del_rows)
            del_rows.clear()
    if word_rows:
        conn.executemany("INSERT OR REPLACE INTO spell_words VALUES (?, ?, ?)", word_rows)
    if del_rows:
        conn.executemany("INSERT INTO spell_deletes VALUES (?, ?)", del_rows)
    conn.execute("CREATE INDEX idx_spell_del_key ON spell_deletes(del_key)")
    conn.execute("CREATE INDEX idx_spell_phonetic ON spell_words(phonetic)")
    conn.commit()
    return {"words_indexed": len(seen)}


def suggest_from_sqlite(
    conn: sqlite3.Connection,
    word: str,
    *,
    max_distance: int = 2,
    prefix_length: int = 7,
    max_results: int = 5,
    include_phonetic: bool = True,
    engine: Any | None = None,
    history: Iterable[str] | None = None,
) -> list[SpellingSuggestion]:
    """Query a disk-backed SQLite ``spell_deletes`` + ``spell_words`` index read-only."""
    query = word.strip().lower()
    if not query:
        return []
    exact = conn.execute("SELECT word, freq FROM spell_words WHERE word = ?", (query,)).fetchone()
    if exact is not None:
        return [SpellingSuggestion(word=exact[0], distance=0, method="exact", frequency=int(exact[1]))]

    keys = sorted({query[:prefix_length]} | generate_deletes(query, max_distance=max_distance, prefix_length=prefix_length))
    candidates: dict[str, tuple[int, str, int]] = {}
    for start in range(0, len(keys), 250):
        chunk = keys[start: start + 250]
        placeholders = ",".join("?" for _ in chunk)
        rows = conn.execute(
            f"SELECT DISTINCT d.word, w.freq FROM spell_deletes d "
            f"JOIN spell_words w ON w.word = d.word "
            f"WHERE d.del_key IN ({placeholders})",
            chunk,
        ).fetchall()
        for cand, freq in rows:
            if cand in candidates:
                continue
            d = damerau_levenshtein(query, cand, max_distance=max_distance)
            if d <= max_distance:
                candidates[cand] = (d, "symspell_delete", int(freq))

    if include_phonetic and len(candidates) < max_results:
        ph = phonetic_key(query)
        if ph:
            ph_cap = max(max_distance + 1, 3)
            rows = conn.execute(
                "SELECT word, freq FROM spell_words WHERE phonetic = ? LIMIT 100",
                (ph,),
            ).fetchall()
            for cand, freq in rows:
                if cand in candidates:
                    continue
                d = damerau_levenshtein(query, cand, max_distance=ph_cap)
                if d <= ph_cap:
                    candidates[cand] = (d, "phonetic", int(freq))

    ranked = [
        SpellingSuggestion(word=cand, distance=dist, method=method, frequency=freq)
        for cand, (dist, method, freq) in candidates.items()
    ]
    ranked.sort(key=lambda s: (s.distance, -s.frequency, s.word))
    ranked = _rank_with_context(ranked, engine, history)
    return ranked[: max(1, int(max_results))]
