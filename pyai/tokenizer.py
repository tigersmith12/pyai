"""Configurable pure-Python tokenizer and explicit symbolic predicate layer.

Supports three tokenization modes:
- ``char``: individual characters (lossless reconstruction).
- ``word``: word, number, punctuation, and newline tokens.
- ``structural``: operators, delimiters, strings, numbers, identifiers, and
  indentation/newlines for structured text, configs, or source-like streams.

Predicates are immutable, hashable, human-readable logical tests evaluated
against the active context window. Canonicalization performs provably sound
deduplication (commutativity, idempotence, double-negation elimination,
exact->class and exact->negated-other entailment) and detects logical
contradictions (UNSAT) before counting occurrences.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
import re
from typing import Iterable, Sequence

BOS_TOKEN = "<BOS>"
UNK_TOKEN = "<UNK>"

_WORD_RE = re.compile(r"[A-Za-z0-9_]+|\n|[^\sA-Za-z0-9_]")
_STRUCTURAL_RE = re.compile(
    r"""
    "(?:\\.|[^"\\])*"           # double-quoted string
    | '(?:\\.|[^'\\])*'         # single-quoted string
    | ==|!=|<=|>=|->|=>|::|//|\*\*|&&|\|\|  # multi-char operators
    | [A-Za-z_][A-Za-z0-9_]*    # identifier / keyword
    | \d+(?:\.\d+)?             # integer or decimal literal
    | \n                        # newline boundary
    | [^\sA-Za-z0-9_]           # single punctuation / delimiter / operator
    """,
    re.VERBOSE,
)

_OPEN_DELIMS = frozenset("([{<")
_CLOSE_DELIMS = frozenset(")]}>")
_OPERATORS = frozenset({
    "+", "-", "*", "/", "%", "=", "==", "!=", "<", ">", "<=", ">=",
    "->", "=>", "::", "//", "**", "&&", "||", "&", "|", "^", "~",
})
_PUNCT = frozenset({".", ",", ":", ";", "!", "?", "@", "#", "$", "\\", "`"})


def classify_token(token: str) -> str:
    """Assign an explicit, deterministic symbolic token class."""
    if token == BOS_TOKEN:
        return "BOS"
    if token == UNK_TOKEN:
        return "UNK"
    if token == "\n":
        return "NL"
    if token.isspace():
        return "WS"
    if token in _OPEN_DELIMS:
        return "OPEN_DELIM"
    if token in _CLOSE_DELIMS:
        return "CLOSE_DELIM"
    if token in _OPERATORS:
        return "OP"
    if (len(token) >= 2 and token[0] == token[-1] and token[0] in ("'", '"')):
        return "STR"
    if re.fullmatch(r"\d+(?:\.\d+)?", token):
        return "NUM"
    if len(token) == 1 and token in _PUNCT:
        return "PUNCT"
    if token.isalpha():
        if token.isupper():
            return "UPPER"
        if token.islower():
            return "LOWER"
        if token.istitle():
            return "TITLE"
        return "ALPHA"
    if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", token):
        return "IDENT"
    return "OTHER"


class Tokenizer:
    """Configurable non-neural tokenizer for char, word, or structural streams."""

    MODES = ("char", "word", "structural")

    def __init__(self, mode: str = "word") -> None:
        if mode not in self.MODES:
            raise ValueError(f"Unsupported tokenizer mode {mode!r}; expected one of {self.MODES}")
        self.mode = mode

    def tokenize(self, text: str) -> list[str]:
        """Split text into deterministic symbolic tokens."""
        if not text:
            return []
        if self.mode == "char":
            return list(text)
        if self.mode == "word":
            return _WORD_RE.findall(text)
        return _STRUCTURAL_RE.findall(text)

    def detokenize(self, tokens: Sequence[str]) -> str:
        """Render tokens back into readable text for the configured mode."""
        if not tokens:
            return ""
        if self.mode == "char":
            return "".join(tokens)

        parts: list[str] = []
        no_space_before = frozenset({".", ",", ":", ";", "!", "?", ")", "]", "}", "\n"})
        no_space_after = frozenset({"(", "[", "{", "\n"})
        for i, tok in enumerate(tokens):
            if i == 0:
                parts.append(tok)
                continue
            prev = tokens[i - 1]
            if tok in no_space_before or prev in no_space_after:
                parts.append(tok)
            else:
                parts.append(" " + tok)
        return "".join(parts)


def _token_at(context: Sequence[str], offset: int) -> str:
    """Return token at negative offset (e.g. -1 is most recent), or BOS_TOKEN."""
    if offset >= 0:
        raise ValueError(f"Context offset must be negative, got {offset}")
    if -offset > len(context):
        return BOS_TOKEN
    return context[offset]


@dataclass(frozen=True)
class Predicate:
    """Explicit, inspectable logical predicate evaluated over a context window.

    Supported kinds:
    - ``exact``:      args = (offset, token)
                      True iff token at ``offset`` equals ``token``.
    - ``class``:      args = (offset, class_name)
                      True iff classify_token(context[offset]) == ``class_name``.
    - ``offset_eq``:  args = (offset_a, offset_b) with offset_a > offset_b
                      True iff context[offset_a] == context[offset_b].
    - ``pos_mod``:    args = (modulus, remainder)
                      True iff current absolute position satisfies pos % modulus == remainder.
    - ``cycle``:      args = (period, repeats)
                      True iff the tail repeats a block of length ``period`` for
                      ``repeats`` consecutive blocks (e.g. ABAB -> period=2, repeats=2).
    - ``negation``:   args = (inner_predicate,)
                      True iff inner_predicate evaluates to False.
    """

    kind: str
    args: tuple[object, ...]

    def __post_init__(self) -> None:
        valid = {"exact", "class", "offset_eq", "pos_mod", "cycle", "negation"}
        if self.kind not in valid:
            raise ValueError(f"Unknown predicate kind {self.kind!r}")
        if self.kind == "negation":
            if len(self.args) != 1 or not isinstance(self.args[0], Predicate):
                raise ValueError("Negation predicate must wrap exactly one Predicate.")

    @property
    def key(self) -> str:
        """Canonical, deterministic string key for hashing and inspection."""
        if self.kind == "exact":
            offset, token = self.args
            return f"exact({offset})={token!r}"
        if self.kind == "class":
            offset, cls_name = self.args
            return f"class({offset})={cls_name}"
        if self.kind == "offset_eq":
            off_a, off_b = self.args
            return f"offset_eq({off_a},{off_b})"
        if self.kind == "pos_mod":
            mod, rem = self.args
            return f"pos_mod({mod})=={rem}"
        if self.kind == "cycle":
            period, repeats = self.args
            return f"cycle(p={period},r={repeats})"
        inner = self.args[0]
        assert isinstance(inner, Predicate)
        return f"not({inner.key})"

    def evaluate(self, context: Sequence[str], position: int | None = None) -> bool:
        """Evaluate this predicate deterministically on the active context window."""
        if self.kind == "exact":
            offset, token = self.args
            return _token_at(context, int(offset)) == token
        if self.kind == "class":
            offset, cls_name = self.args
            return classify_token(_token_at(context, int(offset))) == cls_name
        if self.kind == "offset_eq":
            off_a, off_b = self.args
            return _token_at(context, int(off_a)) == _token_at(context, int(off_b))
        if self.kind == "pos_mod":
            if position is None:
                return False
            mod, rem = self.args
            return (position % int(mod)) == int(rem)
        if self.kind == "cycle":
            period, repeats = int(self.args[0]), int(self.args[1])
            needed = period * repeats
            if period <= 0 or repeats < 2 or len(context) < needed:
                return False
            tail = context[-period:]
            for block in range(2, repeats + 1):
                start = -period * block
                end = -period * (block - 1)
                if list(context[start:end]) != list(tail):
                    return False
            return True
        inner = self.args[0]
        assert isinstance(inner, Predicate)
        return not inner.evaluate(context, position)


def exact_pred(offset: int, token: str) -> Predicate:
    return Predicate("exact", (offset, token))


def class_pred(offset: int, class_name: str) -> Predicate:
    return Predicate("class", (offset, class_name))


def offset_eq_pred(offset_a: int, offset_b: int) -> Predicate:
    if offset_a == offset_b:
        raise ValueError("offset_eq requires two distinct offsets.")
    high, low = (offset_a, offset_b) if offset_a > offset_b else (offset_b, offset_a)
    return Predicate("offset_eq", (high, low))


def pos_mod_pred(modulus: int, remainder: int) -> Predicate:
    if modulus < 2:
        raise ValueError("pos_mod requires modulus >= 2.")
    return Predicate("pos_mod", (modulus, remainder % modulus))


def cycle_pred(period: int, repeats: int = 2) -> Predicate:
    if period < 1 or repeats < 2:
        raise ValueError("cycle requires period >= 1 and repeats >= 2.")
    return Predicate("cycle", (period, repeats))


def negate_pred(predicate: Predicate) -> Predicate:
    """Create a negated predicate, automatically eliminating double negation."""
    if predicate.kind == "negation":
        inner = predicate.args[0]
        assert isinstance(inner, Predicate)
        return inner
    return Predicate("negation", (predicate,))


def _normalize_single(predicate: Predicate) -> Predicate:
    """Apply sound single-predicate canonicalization rules."""
    cur = predicate
    while cur.kind == "negation":
        inner = cur.args[0]
        assert isinstance(inner, Predicate)
        if inner.kind == "negation":
            cur = inner.args[0]  # type: ignore[assignment]
        else:
            break
    if cur.kind == "offset_eq":
        a, b = int(cur.args[0]), int(cur.args[1])
        if b > a:
            cur = Predicate("offset_eq", (b, a))
    return cur


def canonicalize_predicates(predicates: Iterable[Predicate]) -> tuple[Predicate, ...] | None:
    """Canonicalize a conjunction of predicates or return None if contradictory (UNSAT).

    Sound normalizations applied:
    1. Double-negation elimination: not(not(P)) -> P.
    2. Set idempotence & commutativity: deduplicate and sort by canonical key.
    3. Exact-match contradiction detection: exact(o, a) & exact(o, b) with a != b -> UNSAT.
    4. Direct complement detection: P & not(P) -> UNSAT.
    5. Class contradiction detection: two distinct classes at same offset -> UNSAT;
       exact(o, tok) & class(o, c) with classify_token(tok) != c -> UNSAT.
    6. Entailment reduction:
       - exact(o, tok) entails class(o, classify_token(tok)) (drop the weaker class test).
       - exact(o, tok) entails not(exact(o, other)) for other != tok (drop the weaker negation).
       - exact(o, tok) entails not(class(o, c)) for c != classify_token(tok).
       - exact(a, t) & exact(b, t) entails offset_eq(a, b) (drop the redundant relation).
       - exact(a, t1) & exact(b, t2) with t1 != t2 contradicts offset_eq(a, b) -> UNSAT.
       - pos_mod(m, r1) & pos_mod(m, r2) with r1 != r2 -> UNSAT.
    """
    unique = {_normalize_single(p) for p in predicates}
    if not unique:
        return ()

    exact_at: dict[int, str] = {}
    class_at: dict[int, str] = {}
    pos_mods: dict[int, int] = {}
    negated: set[Predicate] = set()
    positives: set[Predicate] = set()

    for pred in unique:
        if pred.kind == "negation":
            inner = pred.args[0]
            assert isinstance(inner, Predicate)
            negated.add(inner)
        else:
            positives.add(pred)

    # Direct contradiction: P and not(P).
    if positives & negated:
        return None

    for pred in positives:
        if pred.kind == "exact":
            off, tok = int(pred.args[0]), str(pred.args[1])
            if off in exact_at and exact_at[off] != tok:
                return None
            exact_at[off] = tok
        elif pred.kind == "class":
            off, cls_name = int(pred.args[0]), str(pred.args[1])
            if off in class_at and class_at[off] != cls_name:
                return None
            class_at[off] = cls_name
        elif pred.kind == "pos_mod":
            mod, rem = int(pred.args[0]), int(pred.args[1])
            for existing_mod, existing_rem in pos_mods.items():
                divisor = math.gcd(mod, existing_mod)
                if (rem - existing_rem) % divisor != 0:
                    return None
            pos_mods[mod] = rem

    # Cross-check exact vs class and offset_eq.
    for off, tok in exact_at.items():
        if off in class_at and classify_token(tok) != class_at[off]:
            return None
    for pred in positives:
        if pred.kind == "offset_eq":
            off_a, off_b = int(pred.args[0]), int(pred.args[1])
            if off_a in exact_at and off_b in exact_at and exact_at[off_a] != exact_at[off_b]:
                return None
            if off_a in class_at and off_b in class_at and class_at[off_a] != class_at[off_b]:
                return None
    for inner in negated:
        if inner.kind == "exact":
            off, tok = int(inner.args[0]), str(inner.args[1])
            if off in exact_at and exact_at[off] == tok:
                return None
        elif inner.kind == "class":
            off, cls_name = int(inner.args[0]), str(inner.args[1])
            if off in exact_at and classify_token(exact_at[off]) == cls_name:
                return None
            if off in class_at and class_at[off] == cls_name:
                return None
        elif inner.kind == "offset_eq":
            off_a, off_b = int(inner.args[0]), int(inner.args[1])
            if off_a in exact_at and off_b in exact_at and exact_at[off_a] == exact_at[off_b]:
                return None

    # Drop strictly entailed (logically redundant) predicates.
    reduced: list[Predicate] = []
    for pred in unique:
        if pred.kind == "class":
            off = int(pred.args[0])
            if off in exact_at:
                continue
        elif pred.kind == "offset_eq":
            off_a, off_b = int(pred.args[0]), int(pred.args[1])
            if off_a in exact_at and off_b in exact_at:
                continue
        elif pred.kind == "negation":
            inner = pred.args[0]
            assert isinstance(inner, Predicate)
            if inner.kind == "exact":
                off, tok = int(inner.args[0]), str(inner.args[1])
                if off in exact_at and exact_at[off] != tok:
                    continue
                if off in class_at and classify_token(tok) != class_at[off]:
                    continue
            elif inner.kind == "class":
                off, cls_name = int(inner.args[0]), str(inner.args[1])
                if off in exact_at and classify_token(exact_at[off]) != cls_name:
                    continue
                if off in class_at and class_at[off] != cls_name:
                    continue
            elif inner.kind == "offset_eq":
                off_a, off_b = int(inner.args[0]), int(inner.args[1])
                if off_a in exact_at and off_b in exact_at and exact_at[off_a] != exact_at[off_b]:
                    continue
        reduced.append(pred)

    reduced.sort(key=lambda p: p.key)
    return tuple(reduced)


def state_hash(predicates: Sequence[Predicate]) -> str:
    """Return a deterministic, cross-run stable hash for canonical predicates."""
    if not predicates:
        return "ROOT"
    payload = " && ".join(p.key for p in predicates).encode("utf-8")
    return hashlib.blake2b(payload, digest_size=8).hexdigest()


def format_rule(predicates: Sequence[Predicate]) -> str:
    """Human-readable logical rule representation for traces and audits."""
    if not predicates:
        return "TRUE (order-0 prior)"
    return " AND ".join(p.key for p in predicates)
