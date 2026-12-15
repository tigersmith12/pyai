"""Factorial Logic Tree / DAG with Shannon entropy-gain and MDL pruning.

Constructs a deterministic, non-neural sequence prediction DAG by evaluating
ordered permutations and causal chains of symbolic context predicates up to
depth ``max_depth``:

- **DAG State Deduplication:** Canonicalizes equivalent logical states via
  stable hashes so distinct factorial orderings (e.g. ``P1 -> P2`` and
  ``P2 -> P1``) share a single node and subtree rather than recomputing
  redundant branches.
- **Entropy-Gain Pruning:** At depth ``d > 1``, prunes any branch whose
  conditional entropy drop ``Delta H = H_parent - H_child`` is below
  ``min_entropy_gain``.
- **MDL Gate:** Retains a deeper rule branch for inference only when
  ``Delta Data Bits > Delta Rule Storage Bits`` (exact two-part code savings
  measured on the child's own sample set).
- **Deterministic Beam Pruning:** Caps frontier expansion per level at width
  ``beam_width``, ranked by lowest ``conditional_entropy + model_bits / N``.
- **Hierarchical Backoff Solver:** Traverses from the deepest matching active
  DAG rule down to the order-0 prior with interpolated Witten-Bell escape
  smoothing (or add-alpha Laplace smoothing).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, field
import heapq
import json
import math
import time
from typing import Mapping, Sequence

from .entropy import (
    cross_entropy_bits,
    delta_data_bits,
    distribution_entropy,
    empirical_data_bits,
    information_gain,
    normalize_distribution,
    perplexity,
    rule_storage_bits,
    shannon_entropy,
    smooth_laplace,
    smooth_witten_bell,
    split_information_gain,
    surprisal_bits,
)
from .tokenizer import (
    BOS_TOKEN,
    UNK_TOKEN,
    Predicate,
    Tokenizer,
    canonicalize_predicates,
    class_pred,
    cycle_pred,
    exact_pred,
    format_rule,
    negate_pred,
    offset_eq_pred,
    pos_mod_pred,
    state_hash,
)


@dataclass(frozen=True)
class EngineConfig:
    """Configuration controlling factorial search, pruning, and smoothing."""

    max_depth: int = 4
    beam_width: int = 48
    min_entropy_gain: float = 0.05
    min_support: int = 2
    context_window: int = 6
    max_predicates: int = 96
    use_mdl_gate: bool = True
    use_dag_dedup: bool = True
    use_bitmask_dedup: bool = False
    use_entropy_pruning: bool = True
    entropy_gate_mode: str = "branch"
    use_beam_pruning: bool = True
    prefer_specialized_match: bool = False
    smoothing: str = "witten-bell"
    laplace_alpha: float = 1.0
    max_nodes: int | None = None
    include_classes: bool = True
    include_offsets: bool = True
    include_cycles: bool = True
    include_position_mod: bool = True
    include_negations: bool = True

    def __post_init__(self) -> None:
        if self.max_depth < 0:
            raise ValueError("max_depth must be >= 0")
        if self.beam_width < 1:
            raise ValueError("beam_width must be >= 1")
        if self.min_support < 1:
            raise ValueError("min_support must be >= 1")
        if self.context_window < 1:
            raise ValueError("context_window must be >= 1")
        if self.max_predicates < 1:
            raise ValueError("max_predicates must be >= 1")
        if self.entropy_gate_mode not in ("branch", "partition", "either"):
            raise ValueError(
                f"Unsupported entropy_gate_mode {self.entropy_gate_mode!r}; use 'branch', 'partition', or 'either'"
            )
        if self.smoothing not in ("witten-bell", "laplace"):
            raise ValueError(f"Unsupported smoothing {self.smoothing!r}; use 'witten-bell' or 'laplace'")
        if self.laplace_alpha <= 0.0:
            raise ValueError("laplace_alpha must be > 0")
        if self.max_nodes is not None and self.max_nodes < 1:
            raise ValueError("max_nodes must be >= 1 when set")


@dataclass
class LogicNode:
    """One symbolic state node inside the factorial logic DAG (or unpruned tree)."""

    state_id: str
    predicates: tuple[Predicate, ...]
    depth: int
    counts: Counter[str]
    total: int
    entropy_bits: float
    parent_entropy_bits: float
    entropy_gain_bits: float
    split_gain_bits: float
    data_bits: float
    model_bits: float
    mdl_total_bits: float
    mdl_delta_data_bits: float
    mdl_delta_rule_bits: float
    mdl_gain_bits: float
    beam_score: float
    active_for_inference: bool
    parents: list[str] = field(default_factory=list)
    children: list[str] = field(default_factory=list)
    alias_count: int = 1

    def summary(self) -> "NodeSummary":
        return NodeSummary(
            state_id=self.state_id,
            rule=format_rule(self.predicates),
            depth=self.depth,
            total=self.total,
            distinct_outcomes=len(self.counts),
            entropy_bits=round(self.entropy_bits, 6),
            parent_entropy_bits=round(self.parent_entropy_bits, 6),
            entropy_gain_bits=round(self.entropy_gain_bits, 6),
            split_gain_bits=round(self.split_gain_bits, 6),
            data_bits=round(self.data_bits, 6),
            model_bits=round(self.model_bits, 6),
            mdl_total_bits=round(self.mdl_total_bits, 6),
            mdl_delta_data_bits=round(self.mdl_delta_data_bits, 6),
            mdl_delta_rule_bits=round(self.mdl_delta_rule_bits, 6),
            mdl_gain_bits=round(self.mdl_gain_bits, 6),
            alias_count=self.alias_count,
            active_for_inference=self.active_for_inference,
        )


@dataclass(frozen=True)
class NodeSummary:
    """Immutable, JSON-serializable snapshot of a DAG node's bit accounting."""

    state_id: str
    rule: str
    depth: int
    total: int
    distinct_outcomes: int
    entropy_bits: float
    parent_entropy_bits: float
    entropy_gain_bits: float
    split_gain_bits: float
    data_bits: float
    model_bits: float
    mdl_total_bits: float
    mdl_delta_data_bits: float
    mdl_delta_rule_bits: float
    mdl_gain_bits: float
    alias_count: int
    active_for_inference: bool


@dataclass(frozen=True)
class TrainingStats:
    """Full audit counters produced during factorial DAG construction."""

    tokens_seen: int
    vocab_size: int
    predicate_catalog_size: int
    max_depth_reached: int
    nodes_created: int
    active_rule_nodes: int
    candidates_evaluated: int
    dag_dedup_hits: int
    bitmask_dedup_hits: int
    predicate_aliases_merged: int
    pruned_contradiction: int
    pruned_redundant: int
    pruned_support: int
    pruned_entropy: int
    pruned_mdl: int
    pruned_beam: int
    hit_node_cap: bool
    fit_time_ms: float
    root_entropy_bits: float
    theoretical_unpruned_bound: int

    @property
    def pruned_total(self) -> int:
        return (
            self.pruned_contradiction
            + self.pruned_redundant
            + self.pruned_support
            + self.pruned_entropy
            + self.pruned_mdl
            + self.pruned_beam
        )

    def to_dict(self) -> dict[str, object]:
        data = asdict(self)
        data["pruned_total"] = self.pruned_total
        return data


@dataclass(frozen=True)
class PredictionResult:
    """Next-symbol probability distribution paired with exact logic trace."""

    distribution: dict[str, float]
    winning_node: NodeSummary
    backoff_chain: tuple[NodeSummary, ...]
    predictive_entropy_bits: float
    escape_weight: float
    matching_nodes_count: int
    pruned_branches_total: int
    dag_dedup_hits: int
    smoothing: str

    def surprisal_of(self, token: str) -> float:
        """Exact surprisal -log2 P(token) using <UNK> fallback for unseen symbols."""
        if token in self.distribution:
            return surprisal_bits(self.distribution[token])
        return surprisal_bits(self.distribution[UNK_TOKEN])

    def probability_of(self, token: str) -> float:
        return self.distribution.get(token, self.distribution[UNK_TOKEN])

    def top_candidates(self, k: int = 5) -> list[tuple[str, float]]:
        ranked = sorted(self.distribution.items(), key=lambda kv: (-kv[1], kv[0]))
        return ranked[: max(1, k)]

    def to_dict(self) -> dict[str, object]:
        return {
            "winning_node": asdict(self.winning_node),
            "backoff_chain": [asdict(node) for node in self.backoff_chain],
            "predictive_entropy_bits": round(self.predictive_entropy_bits, 6),
            "escape_weight": round(self.escape_weight, 6),
            "matching_nodes_count": self.matching_nodes_count,
            "pruned_branches_total": self.pruned_branches_total,
            "dag_dedup_hits": self.dag_dedup_hits,
            "smoothing": self.smoothing,
            "top_candidates": [
                {"token": tok, "probability": round(prob, 6)}
                for tok, prob in self.top_candidates(8)
            ],
        }


@dataclass(frozen=True)
class SequenceEvaluation:
    """Cross-entropy and compression metrics computed on a held-out token stream."""

    token_count: int
    total_bits: float
    cross_entropy_bits: float
    perplexity: float
    uniform_bits_per_token: float
    compression_ratio: float
    unknown_token_count: int
    mean_depth: float
    per_token_surprisal: tuple[float, ...]

    def to_dict(self) -> dict[str, object]:
        data = asdict(self)
        data["per_token_surprisal"] = [round(v, 5) for v in self.per_token_surprisal[:32]]
        return data


def _factorial_permutation_sum(catalog_size: int, max_depth: int) -> int:
    """Exact theoretical sum_{d=0}^{D} P(M, d) of ordered permutations."""
    total = 1
    perm = 1
    limit = min(catalog_size, max_depth)
    for d in range(1, limit + 1):
        perm *= catalog_size - d + 1
        total += perm
    return total


def _counts_from_mask(mask: int, targets: Sequence[str]) -> Counter[str]:
    """Collect target symbol counts over set bit indices of ``mask``."""
    counts: Counter[str] = Counter()
    remaining = mask
    while remaining:
        lsb = remaining & -remaining
        counts[targets[lsb.bit_length() - 1]] += 1
        remaining ^= lsb
    return counts


_PREDICATE_KIND_PRIORITY: dict[str, int] = {
    "exact": 0,
    "class": 1,
    "offset_eq": 2,
    "cycle": 3,
    "pos_mod": 4,
    "negation": 5,
}


def _passes_entropy_gate(
    mode: str,
    branch_gain_bits: float,
    split_gain_bits: float,
    min_entropy_gain: float,
) -> bool:
    """Check whether a deeper branch passes the configured entropy-gain gate."""
    if mode == "branch":
        return branch_gain_bits >= min_entropy_gain
    if mode == "partition":
        return split_gain_bits >= min_entropy_gain
    return branch_gain_bits >= min_entropy_gain or split_gain_bits >= min_entropy_gain


class FactorialLogicEngine:
    """Deterministic entropy-driven factorial logic DAG sequence engine."""

    def __init__(
        self,
        config: EngineConfig | None = None,
        tokenizer: Tokenizer | None = None,
    ) -> None:
        self.config = config or EngineConfig()
        self.tokenizer = tokenizer or Tokenizer("word")
        self.nodes: dict[str, LogicNode] = {}
        self.root_id: str = "ROOT"
        self.vocabulary: tuple[str, ...] = ()
        self._vocab_set: frozenset[str] = frozenset()
        self._nodes_by_depth: dict[int, list[LogicNode]] = {}
        self._predicates: tuple[Predicate, ...] = ()
        self.predicate_aliases: dict[str, tuple[str, ...]] = {}
        self.stats: TrainingStats | None = None
        self._fitted = False

    @property
    def is_fitted(self) -> bool:
        return self._fitted

    def _build_examples(
        self,
        tokens: Sequence[str],
    ) -> tuple[list[tuple[str, ...]], list[int], list[str]]:
        """Create aligned (context_window, absolute_pos, target_token) examples."""
        window = self.config.context_window
        contexts: list[tuple[str, ...]] = []
        positions: list[int] = []
        targets: list[str] = []
        for idx, target in enumerate(tokens):
            start = max(0, idx - window)
            ctx = tuple(tokens[start:idx])
            contexts.append(ctx)
            positions.append(idx)
            targets.append(target)
        return contexts, positions, targets

    def _build_predicate_catalog(
        self,
        contexts: Sequence[tuple[str, ...]],
        positions: Sequence[int],
        targets: Sequence[str],
    ) -> tuple[list[tuple[Predicate, int]], int, dict[str, tuple[str, ...]]]:
        """Enumerate and deterministically select candidate predicates with bitmasks.

        When ``config.use_bitmask_dedup`` is enabled, predicates that match the
        exact same training-example bitmask are collapsed to one canonical
        representative (preferring more specific kinds such as ``exact`` over
        ``class`` for conservative out-of-sample precision), recording merged
        aliases for full auditability.
        """
        cfg = self.config
        n_examples = len(targets)
        all_mask = (1 << n_examples) - 1
        root_counts = Counter(targets)
        effective_min_support = cfg.min_support if (cfg.use_mdl_gate or cfg.use_beam_pruning or cfg.use_entropy_pruning) else 1

        candidates: set[Predicate] = set()
        token_freq: Counter[str] = Counter(targets)
        top_tokens = [tok for tok, _ in sorted(token_freq.items(), key=lambda kv: (-kv[1], kv[0]))[:16]]

        # 1. Exact token predicates across active offsets.
        seen_by_offset: dict[int, Counter[str]] = {off: Counter() for off in range(-1, -cfg.context_window - 1, -1)}
        for ctx in contexts:
            for off in range(-1, -cfg.context_window - 1, -1):
                tok = ctx[off] if -off <= len(ctx) else BOS_TOKEN
                seen_by_offset[off][tok] += 1

        for off, counter in seen_by_offset.items():
            for tok, cnt in counter.items():
                if cnt >= effective_min_support:
                    candidates.add(exact_pred(off, tok))

        # 2. Class/type membership predicates.
        if cfg.include_classes:
            from .tokenizer import classify_token
            for off, counter in seen_by_offset.items():
                cls_counts: Counter[str] = Counter()
                for tok, cnt in counter.items():
                    cls_counts[classify_token(tok)] += cnt
                for cls_name, cnt in cls_counts.items():
                    if cnt >= effective_min_support:
                        candidates.add(class_pred(off, cls_name))

        # 3. Positional relative equality offsets.
        if cfg.include_offsets:
            max_off = min(cfg.context_window, 6)
            for i in range(1, max_off + 1):
                for j in range(i + 1, max_off + 1):
                    candidates.add(offset_eq_pred(-i, -j))

        # 4. Repetition / cycle detectors.
        if cfg.include_cycles:
            for period in range(1, min(4, cfg.context_window // 2 + 1)):
                candidates.add(cycle_pred(period, 2))

        # 5. Absolute modular position predicates for periodic schedules.
        if cfg.include_position_mod:
            for mod in (2, 3, 4):
                for rem in range(mod):
                    candidates.add(pos_mod_pred(mod, rem))

        # 6. Negated predicates over the most recent position's top tokens.
        if cfg.include_negations:
            for tok in top_tokens[:6]:
                candidates.add(negate_pred(exact_pred(-1, tok)))

        raw_entries: list[tuple[Predicate, int]] = []
        for pred in sorted(candidates, key=lambda p: p.key):
            mask = 0
            for idx, (ctx, pos) in enumerate(zip(contexts, positions)):
                if pred.evaluate(ctx, pos):
                    mask |= 1 << idx
            hit_count = mask.bit_count()
            if hit_count < effective_min_support or hit_count == n_examples:
                continue
            raw_entries.append((pred, mask))

        aliases_merged = 0
        alias_map: dict[str, tuple[str, ...]] = {}
        if cfg.use_bitmask_dedup:
            grouped: dict[int, list[Predicate]] = {}
            for pred, mask in raw_entries:
                grouped.setdefault(mask, []).append(pred)
            deduped_entries: list[tuple[Predicate, int]] = []
            for mask, preds in grouped.items():
                preds.sort(key=lambda p: (_PREDICATE_KIND_PRIORITY.get(p.kind, 9), p.key))
                representative = preds[0]
                deduped_entries.append((representative, mask))
                if len(preds) > 1:
                    merged = tuple(p.key for p in preds[1:])
                    alias_map[representative.key] = merged
                    aliases_merged += len(merged)
            raw_entries = deduped_entries

        scored: list[tuple[float, str, Predicate, int]] = []
        recent_exact: list[tuple[float, str, Predicate, int]] = []
        for pred, mask in raw_entries:
            pos_counts = _counts_from_mask(mask, targets)
            neg_counts = _counts_from_mask(all_mask ^ mask, targets)
            gain = split_information_gain(root_counts, (pos_counts, neg_counts))
            entry = (-gain, pred.key, pred, mask)
            scored.append(entry)
            if pred.kind == "exact" and int(pred.args[0]) in (-1, -2):
                recent_exact.append(entry)

        scored.sort(key=lambda item: (item[0], item[1]))
        # Reserve up to half the catalog for recent exact-token predicates (-1, -2)
        # so the DAG covers Markov-like local transitions alongside relational rules.
        reserved_budget = cfg.max_predicates // 2 if (cfg.use_mdl_gate or cfg.use_beam_pruning or cfg.use_entropy_pruning) else 0
        chosen: list[tuple[Predicate, int]] = []
        chosen_keys: set[str] = set()
        if reserved_budget > 0:
            recent_exact.sort(key=lambda item: (item[0], item[1]))
            for _, key, pred, mask in recent_exact[:reserved_budget]:
                chosen.append((pred, mask))
                chosen_keys.add(key)
        for _, key, pred, mask in scored:
            if len(chosen) >= cfg.max_predicates:
                break
            if key in chosen_keys:
                continue
            chosen.append((pred, mask))
            chosen_keys.add(key)
        return chosen, aliases_merged, alias_map

    def fit_text(self, text: str) -> TrainingStats:
        """Tokenize raw text and build the factorial logic DAG."""
        return self.fit(self.tokenizer.tokenize(text))

    def fit(self, tokens: Sequence[str]) -> TrainingStats:
        """Build the factorial logic DAG from a sequence of tokens."""
        if not tokens:
            raise ValueError("Cannot fit FactorialLogicEngine on an empty token sequence.")

        t_start = time.perf_counter()
        cfg = self.config
        contexts, positions, targets = self._build_examples(tokens)
        n_examples = len(targets)
        all_mask = (1 << n_examples) - 1

        observed_vocab = sorted(set(targets))
        self.vocabulary = tuple(observed_vocab + [UNK_TOKEN])
        self._vocab_set = frozenset(observed_vocab)
        vocab_size = len(self.vocabulary)

        catalog, predicate_aliases_merged, alias_map = self._build_predicate_catalog(contexts, positions, targets)
        self.predicate_aliases = alias_map
        pred_list = [p for p, _ in catalog]
        pred_masks = [m for _, m in catalog]
        catalog_size = len(pred_list)
        self._predicates = tuple(pred_list)

        root_counts = Counter(targets)
        root_entropy = shannon_entropy(root_counts)
        root_data_bits = empirical_data_bits(root_counts)
        root_model_bits = rule_storage_bits(
            len(root_counts), n_examples, vocab_size, max(catalog_size, 2), predicate_count=0
        )
        root = LogicNode(
            state_id="ROOT",
            predicates=(),
            depth=0,
            counts=root_counts,
            total=n_examples,
            entropy_bits=root_entropy,
            parent_entropy_bits=root_entropy,
            entropy_gain_bits=0.0,
            split_gain_bits=0.0,
            data_bits=root_data_bits,
            model_bits=root_model_bits,
            mdl_total_bits=root_data_bits + root_model_bits,
            mdl_delta_data_bits=0.0,
            mdl_delta_rule_bits=0.0,
            mdl_gain_bits=0.0,
            beam_score=root_entropy + root_model_bits / max(n_examples, 1),
            active_for_inference=True,
        )

        self.nodes = {"ROOT": root}
        node_masks: dict[str, int] = {"ROOT": all_mask}
        node_paths: dict[str, tuple[Predicate, ...]] = {"ROOT": ()}
        seen_masks: dict[int, str] = {all_mask: "ROOT"}
        self._nodes_by_depth = {0: [root]}

        candidates_evaluated = 0
        dag_dedup_hits = 0
        bitmask_dedup_hits = 0
        pruned_contradiction = 0
        pruned_redundant = 0
        pruned_support = 0
        pruned_entropy = 0
        pruned_mdl = 0
        pruned_beam = 0
        hit_node_cap = False
        max_depth_reached = 0
        effective_min_support = cfg.min_support if (cfg.use_mdl_gate or cfg.use_beam_pruning or cfg.use_entropy_pruning) else 1

        frontier: list[str] = ["ROOT"]
        for depth in range(1, cfg.max_depth + 1):
            if not frontier or hit_node_cap:
                break
            next_level_nodes: list[LogicNode] = []
            seen_this_level: set[str] = set()

            for parent_id in frontier:
                if hit_node_cap:
                    break
                parent = self.nodes[parent_id]
                parent_mask = node_masks[parent_id]
                parent_path = node_paths[parent_id]
                parent_keys = {p.key for p in parent.predicates} if cfg.use_dag_dedup else {p.key for p in parent_path}

                for pred, p_mask in zip(pred_list, pred_masks):
                    if pred.key in parent_keys:
                        continue
                    candidates_evaluated += 1

                    # Fast check for contradiction / redundancy via canonicalization.
                    if cfg.use_dag_dedup:
                        canon = canonicalize_predicates(parent.predicates + (pred,))
                        if canon is None:
                            pruned_contradiction += 1
                            continue
                        if len(canon) <= parent.depth:
                            pruned_redundant += 1
                            continue
                        child_id = state_hash(canon)
                        if child_id in self.nodes:
                            existing = self.nodes[child_id]
                            if parent_id not in existing.parents:
                                existing.parents.append(parent_id)
                            if child_id not in parent.children:
                                parent.children.append(child_id)
                            existing.alias_count += 1
                            dag_dedup_hits += 1
                            continue
                        child_preds = canon
                        child_path = parent_path + (pred,)
                    else:
                        # Unpruned tree mode: preserve permutation path as distinct node key.
                        canon_check = canonicalize_predicates(parent_path + (pred,))
                        if canon_check is None:
                            pruned_contradiction += 1
                            continue
                        child_path = parent_path + (pred,)
                        child_preds = canon_check
                        child_id = " -> ".join(p.key for p in child_path)
                        if child_id in self.nodes:
                            continue

                    child_mask = parent_mask & p_mask
                    child_total = child_mask.bit_count()
                    if child_total < effective_min_support:
                        pruned_support += 1
                        continue

                    if cfg.use_bitmask_dedup and child_mask in seen_masks:
                        existing_id = seen_masks[child_mask]
                        existing_node = self.nodes.get(existing_id)
                        if existing_node is not None:
                            existing_node.alias_count += 1
                        bitmask_dedup_hits += 1
                        continue

                    child_counts = _counts_from_mask(child_mask, targets)
                    child_entropy = shannon_entropy(child_counts)
                    delta_h = information_gain(parent.entropy_bits, child_entropy)
                    comp_mask = parent_mask ^ child_mask
                    if comp_mask:
                        comp_counts = _counts_from_mask(comp_mask, targets)
                        split_gain = split_information_gain(parent.counts, (child_counts, comp_counts))
                    else:
                        split_gain = 0.0

                    # Entropy-gain pruning applies at depth d > 1 so depth-1 seeds
                    # can uncover 2-way synergistic predicate combinations.
                    if cfg.use_entropy_pruning and depth > 1:
                        if not _passes_entropy_gate(cfg.entropy_gate_mode, delta_h, split_gain, cfg.min_entropy_gain):
                            pruned_entropy += 1
                            continue

                    d_data = delta_data_bits(parent.counts, child_counts, vocab_size=vocab_size)
                    d_rule = rule_storage_bits(
                        len(child_counts),
                        child_total,
                        vocab_size,
                        max(catalog_size, 2),
                        predicate_count=1,
                    )
                    mdl_gain = d_data - d_rule

                    # Deeper branches (d > 1) are strictly gated by MDL. Depth-1
                    # nodes remain expandable seeds up to beam width, while
                    # active_for_inference marks whether MDL actually justified
                    # using the node directly for prediction.
                    if cfg.use_mdl_gate and depth > 1 and d_data <= d_rule:
                        pruned_mdl += 1
                        continue

                    active_for_inference = (not cfg.use_mdl_gate) or (mdl_gain > 0.0)
                    child_data_bits = empirical_data_bits(child_counts)
                    child_model_bits = rule_storage_bits(
                        len(child_counts),
                        child_total,
                        vocab_size,
                        max(catalog_size, 2),
                        predicate_count=len(child_preds),
                    )
                    beam_score = child_entropy + (child_model_bits / max(child_total, 1))

                    if cfg.max_nodes is not None and len(self.nodes) >= cfg.max_nodes:
                        hit_node_cap = True
                        break

                    node = LogicNode(
                        state_id=child_id,
                        predicates=child_preds,
                        depth=depth,
                        counts=child_counts,
                        total=child_total,
                        entropy_bits=child_entropy,
                        parent_entropy_bits=parent.entropy_bits,
                        entropy_gain_bits=delta_h,
                        split_gain_bits=split_gain,
                        data_bits=child_data_bits,
                        model_bits=child_model_bits,
                        mdl_total_bits=child_data_bits + child_model_bits,
                        mdl_delta_data_bits=d_data,
                        mdl_delta_rule_bits=d_rule,
                        mdl_gain_bits=mdl_gain,
                        beam_score=beam_score,
                        active_for_inference=active_for_inference,
                        parents=[parent_id],
                    )
                    self.nodes[child_id] = node
                    node_masks[child_id] = child_mask
                    node_paths[child_id] = child_path
                    if cfg.use_bitmask_dedup:
                        seen_masks[child_mask] = child_id
                    parent.children.append(child_id)
                    if child_id not in seen_this_level:
                        seen_this_level.add(child_id)
                        next_level_nodes.append(node)

            if not next_level_nodes:
                break

            max_depth_reached = depth
            # When entropy pruning is enabled, nodes with H == 0 have zero remaining
            # uncertainty so no specialization can achieve Delta H > 0. Exclude them
            # from the expansion frontier so beam slots focus on unresolved contexts.
            expandable = (
                [n for n in next_level_nodes if n.entropy_bits > 0.0]
                if cfg.use_entropy_pruning
                else next_level_nodes
            )
            if cfg.use_beam_pruning and len(expandable) > cfg.beam_width:
                # Deterministic tie-breaking: lowest (H + model_bits/N), higher MDL gain, state_id.
                kept = heapq.nsmallest(
                    cfg.beam_width,
                    expandable,
                    key=lambda n: (n.beam_score, -n.mdl_gain_bits, n.state_id),
                )
                pruned_beam += len(expandable) - len(kept)
            else:
                kept = expandable

            # Retain MDL-justified nodes for inference (disjoint context rules should
            # not evict each other just because another region has lower entropy),
            # while dropping unretained non-beam nodes at d > 1 if MDL is disabled.
            kept_ids = {n.state_id for n in kept}
            if cfg.use_beam_pruning and not cfg.use_mdl_gate:
                for dropped in next_level_nodes:
                    if dropped.state_id not in kept_ids and dropped.entropy_bits > 0.0:
                        for pid in dropped.parents:
                            if dropped.state_id in self.nodes[pid].children:
                                self.nodes[pid].children.remove(dropped.state_id)
                        self.nodes.pop(dropped.state_id, None)
                        node_masks.pop(dropped.state_id, None)
                        node_paths.pop(dropped.state_id, None)
                self._nodes_by_depth[depth] = [n for n in next_level_nodes if n.state_id in self.nodes]
            else:
                # Release bitmasks for non-frontier nodes to keep memory compact.
                for node in next_level_nodes:
                    if node.state_id not in kept_ids:
                        node_masks.pop(node.state_id, None)
                        node_paths.pop(node.state_id, None)
                self._nodes_by_depth[depth] = next_level_nodes

            frontier = [n.state_id for n in kept]

        # Recompute active inference count.
        active_rule_nodes = sum(
            1 for node in self.nodes.values() if node.depth > 0 and node.active_for_inference
        )
        fit_ms = (time.perf_counter() - t_start) * 1000.0
        self.stats = TrainingStats(
            tokens_seen=n_examples,
            vocab_size=vocab_size,
            predicate_catalog_size=catalog_size,
            max_depth_reached=max_depth_reached,
            nodes_created=len(self.nodes),
            active_rule_nodes=active_rule_nodes,
            candidates_evaluated=candidates_evaluated,
            dag_dedup_hits=dag_dedup_hits,
            bitmask_dedup_hits=bitmask_dedup_hits,
            predicate_aliases_merged=predicate_aliases_merged,
            pruned_contradiction=pruned_contradiction,
            pruned_redundant=pruned_redundant,
            pruned_support=pruned_support,
            pruned_entropy=pruned_entropy,
            pruned_mdl=pruned_mdl,
            pruned_beam=pruned_beam,
            hit_node_cap=hit_node_cap,
            fit_time_ms=round(fit_ms, 3),
            root_entropy_bits=round(root_entropy, 6),
            theoretical_unpruned_bound=_factorial_permutation_sum(catalog_size, cfg.max_depth),
        )
        self._fitted = True
        return self.stats

    def _trace_backoff_chain(self, winner: LogicNode, matching_ids: set[str]) -> list[LogicNode]:
        """Trace a deterministic acyclic backoff chain from winner to ROOT."""
        chain: list[LogicNode] = [winner]
        visited = {winner.state_id}
        current = winner
        while current.depth > 0:
            candidate_parents = [
                self.nodes[pid]
                for pid in current.parents
                if pid in self.nodes and pid in matching_ids and pid not in visited
            ]
            if not candidate_parents:
                root = self.nodes[self.root_id]
                if root.state_id not in visited:
                    chain.append(root)
                break
            # Prefer lowest entropy, then highest MDL gain, then deepest matching parent.
            next_parent = min(
                candidate_parents,
                key=lambda n: (n.entropy_bits, -n.mdl_gain_bits, -n.depth, n.state_id),
            )
            chain.append(next_parent)
            visited.add(next_parent.state_id)
            current = next_parent
        return chain

    def predict_distribution(
        self,
        context: Sequence[str],
        *,
        position: int | None = None,
    ) -> PredictionResult:
        """Compute normalized next-symbol probabilities with full logical backoff trace."""
        if not self._fitted or self.stats is None:
            raise RuntimeError("FactorialLogicEngine must be fitted before prediction.")

        matching: list[LogicNode] = [self.nodes[self.root_id]]
        matching_ids: set[str] = {self.root_id}
        for depth in sorted(self._nodes_by_depth.keys(), reverse=True):
            if depth == 0:
                continue
            for node in self._nodes_by_depth[depth]:
                if not node.active_for_inference:
                    continue
                if all(pred.evaluate(context, position) for pred in node.predicates):
                    matching.append(node)
                    matching_ids.add(node.state_id)

        # Optional MDL-parent override: never let a parent node shadow a direct
        # matching child that passed the MDL gate against that exact parent
        # (unrelated sharper rules remain eligible; shadowed parents stay in
        # backoff_chain for Witten-Bell smoothing).
        candidates = matching
        if self.config.prefer_specialized_match and len(matching) > 1:
            shadowed: set[str] = set()
            for node in matching:
                if node.depth > 0 and node.mdl_gain_bits > 0.0:
                    for pid in node.parents:
                        if pid in matching_ids:
                            shadowed.add(pid)
            unshadowed = [node for node in matching if node.state_id not in shadowed]
            if unshadowed:
                candidates = unshadowed

        # Among eligible matching rules, select the sharpest MDL-justified rule
        # (lowest entropy regularized by model cost per observation).
        winner = min(
            candidates,
            key=lambda n: (n.beam_score, n.entropy_bits, -n.mdl_gain_bits, -n.depth, n.state_id),
        )
        chain_nodes = self._trace_backoff_chain(winner, matching_ids)

        if self.config.smoothing == "witten-bell":
            # Start from a uniform base prior across observed vocabulary + <UNK>.
            uniform_p = 1.0 / len(self.vocabulary)
            dist = {tok: uniform_p for tok in self.vocabulary}
            escape = 1.0
            for node in reversed(chain_nodes):
                dist, escape = smooth_witten_bell(node.counts, dist, self.vocabulary)
        else:
            dist = smooth_laplace(winner.counts, self.vocabulary, alpha=self.config.laplace_alpha)
            escape = self.config.laplace_alpha * len(self.vocabulary) / (
                winner.total + self.config.laplace_alpha * len(self.vocabulary)
            )

        mass = sum(dist.values())
        if abs(mass - 1.0) > 1e-12:
            dist = normalize_distribution(dist)

        return PredictionResult(
            distribution=dist,
            winning_node=winner.summary(),
            backoff_chain=tuple(n.summary() for n in chain_nodes),
            predictive_entropy_bits=distribution_entropy(dist),
            escape_weight=escape,
            matching_nodes_count=len(matching),
            pruned_branches_total=self.stats.pruned_total,
            dag_dedup_hits=self.stats.dag_dedup_hits,
            smoothing=self.config.smoothing,
        )

    def evaluate_tokens(
        self,
        tokens: Sequence[str],
        *,
        initial_context: Sequence[str] = (),
        start_position: int = 0,
    ) -> SequenceEvaluation:
        """Compute cross-entropy (bits/token), perplexity, and compression ratio."""
        if not self._fitted:
            raise RuntimeError("FactorialLogicEngine must be fitted before evaluation.")
        if not tokens:
            raise ValueError("Cannot evaluate an empty token sequence.")

        window = self.config.context_window
        history = list(initial_context)
        probs: list[float] = []
        surprisals: list[float] = []
        depths: list[int] = []
        unknowns = 0

        for step, target in enumerate(tokens):
            ctx = history[-window:] if history else []
            pos = start_position + len(history)
            pred = self.predict_distribution(ctx, position=pos)
            if target not in self._vocab_set:
                unknowns += 1
            prob = pred.probability_of(target)
            probs.append(prob)
            surprisals.append(surprisal_bits(prob))
            depths.append(pred.winning_node.depth)
            history.append(target)

        mean_ce = cross_entropy_bits(probs)
        total_bits = sum(surprisals)
        uniform_bpt = math.log2(max(len(self.vocabulary), 2))
        ratio = mean_ce / uniform_bpt if uniform_bpt > 0 else 1.0
        return SequenceEvaluation(
            token_count=len(tokens),
            total_bits=round(total_bits, 6),
            cross_entropy_bits=round(mean_ce, 6),
            perplexity=round(perplexity(mean_ce), 6),
            uniform_bits_per_token=round(uniform_bpt, 6),
            compression_ratio=round(ratio, 6),
            unknown_token_count=unknowns,
            mean_depth=round(sum(depths) / len(depths), 4),
            per_token_surprisal=tuple(surprisals),
        )

    def top_rules(self, limit: int = 10) -> list[NodeSummary]:
        """Return the highest-MDL-gain learned rules for inspection."""
        if not self._fitted:
            return []
        active = [n for n in self.nodes.values() if n.depth > 0 and n.active_for_inference]
        active.sort(key=lambda n: (-n.mdl_gain_bits, n.entropy_bits, -n.total, n.state_id))
        return [node.summary() for node in active[: max(0, limit)]]

    def export_summary(self) -> dict[str, object]:
        """Serialize engine configuration, training audit stats, aliases, and top rules."""
        return {
            "tokenizer_mode": self.tokenizer.mode,
            "config": asdict(self.config),
            "stats": self.stats.to_dict() if self.stats else None,
            "predicate_aliases": {k: list(v) for k, v in sorted(self.predicate_aliases.items())},
            "top_rules": [asdict(rule) for rule in self.top_rules(10)],
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.export_summary(), indent=indent, ensure_ascii=False)
