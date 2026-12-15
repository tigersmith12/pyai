"""Validation, stress tests, Markov baseline comparison, and failure-mode analysis.

All benchmarks are deterministic, stdlib-only, and reproducible:
1. Combinatorial Stress Test: depths D in {2, 4, 6, 8}, comparing unpruned
   factorial expansion vs. MDL + DAG memoized + entropy + beam pruning.
2. Cross-Entropy & Compression Benchmark: held-out structured text and
   synthetic rule-governed sequences compared against flat n-gram Markov baselines
   under identical vocabulary and Witten-Bell escape smoothing.
3. Traceable Inference Walkthrough: sample prompts run through ExecutionHarness
   reporting exact winning DAG rule, depth, entropy drop, and candidate probs.
4. Failure Mode Analysis: concrete technical notes on sparsity, greedy pruning
   horizons, order-invariant predicate redundancy, and safety boundaries.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
import math
import time
import tracemalloc
from typing import Sequence

from .entropy import (
    cross_entropy_bits,
    perplexity,
    smooth_laplace,
    smooth_witten_bell,
    surprisal_bits,
)
from .factorial_tree import EngineConfig, FactorialLogicEngine
from .sampler import ExecutionHarness, SamplingConfig
from .tokenizer import UNK_TOKEN, Tokenizer

FAILURE_MODE_ANALYSIS: tuple[dict[str, str], ...] = (
    {
        "mode": "Combinatorial Sparsity",
        "explanation": (
            "The permutation search space grows factorially as sum_{d=0}^D P(M, d) while "
            "sample support N_c shrinks rapidly with every added predicate. Without smoothing "
            "and MDL gating, deep leaves memorize single-occurrence noise. Witten-Bell escape "
            "mass lambda = T / (N + T) and the MDL bit gate prevent overfitting, but genuinely "
            "rare higher-order rules remain undetectable below min_support."
        ),
        "mitigation": (
            "Prefer typed/relational predicates (class, offset_eq, cycle, pos_mod) that pool "
            "evidence across distinct surface tokens, and use hierarchical backoff down to ROOT."
        ),
    },
    {
        "mode": "Greedy Pruning Horizon Limits",
        "explanation": (
            "Level-wise beam expansion (width W) and single-branch entropy-gain pruning "
            "(Delta H = H_parent - H_child < eps at d > 1) are locally greedy. Higher-order "
            "synergistic rules such as 3-way parity/XOR—where depth-1 and depth-2 marginals "
            "show near-zero Delta H—can be pruned before the informative depth-3 conjunction "
            "is reached. Likewise, a noisy sub-regime (e.g. an error-injection slot inside a "
            "mixed parent rule) can show higher child entropy than its parent even when the "
            "partition split reduces weighted conditional entropy overall. Exempting d = 1 "
            "rescues 2-way interactions but does not eliminate arbitrary k-way horizons."
        ),
        "mitigation": (
            "Keep depth-1 candidates open as beam seeds, enable entropy_gate_mode='partition' "
            "or 'either' to admit MDL-verified splits whose binary mutual information reduces "
            "weighted conditional entropy even when one child is noisy, and surface "
            "backoff-to-ROOT events during criticism/review."
        ),
    },
    {
        "mode": "Order-Invariant Predicate Redundancy",
        "explanation": (
            "Logical conjunction is commutative (P1 AND P2 == P2 AND P1) and idempotent, and "
            "strong predicates entail weaker ones (exact(-1)='5' entails class(-1)='NUM' and "
            "not(exact(-1)='a')). Without canonicalization, equivalent states consume beam slots "
            "and explode tree width. Syntactic canonicalization catches exact/class/offset_eq "
            "redundancy, yet deeper semantic or data-dependent aliases (e.g. exact(-3)='=' vs "
            "class(-3)=OP when '=' is the only operator seen) can still overlap across distinct DAG nodes."
        ),
        "mitigation": (
            "Canonicalize conjunctions with UNSAT/entailment and CRT pos_mod checks plus stable "
            "hashing; enable use_bitmask_dedup=True to collapse empirically identical training "
            "bitmasks (preferring specific exact rules conservatively) and audit predicate_aliases."
        ),
    },
    {
        "mode": "Symbolic Safety & Epistemic Boundaries",
        "explanation": (
            "Predictability and low entropy measure statistical regularity in a finite corpus, "
            "not factual truth or ethical safety. Explicit deny-list rules and auditable DAG "
            "traces prevent opaque weights, not adversarial rephrasing or out-of-distribution errors."
        ),
        "mitigation": (
            "Gate both inputs and generated proposals with SafetyPolicy, report honest capability "
            "limits, and expose full surprisal/backoff traces instead of confident fabrications."
        ),
    },
)

STRUCTURED_TEXT_TRAIN = "\n".join(
    [
        "service=auth status=200 latency=12 mode=ok",
        "service=billing status=200 latency=18 mode=ok",
        "service=search status=200 latency=24 mode=ok",
        "service=auth status=503 latency=91 mode=retry",
        "service=billing status=503 latency=88 mode=retry",
        "service=search status=404 latency=15 mode=skip",
        "service=auth status=200 latency=11 mode=ok",
        "service=billing status=200 latency=19 mode=ok",
        "service=search status=200 latency=22 mode=ok",
        "service=auth status=404 latency=14 mode=skip",
        "service=billing status=404 latency=17 mode=skip",
        "service=search status=503 latency=95 mode=retry",
        "service=auth status=200 latency=13 mode=ok",
        "service=billing status=200 latency=21 mode=ok",
        "service=search status=200 latency=26 mode=ok",
        "service=auth status=503 latency=92 mode=retry",
        "service=billing status=503 latency=85 mode=retry",
        "service=search status=404 latency=16 mode=skip",
        "service=auth status=200 latency=10 mode=ok",
        "service=billing status=200 latency=20 mode=ok",
        "service=search status=200 latency=23 mode=ok",
        "service=auth status=404 latency=12 mode=skip",
        "service=billing status=404 latency=18 mode=skip",
        "service=search status=503 latency=97 mode=retry",
    ]
) + "\n"

STRUCTURED_TEXT_TEST = "\n".join(
    [
        "service=auth status=200 latency=12 mode=ok",
        "service=billing status=503 latency=89 mode=retry",
        "service=search status=404 latency=15 mode=skip",
        "service=auth status=503 latency=90 mode=retry",
        "service=billing status=200 latency=17 mode=ok",
        "service=search status=200 latency=25 mode=ok",
    ]
) + "\n"


def make_rule_governed_sequence(length: int = 240) -> list[str]:
    """Generate a deterministic rule-governed sequence combining cycle + class + offset.

    Positions follow a 4-step protocol frame:
      pos % 4 == 0: rotating header token ('H0' or 'H1' alternating by frame)
      pos % 4 == 1: payload class marker ('N' for numeric frame, 'L' for letter frame)
      pos % 4 == 2: payload value drawn deterministically from frame index
      pos % 4 == 3: checksum token matching header if frame % 5 != 0 else 'ERR'
    """
    tokens: list[str] = []
    frames = length // 4
    for frame in range(frames):
        header = "H0" if frame % 2 == 0 else "H1"
        kind = "N" if (frame // 2) % 2 == 0 else "L"
        value = str(frame % 4) if kind == "N" else ("a", "b", "c", "d")[frame % 4]
        checksum = header if (frame % 5 != 0) else "ERR"
        tokens.extend([header, kind, value, checksum])
    return tokens


class MarkovBaseline:
    """Flat n-gram Markov baseline using identical vocabulary and smoothing."""

    def __init__(self, order: int = 2, *, smoothing: str = "witten-bell", laplace_alpha: float = 1.0) -> None:
        if order < 0:
            raise ValueError("Markov order must be >= 0")
        if smoothing not in ("witten-bell", "laplace"):
            raise ValueError(f"Unsupported smoothing {smoothing!r}")
        self.order = order
        self.smoothing = smoothing
        self.laplace_alpha = laplace_alpha
        self.vocabulary: tuple[str, ...] = ()
        self._vocab_set: frozenset[str] = frozenset()
        self._tables: list[dict[tuple[str, ...], Counter[str]]] = []

    def fit(self, tokens: Sequence[str]) -> None:
        if not tokens:
            raise ValueError("Cannot fit MarkovBaseline on an empty sequence.")
        observed = sorted(set(tokens))
        self.vocabulary = tuple(observed + [UNK_TOKEN])
        self._vocab_set = frozenset(observed)
        self._tables = [defaultdict(Counter) for _ in range(self.order + 1)]
        for idx, target in enumerate(tokens):
            for k in range(self.order + 1):
                ctx = tuple(tokens[max(0, idx - k) : idx]) if k > 0 else ()
                self._tables[k][ctx][target] += 1

    def predict_distribution(self, context: Sequence[str]) -> dict[str, float]:
        if not self.vocabulary:
            raise RuntimeError("MarkovBaseline must be fitted before prediction.")
        if self.smoothing == "laplace":
            for k in range(self.order, -1, -1):
                ctx = tuple(context[-k:]) if k > 0 else ()
                counts = self._tables[k].get(ctx)
                if counts:
                    return smooth_laplace(counts, self.vocabulary, alpha=self.laplace_alpha)
            return smooth_laplace({}, self.vocabulary, alpha=self.laplace_alpha)

        uniform_p = 1.0 / len(self.vocabulary)
        dist = {tok: uniform_p for tok in self.vocabulary}
        for k in range(self.order + 1):
            ctx = tuple(context[-k:]) if k > 0 else ()
            counts = self._tables[k].get(ctx)
            if counts:
                dist, _ = smooth_witten_bell(counts, dist, self.vocabulary)
        return dist

    def evaluate_tokens(
        self,
        tokens: Sequence[str],
        *,
        initial_context: Sequence[str] = (),
    ) -> dict[str, float | int]:
        history = list(initial_context)
        probs: list[float] = []
        unknowns = 0
        for target in tokens:
            ctx = history[-self.order :] if self.order > 0 else []
            dist = self.predict_distribution(ctx)
            if target not in self._vocab_set:
                unknowns += 1
            probs.append(dist.get(target, dist[UNK_TOKEN]))
            history.append(target)
        ce = cross_entropy_bits(probs)
        uniform_bpt = math.log2(max(len(self.vocabulary), 2))
        return {
            "order": self.order,
            "token_count": len(tokens),
            "total_bits": round(sum(surprisal_bits(p) for p in probs), 6),
            "cross_entropy_bits": round(ce, 6),
            "perplexity": round(perplexity(ce), 6),
            "compression_ratio": round(ce / uniform_bpt if uniform_bpt > 0 else 1.0, 6),
            "unknown_token_count": unknowns,
        }


@dataclass(frozen=True)
class StressTestRow:
    """One (depth, mode) measurement row in the combinatorial stress test."""

    depth: int
    variant: str
    nodes_created: int
    active_rule_nodes: int
    candidates_evaluated: int
    dag_dedup_hits: int
    bitmask_dedup_hits: int
    predicate_aliases_merged: int
    pruned_total: int
    pruned_entropy: int
    pruned_mdl: int
    pruned_beam: int
    hit_node_cap: bool
    peak_memory_bytes: int
    latency_ms: float
    theoretical_unpruned_bound: int

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _measure_fit(config: EngineConfig, tokens: Sequence[str], tokenizer: Tokenizer) -> StressTestRow:
    tracemalloc.start()
    t0 = time.perf_counter()
    engine = FactorialLogicEngine(config=config, tokenizer=tokenizer)
    stats = engine.fit(tokens)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    if not (config.use_mdl_gate and config.use_dag_dedup):
        variant = "unpruned_factorial"
    elif config.use_bitmask_dedup:
        variant = "pruned_dag_bitmask"
    else:
        variant = "pruned_mdl_dag"
    return StressTestRow(
        depth=config.max_depth,
        variant=variant,
        nodes_created=stats.nodes_created,
        active_rule_nodes=stats.active_rule_nodes,
        candidates_evaluated=stats.candidates_evaluated,
        dag_dedup_hits=stats.dag_dedup_hits,
        bitmask_dedup_hits=stats.bitmask_dedup_hits,
        predicate_aliases_merged=stats.predicate_aliases_merged,
        pruned_total=stats.pruned_total,
        pruned_entropy=stats.pruned_entropy,
        pruned_mdl=stats.pruned_mdl,
        pruned_beam=stats.pruned_beam,
        hit_node_cap=stats.hit_node_cap,
        peak_memory_bytes=peak_bytes,
        latency_ms=round(elapsed_ms, 3),
        theoretical_unpruned_bound=stats.theoretical_unpruned_bound,
    )


def run_combinatorial_stress_test(
    depths: Sequence[int] = (2, 4, 6, 8),
    *,
    unpruned_node_cap: int = 1500,
    max_predicates: int = 16,
    beam_width: int = 16,
) -> list[StressTestRow]:
    """Compare unpruned factorial expansion vs. MDL + DAG and bitmask-dedup pruning."""
    tokens = make_rule_governed_sequence(128)
    tokenizer = Tokenizer("word")
    rows: list[StressTestRow] = []

    for depth in depths:
        unpruned_cfg = EngineConfig(
            max_depth=depth,
            beam_width=beam_width,
            min_entropy_gain=0.0,
            min_support=1,
            context_window=4,
            max_predicates=max_predicates,
            use_mdl_gate=False,
            use_dag_dedup=False,
            use_entropy_pruning=False,
            use_beam_pruning=False,
            max_nodes=unpruned_node_cap,
            include_negations=False,
        )
        pruned_cfg = EngineConfig(
            max_depth=depth,
            beam_width=beam_width,
            min_entropy_gain=0.05,
            min_support=2,
            context_window=4,
            max_predicates=max_predicates,
            use_mdl_gate=True,
            use_dag_dedup=True,
            use_bitmask_dedup=False,
            use_entropy_pruning=True,
            use_beam_pruning=True,
            include_negations=False,
        )
        bitmask_cfg = EngineConfig(
            max_depth=depth,
            beam_width=beam_width,
            min_entropy_gain=0.05,
            min_support=2,
            context_window=4,
            max_predicates=max_predicates,
            use_mdl_gate=True,
            use_dag_dedup=True,
            use_bitmask_dedup=True,
            use_entropy_pruning=True,
            entropy_gate_mode="partition",
            use_beam_pruning=True,
            include_negations=False,
        )
        rows.append(_measure_fit(unpruned_cfg, tokens, tokenizer))
        rows.append(_measure_fit(pruned_cfg, tokens, tokenizer))
        rows.append(_measure_fit(bitmask_cfg, tokens, tokenizer))
    return rows


def _eval_dag_variant(
    tokenizer: Tokenizer,
    train_tokens: Sequence[str],
    test_tokens: Sequence[str],
    *,
    entropy_gate_mode: str,
    use_bitmask_dedup: bool,
) -> dict[str, object]:
    engine = FactorialLogicEngine(
        config=EngineConfig(
            max_depth=4,
            beam_width=64,
            min_entropy_gain=0.05,
            min_support=2,
            context_window=6,
            max_predicates=160,
            entropy_gate_mode=entropy_gate_mode,
            use_bitmask_dedup=use_bitmask_dedup,
            smoothing="witten-bell",
        ),
        tokenizer=tokenizer,
    )
    stats = engine.fit(train_tokens)
    ev = engine.evaluate_tokens(
        test_tokens,
        initial_context=train_tokens[-6:],
        start_position=len(train_tokens) - 6,
    )
    return {
        **ev.to_dict(),
        "nodes_created": stats.nodes_created,
        "active_rule_nodes": stats.active_rule_nodes,
        "pruned_total": stats.pruned_total,
        "dag_dedup_hits": stats.dag_dedup_hits,
        "bitmask_dedup_hits": stats.bitmask_dedup_hits,
        "predicate_aliases_merged": stats.predicate_aliases_merged,
        "fit_time_ms": stats.fit_time_ms,
    }


def run_cross_entropy_benchmark() -> dict[str, object]:
    """Compare FactorialLogicEngine variants vs. flat n-gram Markov baselines."""
    # Dataset 1: Structured key=value operational logs (structural tokenizer).
    st_tok = Tokenizer("structural")
    st_train = st_tok.tokenize(STRUCTURED_TEXT_TRAIN)
    st_test = st_tok.tokenize(STRUCTURED_TEXT_TEST)
    st_dag = _eval_dag_variant(st_tok, st_train, st_test, entropy_gate_mode="branch", use_bitmask_dedup=False)
    st_dag_part_bm = _eval_dag_variant(st_tok, st_train, st_test, entropy_gate_mode="partition", use_bitmask_dedup=True)
    st_baselines = []
    for order in (0, 1, 2, 3):
        mb = MarkovBaseline(order=order, smoothing="witten-bell")
        mb.fit(st_train)
        st_baselines.append(mb.evaluate_tokens(st_test, initial_context=st_train[-order:] if order > 0 else ()))

    # Dataset 2: Synthetic rule-governed protocol stream (long-range offsets + mod schedule).
    rule_full = make_rule_governed_sequence(320)
    rule_train, rule_test = rule_full[:240], rule_full[240:]
    rule_tok = Tokenizer("word")
    rule_dag = _eval_dag_variant(rule_tok, rule_train, rule_test, entropy_gate_mode="branch", use_bitmask_dedup=False)
    rule_dag_part_bm = _eval_dag_variant(rule_tok, rule_train, rule_test, entropy_gate_mode="partition", use_bitmask_dedup=True)
    rule_baselines = []
    for order in (0, 1, 2, 3):
        mb = MarkovBaseline(order=order, smoothing="witten-bell")
        mb.fit(rule_train)
        rule_baselines.append(mb.evaluate_tokens(rule_test, initial_context=rule_train[-order:] if order > 0 else ()))

    return {
        "structured_logs": {
            "train_tokens": len(st_train),
            "test_tokens": len(st_test),
            "factorial_dag": st_dag,
            "factorial_dag_partition_bitmask": st_dag_part_bm,
            "markov_baselines": st_baselines,
        },
        "rule_governed_protocol": {
            "train_tokens": len(rule_train),
            "test_tokens": len(rule_test),
            "factorial_dag": rule_dag,
            "factorial_dag_partition_bitmask": rule_dag_part_bm,
            "markov_baselines": rule_baselines,
        },
    }


def run_inference_walkthrough() -> list[dict[str, object]]:
    """Run traceable sample prompts through ExecutionHarness."""
    walkthroughs: list[dict[str, object]] = []

    # Sample 1: Structural operational log continuation.
    st_tok = Tokenizer("structural")
    st_engine = FactorialLogicEngine(
        config=EngineConfig(max_depth=4, beam_width=64, min_entropy_gain=0.05, min_support=2, context_window=6, max_predicates=160),
        tokenizer=st_tok,
    )
    st_engine.fit_text(STRUCTURED_TEXT_TRAIN)
    st_harness = ExecutionHarness(st_engine)
    trace_1 = st_harness.generate(
        "service=auth status=503 latency=91 mode=",
        config=SamplingConfig(strategy="greedy", max_tokens=4, seed=42),
    )
    walkthroughs.append({
        "title": "Structured Log Completion (greedy)",
        "trace": trace_1.to_dict(),
    })

    # Sample 2: Periodic cycle & protocol rule stream (char/word).
    rule_tok = Tokenizer("word")
    rule_engine = FactorialLogicEngine(
        config=EngineConfig(max_depth=4, beam_width=64, min_entropy_gain=0.05, min_support=2, context_window=6, max_predicates=160),
        tokenizer=rule_tok,
    )
    rule_engine.fit(make_rule_governed_sequence(240))
    rule_harness = ExecutionHarness(rule_engine)
    trace_2 = rule_harness.generate(
        "H0 N 0 H0 H1 N 1",
        config=SamplingConfig(strategy="nucleus", temperature=0.8, top_p=0.9, max_tokens=6, seed=7),
    )
    walkthroughs.append({
        "title": "Rule-Governed Protocol Continuation (nucleus top_p=0.9)",
        "trace": trace_2.to_dict(),
    })

    return walkthroughs


def run_full_benchmark(
    depths: Sequence[int] = (2, 4, 6, 8),
    *,
    unpruned_node_cap: int = 1500,
) -> dict[str, object]:
    """Execute all three deliverables and bundle the failure-mode commentary."""
    stress = [row.to_dict() for row in run_combinatorial_stress_test(depths, unpruned_node_cap=unpruned_node_cap)]
    cross_entropy = run_cross_entropy_benchmark()
    walkthrough = run_inference_walkthrough()
    return {
        "combinatorial_stress_test": stress,
        "cross_entropy_benchmark": cross_entropy,
        "inference_walkthrough": walkthrough,
        "failure_mode_analysis": list(FAILURE_MODE_ANALYSIS),
    }


def format_benchmark_report(report: dict[str, object]) -> str:
    """Format the full benchmark dictionary into a readable plain-text audit report."""
    lines: list[str] = [
        "=== PyAI Factorial Logic Engine Benchmark Report ===",
        "",
        "1. Combinatorial Stress Test (Unpruned Factorial vs. MDL + DAG vs. Partition + Bitmask Dedup)",
        f"{'D':>2} {'Variant':<20} {'Nodes':>7} {'Active':>6} {'Eval':>8} {'Dedup':>6} {'BmHit':>6} {'Alias':>5} {'Pruned':>7} {'PeakKB':>8} {'ms':>8} {'Cap':>4}",
    ]
    for row in report["combinatorial_stress_test"]:  # type: ignore[index]
        lines.append(
            f"{row['depth']:>2} {row['variant']:<20} {row['nodes_created']:>7} "
            f"{row['active_rule_nodes']:>6} {row['candidates_evaluated']:>8} "
            f"{row['dag_dedup_hits']:>6} {row['bitmask_dedup_hits']:>6} "
            f"{row['predicate_aliases_merged']:>5} {row['pruned_total']:>7} "
            f"{row['peak_memory_bytes'] / 1024:>8.1f} {row['latency_ms']:>8.2f} "
            f"{'YES' if row['hit_node_cap'] else 'no':>4}"
        )
    max_row = report["combinatorial_stress_test"][-1]  # type: ignore[index]
    lines.append(
        f"Note: Theoretical unpruned permutation sum at D={max_row['depth']} "
        f"is {max_row['theoretical_unpruned_bound']:,} branches."
    )

    lines.extend(["", "2. Cross-Entropy & Compression Metric (bits/token, Witten-Bell smoothing)"])
    ce_section = report["cross_entropy_benchmark"]  # type: ignore[index]
    for name, data in ce_section.items():
        fd = data["factorial_dag"]
        fbm = data["factorial_dag_partition_bitmask"]
        lines.append(
            f"\n[{name}] train={data['train_tokens']} test={data['test_tokens']} "
            f"(uniform={fd['uniform_bits_per_token']:.3f} bpt)"
        )
        lines.append(
            f"  DAG (branch)        : {fd['cross_entropy_bits']:.4f} bpt | ppl={fd['perplexity']:.3f} "
            f"| ratio={fd['compression_ratio']:.3f} | nodes={fd['nodes_created']} "
            f"(active={fd['active_rule_nodes']}, dedup={fd['dag_dedup_hits']}, pruned={fd['pruned_total']}, "
            f"{fd['fit_time_ms']:.1f}ms)"
        )
        lines.append(
            f"  DAG (part+bitmask)  : {fbm['cross_entropy_bits']:.4f} bpt | ppl={fbm['perplexity']:.3f} "
            f"| ratio={fbm['compression_ratio']:.3f} | nodes={fbm['nodes_created']} "
            f"(active={fbm['active_rule_nodes']}, bmHit={fbm['bitmask_dedup_hits']}, "
            f"alias={fbm['predicate_aliases_merged']}, {fbm['fit_time_ms']:.1f}ms)"
        )
        for mb in data["markov_baselines"]:
            lines.append(
                f"  Markov-{mb['order']}            : {mb['cross_entropy_bits']:.4f} bpt | ppl={mb['perplexity']:.3f} "
                f"| ratio={mb['compression_ratio']:.3f}"
            )

    lines.extend(["", "3. Traceable Inference Walkthrough"])
    for item in report["inference_walkthrough"]:  # type: ignore[index]
        trace = item["trace"]
        lines.append(f"\n[{item['title']}] prompt={trace['prompt']!r} -> {trace['generated_text']!r}")
        for step in trace["steps"]:
            top_str = ", ".join(f"{c['token']!r}:{c['probability']:.3f}" for c in step["top_candidates"][:3])
            lines.append(
                f"  step {step['step_index']}: token={step['chosen_token']!r} "
                f"p={step['probability']:.4f} I={step['surprisal_bits']:.3f}b "
                f"d={step['winning_depth']} dH={step['entropy_gain_bits']:.3f}b "
                f"MDL+={step['mdl_gain_bits']:.2f}b rule=[{step['winning_rule']}] "
                f"top=({top_str})"
            )

    lines.extend(["", "4. Failure Mode Analysis"])
    for fm in report["failure_mode_analysis"]:  # type: ignore[index]
        lines.append(f"- {fm['mode']}: {fm['explanation']} Mitigation: {fm['mitigation']}")

    return "\n".join(lines)
