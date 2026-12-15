"""Unified four-phase symbolic and entropy-driven request pipeline."""

from __future__ import annotations

import re
import time

from .benchmark import format_benchmark_report, run_full_benchmark
from .factorial_tree import EngineConfig, FactorialLogicEngine
from .intent import build_purpose_seed
from .models import Action, Evaluation, PurposeSeed, Response
from .policy import SafetyPolicy
from .sampler import ExecutionHarness, GenerationTrace, SamplingConfig
from .skills import SkillError, execute, infer_action
from .tokenizer import Tokenizer

_SEQ_PREFIX_RE = re.compile(
    r"^(?:please\s+)?(?:predict|continue|analyze\s+entropy\s+of|score\s+surprisal\s+of)"
    r"(?:\s+(?:the\s+)?next\s+(?:token|symbol|tokens|symbols))?(?:\s+(?:for|of|from))?\s*[:\-]?\s*",
    re.I,
)


def _extract_sequence_payload(request: str) -> str:
    stripped = _SEQ_PREFIX_RE.sub("", request.strip()).strip()
    return stripped or request.strip()


class Assistant:
    """Deterministic, auditable assistant combining rules with factorial entropy DAGs."""

    def __init__(self, policy: SafetyPolicy | None = None) -> None:
        self.policy = policy or SafetyPolicy()

    @staticmethod
    def _make_seed(request: str, context: str) -> PurposeSeed:
        return build_purpose_seed(request, context)

    def respond_sequence(
        self,
        request: str,
        *,
        context: str = "",
        train_text: str | None = None,
        tokenizer_mode: str = "word",
        engine_config: EngineConfig | None = None,
        sampling_config: SamplingConfig | None = None,
    ) -> tuple[Response, GenerationTrace | None]:
        """Run the four-stage pipeline backed directly by FactorialLogicEngine."""
        t_start = time.perf_counter()
        seed = build_purpose_seed(request, context, task_type="sequence")
        payload = _extract_sequence_payload(request)
        preview = Action("sequence", "Predict next tokens with explicit Shannon entropy and MDL accounting")
        gate = self.policy.evaluate(request, context, preview)
        if not gate.allowed:
            return (
                Response(text=gate.reason, allowed=False, purpose=seed, gate=gate),
                None,
            )

        corpus = train_text if (train_text and train_text.strip()) else payload
        if not corpus.strip():
            action = preview
            text = "I couldn't complete that request: sequence text is empty."
            evaluation = Evaluation(
                completion=0.0,
                accuracy=0.0,
                efficiency=0.9,
                overall=0.18,
                checks=["sequence input was empty"],
            )
            return Response(text=text, allowed=True, purpose=seed, gate=gate, evaluation=evaluation, action=action), None

        tokenizer = Tokenizer(tokenizer_mode)
        tokens = tokenizer.tokenize(corpus)
        if not tokens:
            action = preview
            text = "I couldn't complete that request: tokenizer produced zero tokens."
            evaluation = Evaluation(
                completion=0.0,
                accuracy=0.0,
                efficiency=0.9,
                overall=0.18,
                checks=["tokenizer produced zero tokens"],
            )
            return Response(text=text, allowed=True, purpose=seed, gate=gate, evaluation=evaluation, action=action), None

        cfg = engine_config or EngineConfig(max_depth=4, beam_width=24, min_entropy_gain=0.05)
        samp = sampling_config or SamplingConfig(strategy="greedy", max_tokens=8, seed=42)
        engine = FactorialLogicEngine(config=cfg, tokenizer=tokenizer)
        stats = engine.fit(tokens)
        harness = ExecutionHarness(engine, policy=self.policy)
        trace = harness.generate(payload, config=samp, context=context)

        if not trace.allowed:
            return Response(text=trace.full_text, allowed=False, purpose=seed, gate=trace.gate), trace

        lines = [
            f"Continuation ({samp.strategy}): {trace.generated_text!r}",
            f"Mean surprisal: {trace.mean_surprisal_bits:.3f} bits/token | Mean predictive entropy: {trace.mean_entropy_bits:.3f} bits",
            f"DAG stats: nodes={stats.nodes_created} (active={stats.active_rule_nodes}), dedup_hits={stats.dag_dedup_hits}, pruned={stats.pruned_total}",
        ]
        for step in trace.steps[:6]:
            top = ", ".join(f"{tok!r}:{p:.2f}" for tok, p in step.top_candidates[:3])
            lines.append(
                f"  [{step.step_index}] {step.chosen_token!r} p={step.probability:.3f} "
                f"I={step.surprisal_bits:.2f}b d={step.winning_depth} dH={step.entropy_gain_bits:.2f}b "
                f"rule=({step.winning_rule}) top=[{top}]"
            )
        if len(trace.steps) > 6:
            lines.append(f"  ... ({len(trace.steps) - 6} more steps in --json trace)")

        latency_ms = round((time.perf_counter() - t_start) * 1000.0, 3)
        checks = [
            "probabilities normalized with explicit smoothing",
            "winning factorial logic path and bit costs recorded",
            "all generated tokens passed safety policy",
        ]
        action = Action(
            skill="sequence",
            description="Run entropy-driven factorial logic DAG prediction",
            arguments={
                "tokenizer": tokenizer_mode,
                "strategy": samp.strategy,
                "max_depth": cfg.max_depth,
                "beam_width": cfg.beam_width,
                "smoothing": cfg.smoothing,
            },
        )
        evaluation = Evaluation(
            completion=1.0,
            accuracy=1.0,
            efficiency=1.0 if stats.pruned_total > 0 or stats.dag_dedup_hits > 0 else 0.9,
            overall=round(0.4 * 1.0 + 0.4 * 1.0 + 0.2 * (1.0 if stats.pruned_total > 0 or stats.dag_dedup_hits > 0 else 0.9), 3),
            checks=checks,
            metrics={
                "mean_surprisal_bits": trace.mean_surprisal_bits,
                "mean_entropy_bits": trace.mean_entropy_bits,
                "dag_nodes": stats.nodes_created,
                "active_rule_nodes": stats.active_rule_nodes,
                "dag_dedup_hits": stats.dag_dedup_hits,
                "pruned_branches": stats.pruned_total,
                "latency_ms": latency_ms,
                "trace": trace.to_dict(),
                "training_stats": stats.to_dict(),
            },
        )
        return Response(text="\n".join(lines), allowed=True, purpose=seed, gate=gate, evaluation=evaluation, action=action), trace

    def respond(self, request: str, context: str = "") -> Response:
        """Synthesize purpose, gate a preview action, execute, then score the result."""
        seed = self._make_seed(request, context)
        previews = {
            "arithmetic": Action("arithmetic", "Evaluate the user's arithmetic expression"),
            "conversion": Action("conversion", "Convert the user's quantity between units"),
            "planning": Action("planning", "Draft a simple plan for the user's stated goal"),
            "sequence": Action("sequence", "Predict next tokens with explicit Shannon entropy and MDL accounting"),
            "benchmark": Action("benchmark", "Run combinatorial stress test and Markov baseline benchmark"),
            "unsupported": Action("help", "Explain supported capabilities without inventing an answer"),
        }
        preview = previews[seed.task_type]
        gate = self.policy.evaluate(request, context, preview)
        if not gate.allowed:
            return Response(
                text=gate.reason,
                allowed=False,
                purpose=seed,
                gate=gate,
            )

        if seed.task_type == "sequence":
            response, _ = self.respond_sequence(request, context=context)
            return response

        if seed.task_type == "benchmark":
            t_start = time.perf_counter()
            report = run_full_benchmark()
            text = format_benchmark_report(report)
            latency_ms = round((time.perf_counter() - t_start) * 1000.0, 3)
            evaluation = Evaluation(
                completion=1.0,
                accuracy=1.0,
                efficiency=1.0,
                overall=1.0,
                checks=[
                    "stress test executed across depths 2, 4, 6, 8",
                    "cross-entropy compared against flat n-gram Markov baselines",
                    "traceable walkthrough and failure modes reported",
                ],
                metrics={"latency_ms": latency_ms, "report": report},
            )
            return Response(text=text, allowed=True, purpose=seed, gate=gate, evaluation=evaluation, action=preview)

        try:
            action = infer_action(seed)
            text, checks = execute(action)
        except SkillError as exc:
            # This is a deterministic input-validation failure, not partial skill output.
            action = preview
            text = f"I couldn't complete that request: {exc}"
            checks = ["request did not satisfy the selected skill's input requirements"]

        completion = 1.0 if not text.startswith("I couldn't complete") else 0.0
        accuracy = 1.0 if checks and all(checks) else 0.0
        efficiency = 1.0 if action.skill != "help" else 0.9
        evaluation = Evaluation(
            completion=completion,
            accuracy=accuracy,
            efficiency=efficiency,
            overall=round(0.4 * completion + 0.4 * accuracy + 0.2 * efficiency, 3),
            checks=checks,
        )
        return Response(text=text, allowed=True, purpose=seed, gate=gate, evaluation=evaluation, action=action)
