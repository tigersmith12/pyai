"""Entropy-DAG-backed planner, critic, and synthesizer workflow."""

from __future__ import annotations

import re

from .agent_core import AgentManager, AgentResult, AgentTask, _core_tools
from .capabilities import AgentCapabilityCard, SkillDescriptor
from .factorial_tree import EngineConfig, FactorialLogicEngine
from .intent import build_purpose_seed
from .policy import SafetyPolicy
from .protocol import Command, CommandRegistry
from .sampler import ExecutionHarness, GenerationTrace, SamplingConfig
from .tokenizer import Tokenizer


class EntropyPlanner:
    """Proposal-only planner backed by the pure-Python FactorialLogicEngine."""

    role = "planner"

    def __init__(
        self,
        *,
        engine_config: EngineConfig | None = None,
        sampling_config: SamplingConfig | None = None,
        tokenizer_mode: str = "word",
        train_text: str | None = None,
        policy: SafetyPolicy | None = None,
    ) -> None:
        self.engine_config = engine_config or EngineConfig(max_depth=4, beam_width=24, min_entropy_gain=0.05)
        self.sampling_config = sampling_config or SamplingConfig(strategy="greedy", max_tokens=8, seed=42)
        self.tokenizer_mode = tokenizer_mode
        self.train_text = train_text
        self.policy = policy or SafetyPolicy()
        self.last_trace: GenerationTrace | None = None
        self.last_engine: FactorialLogicEngine | None = None

    def describe_capabilities(self) -> AgentCapabilityCard:
        return AgentCapabilityCard(
            agent_id="entropy_planner",
            role=self.role,
            kind="entropy_dag",
            skills=(
                SkillDescriptor(
                    name="sequence_entropy_dag",
                    description="Learn MDL-pruned symbolic sequence rules with exact Shannon entropy, surprisal, and smoothing.",
                    origin="builtin_symbolic",
                    domains=("sequence", "information_theory"),
                    confidence_basis="mdl_dag",
                    deterministic=True,
                    requires_network=False,
                    limitations="Statistical predictability from token counts only; not factual truth.",
                ),
            ),
            tools=_core_tools("predict_sequence", "escalate_request", "abstain_honestly"),
            supports_structured_commands=True,
            metadata={
                "tokenizer_mode": self.tokenizer_mode,
                "max_depth": self.engine_config.max_depth,
                "beam_width": self.engine_config.beam_width,
                "entropy_gate_mode": self.engine_config.entropy_gate_mode,
            },
        )

    def run(self, task: AgentTask) -> AgentResult:
        has_train_text = bool(self.train_text and self.train_text.strip())
        if not has_train_text:
            inferred = build_purpose_seed(task.request).task_type
            if inferred in ("planning", "arithmetic", "conversion"):
                reason = (
                    f"Entropy-DAG requires a sequence or --train-file; inferred task_type={inferred!r}. "
                    "Route to simulated-agents, logic, or a domain pack instead."
                )
                return AgentResult(
                    role=self.role,
                    content=reason,
                    status="abstain",
                    commands=(Command(name="abstain_honestly", args={"limitation": reason[:300]}),),
                    confidence_basis="exact_rule",
                )
        corpus = self.train_text if has_train_text else task.request
        tokenizer = Tokenizer(self.tokenizer_mode)
        engine = FactorialLogicEngine(config=self.engine_config, tokenizer=tokenizer)
        stats = engine.fit_text(corpus)
        if not has_train_text and stats.active_rule_nodes == 0:
            reason = (
                f"Entropy-DAG abstained: zero deeper MDL rules survived (nodes={stats.nodes_created}, "
                f"pruned={stats.pruned_total}); refusing ROOT-only fallback without --train-file."
            )
            self.last_engine = engine
            self.last_trace = None
            return AgentResult(
                role=self.role,
                content=reason,
                status="abstain",
                commands=(Command(name="abstain_honestly", args={"limitation": reason[:300]}),),
                confidence_basis="mdl_dag",
            )
        harness = ExecutionHarness(engine, policy=self.policy)
        trace = harness.generate(task.request, config=self.sampling_config, context=task.context)
        self.last_engine = engine
        self.last_trace = trace

        if not trace.allowed:
            return AgentResult(
                role=self.role,
                content=trace.full_text,
                status="escalate",
                commands=(
                    Command(
                        name="escalate_request",
                        args={"reason": "Sequence generation blocked by safety policy.", "category": "safety"},
                    ),
                ),
                confidence_basis="exact_rule",
            )

        top_rules = engine.top_rules(3)
        rule_lines = [
            f"  - d={r.depth} [{r.rule}] H={r.entropy_bits:.3f}b MDL+={r.mdl_gain_bits:.2f}b support={r.total}"
            for r in top_rules
        ] or ["  - (no rule exceeded MDL threshold; using ROOT prior)"]

        best_step = trace.steps[0] if trace.steps else None
        step_line = (
            f"First step rule: d={best_step.winning_depth} [{best_step.winning_rule}] "
            f"dH={best_step.entropy_gain_bits:.3f}b I={best_step.surprisal_bits:.3f}b"
            if best_step
            else "No tokens generated."
        )
        content = "\n".join([
            f"Entropy-DAG draft continuation: {trace.generated_text!r}",
            f"Metrics: mean_surprisal={trace.mean_surprisal_bits:.3f} bits/tok | "
            f"mean_entropy={trace.mean_entropy_bits:.3f} bits | "
            f"nodes={stats.nodes_created} (active={stats.active_rule_nodes}, "
            f"dedup={stats.dag_dedup_hits}, pruned={stats.pruned_total})",
            step_line,
            "Top MDL-justified rules:",
            *rule_lines,
        ])
        tok_mode = self.tokenizer_mode if self.tokenizer_mode in ("char", "word", "structural") else "word"
        max_toks = max(1, min(64, int(self.sampling_config.max_tokens)))
        return AgentResult(
            role=self.role,
            content=content,
            status="ok",
            commands=(Command(name="predict_sequence", args={"tokenizer": tok_mode, "max_tokens": max_toks}),),
            confidence_basis="mdl_dag",
        )


class EntropyCritic:
    """Audits an entropy-DAG proposal for sparsity, surprisal, and MDL backing."""

    role = "critic"

    def describe_capabilities(self) -> AgentCapabilityCard:
        return AgentCapabilityCard(
            agent_id="entropy_critic",
            role=self.role,
            kind="entropy_dag",
            skills=(
                SkillDescriptor(
                    name="entropy_audit",
                    description="Audit sequence proposals for ROOT backoff, high surprisal, and MDL support caveats.",
                    origin="builtin_symbolic",
                    domains=("evaluation", "information_theory"),
                    confidence_basis="mdl_dag",
                    deterministic=True,
                    requires_network=False,
                    limitations="Audits reported metrics only; does not verify external facts.",
                ),
            ),
            tools=_core_tools("review_proposal"),
            supports_structured_commands=True,
        )

    def run(self, task: AgentTask) -> AgentResult:
        if not task.prior_results:
            finding = "Review: planner draft is missing; cannot audit metrics."
            return AgentResult(
                role=self.role,
                content=finding,
                status="needs_review",
                commands=(Command(name="review_proposal", args={"verdict": "revise", "finding": finding}),),
                confidence_basis="exact_rule",
            )
        draft = task.prior_results[0].content
        findings: list[str] = []

        if "using ROOT prior" in draft or "First step rule: d=0" in draft:
            findings.append(
                "backoff-to-ROOT warning: sparse evidence left no active deeper MDL rule; treat predictions as low-confidence priors"
            )
        surprisal_match = re.search(r"mean_surprisal=([0-9.]+)", draft)
        if surprisal_match and float(surprisal_match.group(1)) > 2.0:
            findings.append(
                f"high entropy / uncertainty gap: mean surprisal ({surprisal_match.group(1)} bits/tok) exceeds 2.0 bits/tok"
            )
        if "be concise" in task.purpose.constraints:
            findings.append("constraint check: keep final synthesis concise while preserving exact entropy diagnostics")
        if "active=0," in draft:
            findings.append("MDL caveat: zero deeper branches beat rule storage cost on this input")

        if not findings:
            content = "Review: MDL-justified rules are active, surprisal is bounded, and bit accounting is complete."
            return AgentResult(
                role=self.role,
                content=content,
                status="ok",
                commands=(Command(name="review_proposal", args={"verdict": "pass", "finding": content}),),
                confidence_basis="mdl_dag",
            )
        content = "Review: " + "; ".join(findings) + "."
        return AgentResult(
            role=self.role,
            content=content,
            status="needs_review",
            commands=(Command(name="review_proposal", args={"verdict": "uncertain", "finding": content[:400]}),),
            confidence_basis="mdl_dag",
        )


class EntropySynthesizer:
    """Synthesizes final traceable output anchored to both purpose and entropy audit."""

    role = "synthesizer"

    def describe_capabilities(self) -> AgentCapabilityCard:
        return AgentCapabilityCard(
            agent_id="entropy_synthesizer",
            role=self.role,
            kind="entropy_dag",
            skills=(
                SkillDescriptor(
                    name="entropy_synthesis",
                    description="Combine entropy-DAG draft output and critic audit with explicit epistemic boundary notes.",
                    origin="builtin_symbolic",
                    domains=("sequence", "evaluation"),
                    confidence_basis="mdl_dag",
                    deterministic=True,
                    requires_network=False,
                ),
            ),
            tools=_core_tools("abstain_honestly"),
            supports_structured_commands=True,
        )

    def run(self, task: AgentTask) -> AgentResult:
        if len(task.prior_results) != 2:
            return AgentResult(
                role=self.role,
                content="Cannot synthesize without both draft and entropy critique.",
                status="abstain",
                commands=(Command(name="abstain_honestly", args={"limitation": "Missing draft or entropy critique."}),),
                confidence_basis="exact_rule",
            )
        draft, review = task.prior_results
        concise = "be concise" in task.purpose.constraints
        lines = draft.content.splitlines()
        summary_lines = lines[:3] if concise else lines
        summary_lines.append(review.content)
        summary_lines.append("Audit boundary: statistical predictability from symbolic counts is not factual truth.")
        return AgentResult(role=self.role, content="\n".join(summary_lines), status="ok", confidence_basis="mdl_dag")


def entropy_manager(
    *,
    engine_config: EngineConfig | None = None,
    sampling_config: SamplingConfig | None = None,
    tokenizer_mode: str = "word",
    train_text: str | None = None,
    policy: SafetyPolicy | None = None,
    command_registry: CommandRegistry | None = None,
    max_calls: int = 3,
    timeout_seconds: float | None = None,
    block_on_injection: bool = False,
    required_skills: tuple[str, ...] = (),
    required_tools: tuple[str, ...] = (),
    enforce_capabilities: bool = False,
) -> tuple[AgentManager, EntropyPlanner]:
    """Construct a bounded 3-role workflow grounded in FactorialLogicEngine."""
    active_policy = policy or SafetyPolicy()
    planner = EntropyPlanner(
        engine_config=engine_config,
        sampling_config=sampling_config,
        tokenizer_mode=tokenizer_mode,
        train_text=train_text,
        policy=active_policy,
    )
    manager = AgentManager(
        planner,
        EntropyCritic(),
        EntropySynthesizer(),
        policy=active_policy,
        command_registry=command_registry,
        max_calls=max_calls,
        timeout_seconds=timeout_seconds,
        task_type="sequence",
        block_on_injection=block_on_injection,
        required_skills=required_skills,
        required_tools=required_tools,
        enforce_capabilities=enforce_capabilities,
    )
    return manager, planner
