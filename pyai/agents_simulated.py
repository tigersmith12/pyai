"""Deterministic simulated planner, critic, and synthesizer workflow."""

from __future__ import annotations

from .agent_core import AgentManager, AgentResult, AgentTask, _core_tools
from .capabilities import AgentCapabilityCard, SkillDescriptor
from .policy import SafetyPolicy
from .protocol import Command, CommandRegistry


class SimulatedPlanner:
    """Deterministic stand-in used to test orchestration without a live model."""

    role = "planner"

    def describe_capabilities(self) -> AgentCapabilityCard:
        return AgentCapabilityCard(
            agent_id="simulated_planner",
            role=self.role,
            kind="simulated",
            skills=(
                SkillDescriptor(
                    name="planning_template",
                    description="Produce an ordered, reversible starter checklist anchored to user constraints.",
                    origin="builtin_symbolic",
                    domains=("planning",),
                    confidence_basis="heuristic",
                    deterministic=True,
                    requires_network=False,
                    limitations="Template-only plan; does not verify external state.",
                ),
            ),
            tools=_core_tools("draft_plan"),
            supports_structured_commands=True,
        )

    def run(self, task: AgentTask) -> AgentResult:
        content = (
            f"Plan for: {task.request.strip()}\n"
            "1. Define what 'done' looks like and note any constraints.\n"
            "2. Break the work into small, reversible actions.\n"
            "3. Complete the highest-priority action and record the result.\n"
            "4. Review progress and adjust the next step."
        )
        goal_arg = task.purpose.goal[:300] or "Draft a plan"
        return AgentResult(
            role=self.role,
            content=content,
            status="ok",
            commands=(Command(name="draft_plan", args={"goal": goal_arg, "max_steps": 5}),),
            confidence_basis="heuristic",
        )


class SimulatedCritic:
    """A deterministic reviewer that identifies one useful completion criterion."""

    role = "critic"

    def describe_capabilities(self) -> AgentCapabilityCard:
        return AgentCapabilityCard(
            agent_id="simulated_critic",
            role=self.role,
            kind="simulated",
            skills=(
                SkillDescriptor(
                    name="proposal_review",
                    description="Check draft plans against stated completion criteria.",
                    origin="builtin_symbolic",
                    domains=("planning", "evaluation"),
                    confidence_basis="heuristic",
                    deterministic=True,
                    requires_network=False,
                    limitations="Checks completion-criterion phrasing only.",
                ),
            ),
            tools=_core_tools("review_proposal"),
            supports_structured_commands=True,
        )

    def run(self, task: AgentTask) -> AgentResult:
        if not task.prior_results:
            finding = "The draft is missing; ask the planner to try again."
            return AgentResult(
                role=self.role,
                content=finding,
                status="needs_review",
                commands=(Command(name="review_proposal", args={"verdict": "revise", "finding": finding}),),
                confidence_basis="heuristic",
            )
        draft = task.prior_results[0].content.lower()
        needs_completion_check = any(
            "complete" in criterion.lower() or "completion" in criterion.lower()
            for criterion in task.purpose.success_criteria
        )
        if needs_completion_check and "stop when" not in draft:
            content = "Review: against the purpose's completion criterion, add a clear stopping condition."
            verdict = "revise"
            status = "needs_review"
        else:
            content = "Review: the draft appears to address the purpose's stated success criteria."
            verdict = "pass"
            status = "ok"
        return AgentResult(
            role=self.role,
            content=content,
            status=status,
            commands=(Command(name="review_proposal", args={"verdict": verdict, "finding": content[:400]}),),
            confidence_basis="heuristic",
        )


class SimulatedSynthesizer:
    """Combines the simulated draft and review into one user-facing plan."""

    role = "synthesizer"

    def describe_capabilities(self) -> AgentCapabilityCard:
        return AgentCapabilityCard(
            agent_id="simulated_synthesizer",
            role=self.role,
            kind="simulated",
            skills=(
                SkillDescriptor(
                    name="plan_synthesis",
                    description="Merge planner draft and critic review into a final checklist.",
                    origin="builtin_symbolic",
                    domains=("planning",),
                    confidence_basis="heuristic",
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
                content="Cannot synthesize without both a draft and a review.",
                status="abstain",
                commands=(Command(name="abstain_honestly", args={"limitation": "Missing planner draft or critic review."}),),
                confidence_basis="exact_rule",
            )
        draft, review = task.prior_results
        content = draft.content
        needs_completion_check = any(
            "complete" in criterion.lower() or "completion" in criterion.lower()
            for criterion in task.purpose.success_criteria
        )
        if needs_completion_check and "stopping condition" in review.content.lower():
            content += "\n5. Stop when the goal's completion condition is met."
        return AgentResult(role=self.role, content=content, status="ok", confidence_basis="heuristic")


def simulated_manager(
    *,
    policy: SafetyPolicy | None = None,
    command_registry: CommandRegistry | None = None,
    max_calls: int = 3,
    timeout_seconds: float | None = None,
    block_on_injection: bool = False,
    required_skills: tuple[str, ...] = (),
    required_tools: tuple[str, ...] = (),
    enforce_capabilities: bool = False,
) -> AgentManager:
    """Construct the built-in deterministic planner/critic/synthesizer workflow."""
    return AgentManager(
        SimulatedPlanner(),
        SimulatedCritic(),
        SimulatedSynthesizer(),
        policy=policy,
        command_registry=command_registry,
        max_calls=max_calls,
        timeout_seconds=timeout_seconds,
        task_type="planning",
        block_on_injection=block_on_injection,
        required_skills=required_skills,
        required_tools=required_tools,
        enforce_capabilities=enforce_capabilities,
    )
