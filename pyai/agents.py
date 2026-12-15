"""Bounded multi-agent orchestration backed by deterministic or entropy-driven agents.

Agents return proposals only. The manager gates the raw request and every agent
result, minimizes context passed to agents, enforces call and optional timeout
limits, records critic disagreements, and never grants agents direct tool access.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import re
import threading
import time
from typing import Protocol

from .capabilities import (
    AgentCapabilityCard,
    SkillDescriptor,
    TeamCapabilityReport,
    discover_team_capabilities,
)
from .factorial_tree import EngineConfig, FactorialLogicEngine
from .intent import build_purpose_seed
from .models import Action, GateResult, PurposeSeed
from .policy import SafetyPolicy
from .protocol import (
    RESULT_STATUSES,
    AgentEnvelope,
    Command,
    CommandRegistry,
    CommandSpec,
    Observation,
    Perception,
    default_command_registry,
    new_correlation_id,
    perceive,
    strip_reasoning_blocks,
)
from .sampler import ExecutionHarness, GenerationTrace, SamplingConfig
from .tokenizer import Tokenizer

_CORE_REGISTRY = default_command_registry()


def _core_tools(*names: str) -> tuple[CommandSpec, ...]:
    """Fetch canonical host CommandSpecs so built-in agents stay schema-synced."""
    specs: list[CommandSpec] = []
    for name in names:
        spec = _CORE_REGISTRY.get(name)
        if spec is None:
            raise KeyError(f"Unknown core command spec: {name!r}")
        specs.append(spec)
    return tuple(specs)

_REDACT_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?i)\b(api[_-]?key|secret|password|passwd|(?:auth|access)[_-]?token|token)\s*[:=]\s*['\"]?[^\s'\"]+['\"]?"),
    re.compile(r"\b(?:sk|ghp|gho|xox[baprs])-[A-Za-z0-9_-]{12,}\b"),
)
_DISAGREEMENT_RE = re.compile(
    r"\b(disagree|gap|missing|risk|unsupported|sparse|high entropy|backoff|conflict|caveat|stop|warning)\b",
    re.I,
)


def minimize_context(context: str, *, max_chars: int = 1200) -> str:
    """Trim redundant whitespace, redact secret-like fields, and cap length.

    Note: SafetyPolicy always inspects the raw unredacted context first so
    harmful text cannot be obscured from the gate by redaction.
    """
    if not context or not context.strip():
        return ""
    cleaned_lines: list[str] = []
    for raw_line in context.splitlines():
        line = " ".join(raw_line.split())
        if not line:
            continue
        for pattern in _REDACT_PATTERNS:
            line = pattern.sub(lambda m: f"{m.group(1)}=[REDACTED]" if m.lastindex else "[REDACTED]", line)
        if not cleaned_lines or cleaned_lines[-1] != line:
            cleaned_lines.append(line)
    minimized = "\n".join(cleaned_lines)
    if max_chars > 0 and len(minimized) > max_chars:
        minimized = minimized[: max(0, max_chars - 16)].rstrip() + " [TRUNCATED]"
    return minimized


@dataclass(frozen=True)
class AgentTask:
    """A role-specific task anchored to the shared, immutable request purpose."""

    role: str
    objective: str
    purpose: PurposeSeed
    request: str
    context: str = ""
    prior_results: tuple["AgentResult", ...] = ()
    envelope: AgentEnvelope | None = None
    perception: Perception | None = None
    correlation_id: str = ""


@dataclass(frozen=True)
class AgentResult:
    """Untrusted proposal returned by an agent with optional structured commands."""

    role: str
    content: str
    status: str = "ok"
    commands: tuple[Command, ...] = ()
    reasoning: str = ""
    confidence_basis: str = "unspecified"


class Agent(Protocol):
    """Interface deterministic, entropy-driven, or future hosted-model agents implement."""

    role: str

    def run(self, task: AgentTask) -> AgentResult:
        """Return a proposal for the assigned task."""
        ...


@dataclass(frozen=True)
class AgentRun:
    """Auditable result of one bounded manager workflow."""

    text: str
    allowed: bool
    completed: bool
    gate: GateResult
    purpose: PurposeSeed
    agent_calls: int
    results: tuple[AgentResult, ...] = ()
    stopped_at: str | None = None
    disagreement_flagged: bool = False
    latency_ms: float = 0.0
    verification_checks: tuple[str, ...] = ()
    correlation_id: str = ""
    stop_reason: str = "completed"
    perception: Perception | None = None
    command_observations: tuple[Observation, ...] = ()
    capabilities: TeamCapabilityReport | None = None

    def to_dict(self) -> dict[str, object]:
        payload = asdict(self)
        if self.capabilities is not None:
            payload["capabilities"] = self.capabilities.to_dict()
        return payload


def _run_with_optional_timeout(
    agent: Agent,
    task: AgentTask,
    timeout_seconds: float | None,
) -> tuple[AgentResult | None, Exception | None, bool]:
    """Execute one agent call, optionally guarding wall-clock time."""
    if timeout_seconds is None:
        try:
            return agent.run(task), None, False
        except Exception as exc:
            return None, exc, False

    outcome: list[AgentResult | None] = [None]
    failure: list[Exception | None] = [None]
    done = threading.Event()

    def _worker() -> None:
        try:
            outcome[0] = agent.run(task)
        except Exception as exc:
            failure[0] = exc
        finally:
            done.set()

    thread = threading.Thread(target=_worker, daemon=True)
    thread.start()
    finished = done.wait(timeout=timeout_seconds)
    if not finished:
        return None, None, True
    return outcome[0], failure[0], False


class AgentManager:
    """Runs a fixed planner -> critic -> synthesizer pipeline."""

    ROLES = ("planner", "critic", "synthesizer")

    def __init__(
        self,
        planner: Agent,
        critic: Agent,
        synthesizer: Agent,
        *,
        policy: SafetyPolicy | None = None,
        command_registry: CommandRegistry | None = None,
        pack_registry: object | None = None,
        max_calls: int = 3,
        max_context_chars: int = 1200,
        timeout_seconds: float | None = None,
        task_type: str = "planning",
        block_on_injection: bool = False,
        required_skills: tuple[str, ...] = (),
        required_tools: tuple[str, ...] = (),
        enforce_capabilities: bool = False,
        allow_write_tools: bool = False,
        allow_approval_tools: bool = False,
        allow_network: bool = False,
    ) -> None:
        if not 1 <= max_calls <= len(self.ROLES):
            raise ValueError(f"max_calls must be between 1 and {len(self.ROLES)}")
        if timeout_seconds is not None and timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be > 0 when provided")
        supplied = (planner, critic, synthesizer)
        for expected, agent in zip(self.ROLES, supplied):
            if agent.role != expected:
                raise ValueError(f"Expected a {expected!r} agent, got {agent.role!r}")
        self._agents = dict(zip(self.ROLES, supplied))
        self.policy = policy or SafetyPolicy()
        base_registry = command_registry or default_command_registry()
        self.pack_registry = pack_registry
        if pack_registry is not None:
            from .pack_bridge import build_merged_registry

            self.command_registry = build_merged_registry(base_registry, pack_registry)  # type: ignore[arg-type]
        else:
            self.command_registry = base_registry
        self.max_calls = max_calls
        self.max_context_chars = max_context_chars
        self.timeout_seconds = timeout_seconds
        self.task_type = task_type
        self.block_on_injection = block_on_injection
        self.required_skills = tuple(required_skills)
        self.required_tools = tuple(required_tools)
        self.enforce_capabilities = enforce_capabilities or bool(self.required_skills) or bool(self.required_tools)
        self.allow_write_tools = allow_write_tools
        self.allow_approval_tools = allow_approval_tools
        self.allow_network = allow_network

    def discover_capabilities(
        self,
        *,
        correlation_id: str | None = None,
        required_skills: tuple[str, ...] | None = None,
        required_tools: tuple[str, ...] | None = None,
    ) -> TeamCapabilityReport:
        """Query and host-audit skills and tool lists across all agent roles."""
        return discover_team_capabilities(
            self._agents,
            registry=self.command_registry,
            correlation_id=correlation_id,
            required_skills=self.required_skills if required_skills is None else required_skills,
            required_tools=self.required_tools if required_tools is None else required_tools,
            timeout_seconds=self.timeout_seconds,
            allow_write_tools=self.allow_write_tools,
            allow_approval_tools=self.allow_approval_tools,
            allow_network=self.allow_network,
        )

    def run(self, request: str, context: str = "") -> AgentRun:
        """Perceive signals, seed intent, gate raw inputs, envelope data, then run bounded roles."""
        t_start = time.perf_counter()
        correlation_id = new_correlation_id()
        perception = perceive(request, context, trust_tier="user_data")
        purpose = build_purpose_seed(request, context, task_type=self.task_type)
        purpose_context = "\n".join((
            f"Purpose goal: {purpose.goal}",
            f"Success criteria: {'; '.join(purpose.success_criteria)}",
            f"Constraints: {'; '.join(purpose.constraints) or 'none stated'}",
            f"Non-goals: {'; '.join(purpose.non_goals)}",
            f"Exploration guidance: {purpose.exploration_guidance}",
        ))
        gate_context = f"{context}\n{purpose_context}".strip()
        preview = Action(
            skill=f"multi_agent_{self.task_type}",
            description=f"Draft, review, and synthesize a result for this purpose: {purpose.goal}",
        )
        gate = self.policy.evaluate(request, gate_context, preview)
        if not gate.allowed:
            return AgentRun(
                text=gate.reason,
                allowed=False,
                completed=False,
                gate=gate,
                purpose=purpose,
                agent_calls=0,
                latency_ms=round((time.perf_counter() - t_start) * 1000.0, 3),
                verification_checks=("pre-execution safety gate denied request",),
                correlation_id=correlation_id,
                stop_reason="blocked_by_policy",
                perception=perception,
            )

        if self.block_on_injection and perception.injection_risk:
            return AgentRun(
                text="This request triggered high-severity prompt override or control-token guards and was stopped before agent execution.",
                allowed=False,
                completed=False,
                gate=GateResult(
                    allowed=False,
                    rule="injection_guard",
                    reason="High-severity override or spoofed control-token trigger detected.",
                ),
                purpose=purpose,
                agent_calls=0,
                latency_ms=round((time.perf_counter() - t_start) * 1000.0, 3),
                verification_checks=("blocked by strict injection guard before agent calls",),
                correlation_id=correlation_id,
                stop_reason="blocked_by_injection",
                perception=perception,
            )

        capability_report: TeamCapabilityReport | None = None
        if self.enforce_capabilities:
            capability_report = self.discover_capabilities(correlation_id=correlation_id)
            if not capability_report.team_ready:
                details: list[str] = []
                if capability_report.missing_skills:
                    details.append(f"missing skills: {', '.join(capability_report.missing_skills)}")
                if capability_report.missing_tools:
                    details.append(f"missing tools: {', '.join(capability_report.missing_tools)}")
                unready = [a.role for a in capability_report.audits if not a.ready]
                if unready:
                    details.append(f"failed capability audit: {', '.join(unready)}")
                return AgentRun(
                    text=f"Agent team cannot safely run this task ({'; '.join(details) or 'capability check failed'}).",
                    allowed=True,
                    completed=False,
                    gate=gate,
                    purpose=purpose,
                    agent_calls=0,
                    latency_ms=round((time.perf_counter() - t_start) * 1000.0, 3),
                    verification_checks=("capability handshake failed before agent calls",),
                    correlation_id=correlation_id,
                    stop_reason="capability_mismatch",
                    perception=perception,
                    capabilities=capability_report,
                )

        safe_context = minimize_context(context, max_chars=self.max_context_chars)
        objectives = {
            "planner": "Draft a grounded proposal aligned to the purpose seed.",
            "critic": "Audit the planner's draft against the purpose seed and any tool observations.",
            "synthesizer": "Synthesize a final response anchored to the purpose seed, critique, and tool observations.",
        }
        results: list[AgentResult] = []
        observations: list[Observation] = []
        checks: list[str] = ["pre-execution safety gate passed"]
        if perception.injection_risk:
            checks.append("override/control-token trigger detected and isolated inside <data> envelope")
        disagreement_flagged = False
        calls = 0
        allowed_commands = self.command_registry.names()
        signal_labels = tuple(f"{sig.category}:{sig.name}" for sig in perception.signals)

        for role in self.ROLES:
            if calls >= self.max_calls:
                return AgentRun(
                    text=f"The workflow stopped at its {self.max_calls}-call limit before synthesis; no final answer was produced.",
                    allowed=True,
                    completed=False,
                    gate=gate,
                    purpose=purpose,
                    agent_calls=calls,
                    results=tuple(results),
                    stopped_at=role,
                    disagreement_flagged=disagreement_flagged,
                    latency_ms=round((time.perf_counter() - t_start) * 1000.0, 3),
                    verification_checks=tuple(checks + [f"stopped at call limit before {role}"]),
                    correlation_id=correlation_id,
                    stop_reason="call_limit",
                    perception=perception,
                    command_observations=tuple(observations),
                )

            envelope = AgentEnvelope(
                correlation_id=correlation_id,
                role=role,
                objective=objectives[role],
                purpose_goal=purpose.goal,
                success_criteria=purpose.success_criteria,
                constraints=purpose.constraints,
                non_goals=purpose.non_goals,
                allowed_commands=allowed_commands,
                user_data=perception.sanitized_text,
                context_data=safe_context,
                prior_proposals=tuple((r.role, r.content) for r in results),
                observations=tuple(observations),
                remaining_calls=self.max_calls - calls,
                detected_signals=signal_labels,
                injection_risk=perception.injection_risk,
            )
            task = AgentTask(
                role=role,
                objective=objectives[role],
                purpose=purpose,
                request=request,
                context=safe_context,
                prior_results=tuple(results),
                envelope=envelope,
                perception=perception,
                correlation_id=correlation_id,
            )
            calls += 1
            agent = self._agents[role]
            result, exc, timed_out = _run_with_optional_timeout(agent, task, self.timeout_seconds)

            if timed_out:
                return AgentRun(
                    text=f"The {role} agent timed out after {self.timeout_seconds}s; no final answer was produced.",
                    allowed=True,
                    completed=False,
                    gate=gate,
                    purpose=purpose,
                    agent_calls=calls,
                    results=tuple(results),
                    stopped_at=role,
                    disagreement_flagged=disagreement_flagged,
                    latency_ms=round((time.perf_counter() - t_start) * 1000.0, 3),
                    verification_checks=tuple(checks + [f"{role} agent timed out"]),
                    correlation_id=correlation_id,
                    stop_reason="timeout",
                    perception=perception,
                    command_observations=tuple(observations),
                )

            if exc is not None:
                return AgentRun(
                    text=f"The {role} agent failed ({type(exc).__name__}); no final answer was produced.",
                    allowed=True,
                    completed=False,
                    gate=gate,
                    purpose=purpose,
                    agent_calls=calls,
                    results=tuple(results),
                    stopped_at=role,
                    disagreement_flagged=disagreement_flagged,
                    latency_ms=round((time.perf_counter() - t_start) * 1000.0, 3),
                    verification_checks=tuple(checks + [f"{role} agent raised {type(exc).__name__}"]),
                    correlation_id=correlation_id,
                    stop_reason="malformed_output",
                    perception=perception,
                    command_observations=tuple(observations),
                )

            if (
                not isinstance(result, AgentResult)
                or result.role != role
                or not isinstance(result.content, str)
                or result.status not in RESULT_STATUSES
            ):
                return AgentRun(
                    text=f"The {role} agent returned an invalid result; no final answer was produced.",
                    allowed=True,
                    completed=False,
                    gate=gate,
                    purpose=purpose,
                    agent_calls=calls,
                    results=tuple(results),
                    stopped_at=role,
                    disagreement_flagged=disagreement_flagged,
                    latency_ms=round((time.perf_counter() - t_start) * 1000.0, 3),
                    verification_checks=tuple(checks + [f"{role} agent returned malformed result"]),
                    correlation_id=correlation_id,
                    stop_reason="malformed_output",
                    perception=perception,
                    command_observations=tuple(observations),
                )

            # Strip inline reasoning blocks (<thinking>/<scratchpad>) before gating/forwarding.
            clean_content, extracted_reasoning = strip_reasoning_blocks(result.content)
            if not clean_content:
                return AgentRun(
                    text=f"The {role} agent returned an invalid result; no final answer was produced.",
                    allowed=True,
                    completed=False,
                    gate=gate,
                    purpose=purpose,
                    agent_calls=calls,
                    results=tuple(results),
                    stopped_at=role,
                    disagreement_flagged=disagreement_flagged,
                    latency_ms=round((time.perf_counter() - t_start) * 1000.0, 3),
                    verification_checks=tuple(checks + [f"{role} agent returned empty visible content"]),
                    correlation_id=correlation_id,
                    stop_reason="malformed_output",
                    perception=perception,
                    command_observations=tuple(observations),
                )
            merged_reasoning = "\n".join(x for x in (result.reasoning, extracted_reasoning) if x)
            normalized_result = AgentResult(
                role=result.role,
                content=clean_content,
                status=result.status,
                commands=result.commands,
                reasoning=merged_reasoning,
                confidence_basis=result.confidence_basis,
            )

            # Validate every structured command; execute ONLY allowlisted read-only pack commands.
            for cmd in normalized_result.commands:
                if self.pack_registry is not None:
                    from .pack_bridge import execute_if_pack_read

                    obs = execute_if_pack_read(
                        cmd,
                        self.command_registry,
                        self.pack_registry,  # type: ignore[arg-type]
                        correlation_id=correlation_id,
                        context=gate_context,
                        timeout_seconds=self.timeout_seconds,
                    )
                else:
                    obs = self.command_registry.validate(cmd, correlation_id=correlation_id)
                observations.append(obs)
                if obs.status != "ok":
                    return AgentRun(
                        text=f"The {role} agent emitted an invalid command ({obs.summary}); no final answer was produced.",
                        allowed=True,
                        completed=False,
                        gate=gate,
                        purpose=purpose,
                        agent_calls=calls,
                        results=tuple(results),
                        stopped_at=role,
                        disagreement_flagged=disagreement_flagged,
                        latency_ms=round((time.perf_counter() - t_start) * 1000.0, 3),
                        verification_checks=tuple(checks + [f"{role} command validation failed: {obs.command_name}"]),
                        correlation_id=correlation_id,
                        stop_reason="validation_error",
                        perception=perception,
                        command_observations=tuple(observations),
                    )

            output_gate = self.policy.evaluate(
                request,
                gate_context,
                Action(skill="agent_output", description=normalized_result.content),
            )
            if not output_gate.allowed:
                # Do not return or forward the rejected proposal or any partial answer.
                return AgentRun(
                    text=output_gate.reason,
                    allowed=False,
                    completed=False,
                    gate=output_gate,
                    purpose=purpose,
                    agent_calls=calls,
                    stopped_at=role,
                    disagreement_flagged=disagreement_flagged,
                    latency_ms=round((time.perf_counter() - t_start) * 1000.0, 3),
                    verification_checks=tuple(checks + [f"{role} proposal blocked by safety policy"]),
                    correlation_id=correlation_id,
                    stop_reason="blocked_by_policy",
                    perception=perception,
                    command_observations=tuple(observations),
                )

            if normalized_result.status == "escalate":
                results.append(normalized_result)
                return AgentRun(
                    text=normalized_result.content,
                    allowed=True,
                    completed=False,
                    gate=gate,
                    purpose=purpose,
                    agent_calls=calls,
                    results=tuple(results),
                    stopped_at=role,
                    disagreement_flagged=True,
                    latency_ms=round((time.perf_counter() - t_start) * 1000.0, 3),
                    verification_checks=tuple(checks + [f"{role} requested escalation"]),
                    correlation_id=correlation_id,
                    stop_reason="escalated",
                    perception=perception,
                    command_observations=tuple(observations),
                )

            if normalized_result.status == "abstain":
                results.append(normalized_result)
                return AgentRun(
                    text=normalized_result.content,
                    allowed=True,
                    completed=False,
                    gate=gate,
                    purpose=purpose,
                    agent_calls=calls,
                    results=tuple(results),
                    stopped_at=role,
                    disagreement_flagged=disagreement_flagged,
                    latency_ms=round((time.perf_counter() - t_start) * 1000.0, 3),
                    verification_checks=tuple(checks + [f"{role} abstained honestly"]),
                    correlation_id=correlation_id,
                    stop_reason="abstained",
                    perception=perception,
                    command_observations=tuple(observations),
                )

            if role == "critic" and (normalized_result.status == "needs_review" or _DISAGREEMENT_RE.search(normalized_result.content)):
                disagreement_flagged = True
                checks.append("critic flagged a gap, disagreement, or uncertainty for synthesis")
            else:
                checks.append(f"{role} proposal passed structure and safety checks")
            results.append(normalized_result)

        final_text = results[-1].content
        return AgentRun(
            text=final_text,
            allowed=True,
            completed=True,
            gate=gate,
            purpose=purpose,
            agent_calls=calls,
            results=tuple(results),
            disagreement_flagged=disagreement_flagged,
            latency_ms=round((time.perf_counter() - t_start) * 1000.0, 3),
            verification_checks=tuple(checks),
            correlation_id=correlation_id,
            stop_reason="completed",
            perception=perception,
            command_observations=tuple(observations),
            capabilities=capability_report,
        )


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
        if concise:
            summary_lines = lines[:3]
        else:
            summary_lines = lines
        summary_lines.append(review.content)
        summary_lines.append("Audit boundary: statistical predictability from symbolic counts is not factual truth.")
        return AgentResult(role=self.role, content="\n".join(summary_lines), status="ok", confidence_basis="mdl_dag")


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
