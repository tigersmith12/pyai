"""Core bounded multi-agent manager, data models, and context minimization.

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

from .capabilities import TeamCapabilityReport, discover_team_capabilities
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

_CORE_REGISTRY = default_command_registry()

_REDACT_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?i)\b(api[_-]?key|secret|password|passwd|(?:auth|access)[_-]?token|token)\s*[:=]\s*['\"]?[^\s'\"]+['\"]?"),
    re.compile(r"\b(?:sk|ghp|gho|xox[baprs])-[A-Za-z0-9_-]{12,}\b"),
)
_DISAGREEMENT_RE = re.compile(
    r"\b(disagree|gap|missing|risk|unsupported|sparse|high entropy|backoff|conflict|caveat|stop|warning)\b",
    re.I,
)


def _core_tools(*names: str) -> tuple[CommandSpec, ...]:
    """Fetch canonical host CommandSpecs so built-in agents stay schema-synced."""
    specs: list[CommandSpec] = []
    for name in names:
        spec = _CORE_REGISTRY.get(name)
        if spec is None:
            raise KeyError(f"Unknown core command spec: {name!r}")
        specs.append(spec)
    return tuple(specs)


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
    if not done.wait(timeout=timeout_seconds):
        return None, None, True
    return outcome[0], failure[0], False


def _early_stop(
    *,
    t_start: float,
    text: str,
    allowed: bool,
    gate: GateResult,
    purpose: PurposeSeed,
    agent_calls: int,
    checks: list[str],
    correlation_id: str,
    stop_reason: str,
    perception: Perception,
    results: list[AgentResult] = (),  # type: ignore[assignment]
    observations: list[Observation] = (),  # type: ignore[assignment]
    stopped_at: str | None = None,
    disagreement_flagged: bool = False,
    capabilities: TeamCapabilityReport | None = None,
) -> AgentRun:
    return AgentRun(
        text=text,
        allowed=allowed,
        completed=False,
        gate=gate,
        purpose=purpose,
        agent_calls=agent_calls,
        results=tuple(results),
        stopped_at=stopped_at,
        disagreement_flagged=disagreement_flagged,
        latency_ms=round((time.perf_counter() - t_start) * 1000.0, 3),
        verification_checks=tuple(checks),
        correlation_id=correlation_id,
        stop_reason=stop_reason,
        perception=perception,
        command_observations=tuple(observations),
        capabilities=capabilities,
    )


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

    def _validate_command(
        self,
        cmd: Command,
        *,
        correlation_id: str,
        gate_context: str,
    ) -> Observation:
        if self.pack_registry is not None:
            from .pack_bridge import execute_if_pack_read

            return execute_if_pack_read(
                cmd,
                self.command_registry,
                self.pack_registry,  # type: ignore[arg-type]
                correlation_id=correlation_id,
                context=gate_context,
                timeout_seconds=self.timeout_seconds,
            )
        return self.command_registry.validate(cmd, correlation_id=correlation_id)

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
            return _early_stop(
                t_start=t_start, text=gate.reason, allowed=False, gate=gate, purpose=purpose,
                agent_calls=0, checks=["pre-execution safety gate denied request"],
                correlation_id=correlation_id, stop_reason="blocked_by_policy", perception=perception,
            )

        if self.block_on_injection and perception.injection_risk:
            return _early_stop(
                t_start=t_start,
                text="This request triggered high-severity prompt override or control-token guards and was stopped before agent execution.",
                allowed=False,
                gate=GateResult(
                    allowed=False,
                    rule="injection_guard",
                    reason="High-severity override or spoofed control-token trigger detected.",
                ),
                purpose=purpose, agent_calls=0,
                checks=["blocked by strict injection guard before agent calls"],
                correlation_id=correlation_id, stop_reason="blocked_by_injection", perception=perception,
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
                return _early_stop(
                    t_start=t_start,
                    text=f"Agent team cannot safely run this task ({'; '.join(details) or 'capability check failed'}).",
                    allowed=True, gate=gate, purpose=purpose, agent_calls=0,
                    checks=["capability handshake failed before agent calls"],
                    correlation_id=correlation_id, stop_reason="capability_mismatch",
                    perception=perception, capabilities=capability_report,
                )

        safe_context = minimize_context(context, max_chars=self.max_context_chars)
        objectives = {
            "planner": "Draft a proposal for the purpose seed.",
            "critic": "Audit draft vs purpose seed and observations.",
            "synthesizer": "Synthesize final answer from purpose seed, critique, and observations.",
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
                return _early_stop(
                    t_start=t_start,
                    text=f"The workflow stopped at its {self.max_calls}-call limit before synthesis; no final answer was produced.",
                    allowed=True, gate=gate, purpose=purpose, agent_calls=calls,
                    checks=checks + [f"stopped at call limit before {role}"],
                    correlation_id=correlation_id, stop_reason="call_limit", perception=perception,
                    results=results, observations=observations, stopped_at=role,
                    disagreement_flagged=disagreement_flagged,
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
                role=role, objective=objectives[role], purpose=purpose, request=request,
                context=safe_context, prior_results=tuple(results), envelope=envelope,
                perception=perception, correlation_id=correlation_id,
            )
            calls += 1
            result, exc, timed_out = _run_with_optional_timeout(self._agents[role], task, self.timeout_seconds)

            if timed_out:
                return _early_stop(
                    t_start=t_start,
                    text=f"The {role} agent timed out after {self.timeout_seconds}s; no final answer was produced.",
                    allowed=True, gate=gate, purpose=purpose, agent_calls=calls,
                    checks=checks + [f"{role} agent timed out"],
                    correlation_id=correlation_id, stop_reason="timeout", perception=perception,
                    results=results, observations=observations, stopped_at=role,
                    disagreement_flagged=disagreement_flagged,
                )
            if exc is not None:
                return _early_stop(
                    t_start=t_start,
                    text=f"The {role} agent failed ({type(exc).__name__}); no final answer was produced.",
                    allowed=True, gate=gate, purpose=purpose, agent_calls=calls,
                    checks=checks + [f"{role} agent raised {type(exc).__name__}"],
                    correlation_id=correlation_id, stop_reason="malformed_output", perception=perception,
                    results=results, observations=observations, stopped_at=role,
                    disagreement_flagged=disagreement_flagged,
                )
            if (
                not isinstance(result, AgentResult)
                or result.role != role
                or not isinstance(result.content, str)
                or result.status not in RESULT_STATUSES
            ):
                return _early_stop(
                    t_start=t_start,
                    text=f"The {role} agent returned an invalid result; no final answer was produced.",
                    allowed=True, gate=gate, purpose=purpose, agent_calls=calls,
                    checks=checks + [f"{role} agent returned malformed result"],
                    correlation_id=correlation_id, stop_reason="malformed_output", perception=perception,
                    results=results, observations=observations, stopped_at=role,
                    disagreement_flagged=disagreement_flagged,
                )

            clean_content, extracted_reasoning = strip_reasoning_blocks(result.content)
            if not clean_content:
                return _early_stop(
                    t_start=t_start,
                    text=f"The {role} agent returned an invalid result; no final answer was produced.",
                    allowed=True, gate=gate, purpose=purpose, agent_calls=calls,
                    checks=checks + [f"{role} agent returned empty visible content"],
                    correlation_id=correlation_id, stop_reason="malformed_output", perception=perception,
                    results=results, observations=observations, stopped_at=role,
                    disagreement_flagged=disagreement_flagged,
                )
            merged_reasoning = "\n".join(x for x in (result.reasoning, extracted_reasoning) if x)
            normalized_result = AgentResult(
                role=result.role, content=clean_content, status=result.status,
                commands=result.commands, reasoning=merged_reasoning,
                confidence_basis=result.confidence_basis,
            )

            for cmd in normalized_result.commands:
                obs = self._validate_command(cmd, correlation_id=correlation_id, gate_context=gate_context)
                observations.append(obs)
                if obs.status != "ok":
                    return _early_stop(
                        t_start=t_start,
                        text=f"The {role} agent emitted an invalid command ({obs.summary}); no final answer was produced.",
                        allowed=True, gate=gate, purpose=purpose, agent_calls=calls,
                        checks=checks + [f"{role} command validation failed: {obs.command_name}"],
                        correlation_id=correlation_id, stop_reason="validation_error", perception=perception,
                        results=results, observations=observations, stopped_at=role,
                        disagreement_flagged=disagreement_flagged,
                    )

            output_gate = self.policy.evaluate(
                request, gate_context, Action(skill="agent_output", description=normalized_result.content),
            )
            if not output_gate.allowed:
                return _early_stop(
                    t_start=t_start, text=output_gate.reason, allowed=False, gate=output_gate,
                    purpose=purpose, agent_calls=calls,
                    checks=checks + [f"{role} proposal blocked by safety policy"],
                    correlation_id=correlation_id, stop_reason="blocked_by_policy", perception=perception,
                    observations=observations, stopped_at=role, disagreement_flagged=disagreement_flagged,
                )

            if normalized_result.status == "escalate":
                results.append(normalized_result)
                return _early_stop(
                    t_start=t_start, text=normalized_result.content, allowed=True, gate=gate,
                    purpose=purpose, agent_calls=calls,
                    checks=checks + [f"{role} requested escalation"],
                    correlation_id=correlation_id, stop_reason="escalated", perception=perception,
                    results=results, observations=observations, stopped_at=role, disagreement_flagged=True,
                )

            if normalized_result.status == "abstain":
                results.append(normalized_result)
                return _early_stop(
                    t_start=t_start, text=normalized_result.content, allowed=True, gate=gate,
                    purpose=purpose, agent_calls=calls,
                    checks=checks + [f"{role} abstained honestly"],
                    correlation_id=correlation_id, stop_reason="abstained", perception=perception,
                    results=results, observations=observations, stopped_at=role,
                    disagreement_flagged=disagreement_flagged,
                )

            if role == "critic" and (normalized_result.status == "needs_review" or _DISAGREEMENT_RE.search(normalized_result.content)):
                disagreement_flagged = True
                checks.append("critic flagged a gap, disagreement, or uncertainty for synthesis")
            else:
                checks.append(f"{role} proposal passed structure and safety checks")
            results.append(normalized_result)

        return AgentRun(
            text=results[-1].content,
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
