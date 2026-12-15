"""Agent capability, implanted-skill, and tool-list discovery protocol.

Follows open-source discovery patterns (capability cards + tools/list handshakes)
under strict zero-trust separation:

1. **Declared (self-reported)** capabilities returned by an agent via
   ``describe_capabilities()`` carry ``trust_tier="agent_proposal"``. An agent
   or future external model plugin may claim skills it does not possess, declare
   unapproved ``write`` tools, or embed prompt-injection payloads inside tool or
   skill descriptions ("tool poisoning").
2. **Audited (host-verified)** capabilities pass through
   ``audit_agent_capabilities()``, which:
   - validates protocol version, role match, and schema structure;
   - scans every skill/tool description with ``perceive()`` and quarantines any
     high-severity override or spoofed control-token payload;
   - checks ``side_effect`` (``read``/``propose``/``write``), approval gates, and
     network flags against host policy;
   - compares declared tool contracts against the host ``CommandRegistry`` to
     detect unregistered tools or schema drift (mismatched side-effect or
     required arguments);
   - computes effective granted skills/tools and missing task requirements.
3. **Legacy fallback**: agents implementing only ``role`` and ``run()`` receive
   an explicit ``inferred_legacy`` card with zero assumed skills or tools.

Pure Python standard library only; zero neural dependencies.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import re
import threading
from typing import Any, Callable, Protocol, runtime_checkable

from .protocol import (
    CommandRegistry,
    CommandSpec,
    escape_delimiters,
    new_correlation_id,
    perceive,
)

CAPABILITY_PROTOCOL_VERSION = "1.0"

SKILL_ORIGINS: tuple[str, ...] = (
    "builtin_symbolic",
    "implanted_model",
    "domain_pack",
    "external_tool",
    "declared_unverified",
)

AGENT_KINDS: tuple[str, ...] = (
    "deterministic_local",
    "simulated",
    "entropy_dag",
    "local_model_plugin",
    "hosted_model_plugin",
    "legacy",
)

_SKILL_NAME_RE = re.compile(r"^[a-z][a-z0-9]*(?:_[a-z0-9]+)*$")


@dataclass(frozen=True)
class SkillDescriptor:
    """Metadata describing one deterministic, implanted, or pack-supplied skill."""

    name: str
    description: str
    origin: str = "declared_unverified"
    domains: tuple[str, ...] = ()
    confidence_basis: str = "model_reported"
    deterministic: bool = False
    requires_network: bool = False
    version: str = "1.0"
    limitations: str = ""

    def __post_init__(self) -> None:
        if not _SKILL_NAME_RE.fullmatch(self.name):
            raise ValueError(f"Skill name {self.name!r} must be lowercase snake_case (e.g. 'unit_conversion').")
        if self.origin not in SKILL_ORIGINS:
            raise ValueError(f"Unknown skill origin {self.origin!r}; expected one of {SKILL_ORIGINS}")

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class AgentCapabilityCard:
    """Self-reported capability and tool declaration emitted by an agent."""

    agent_id: str
    role: str
    kind: str = "legacy"
    protocol_version: str = CAPABILITY_PROTOCOL_VERSION
    skills: tuple[SkillDescriptor, ...] = ()
    tools: tuple[CommandSpec, ...] = ()
    modalities: tuple[str, ...] = ("text",)
    max_context_chars: int = 1200
    supports_structured_commands: bool = False
    source: str = "self_reported"  # "self_reported" | "inferred_legacy"
    trust_tier: str = "agent_proposal"
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.kind not in AGENT_KINDS:
            raise ValueError(f"Unknown agent kind {self.kind!r}; expected one of {AGENT_KINDS}")
        if self.max_context_chars < 0:
            raise ValueError("max_context_chars must be >= 0")

    def to_dict(self) -> dict[str, object]:
        data = asdict(self)
        data["tools"] = [tool.schema_summary() for tool in self.tools]
        return data


@dataclass(frozen=True)
class CapabilityRequest:
    """Structured handshake message requesting skills and tool schemas from agents."""

    correlation_id: str
    requester: str = "agent_manager"
    include_skills: bool = True
    include_tools: bool = True
    required_skills: tuple[str, ...] = ()
    required_tools: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class ToolListResponse:
    """Structured reply carrying an agent's declared skills and tool schemas."""

    correlation_id: str
    agent_id: str
    role: str
    protocol_version: str
    skills: tuple[SkillDescriptor, ...] = ()
    tools: tuple[CommandSpec, ...] = ()
    source: str = "self_reported"
    trust_tier: str = "agent_proposal"
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, object]:
        return {
            "correlation_id": self.correlation_id,
            "agent_id": self.agent_id,
            "role": self.role,
            "protocol_version": self.protocol_version,
            "skills": [skill.to_dict() for skill in self.skills],
            "tools": [tool.schema_summary() for tool in self.tools],
            "source": self.source,
            "trust_tier": self.trust_tier,
            "warnings": list(self.warnings),
        }


@runtime_checkable
class CapabilityAwareAgent(Protocol):
    """Optional extension interface implemented by agents that publish capabilities."""

    role: str

    def describe_capabilities(self) -> AgentCapabilityCard:
        """Return this agent's self-reported skills, tool contracts, and limits."""
        ...


@dataclass(frozen=True)
class CapabilityAudit:
    """Host-side audit separating what an agent claimed from what is granted."""

    agent_id: str
    role: str
    kind: str
    source: str
    protocol_ok: bool
    ready: bool
    declared_skills: tuple[str, ...]
    granted_skills: tuple[str, ...]
    declared_tools: tuple[str, ...]
    granted_tools: tuple[str, ...]
    rejected_items: tuple[tuple[str, str], ...] = ()
    poisoned_descriptions: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    response: ToolListResponse | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "agent_id": self.agent_id,
            "role": self.role,
            "kind": self.kind,
            "source": self.source,
            "protocol_ok": self.protocol_ok,
            "ready": self.ready,
            "declared_skills": list(self.declared_skills),
            "granted_skills": list(self.granted_skills),
            "declared_tools": list(self.declared_tools),
            "granted_tools": list(self.granted_tools),
            "rejected_items": [{"item": item, "reason": reason} for item, reason in self.rejected_items],
            "poisoned_descriptions": list(self.poisoned_descriptions),
            "warnings": list(self.warnings),
            "response": self.response.to_dict() if self.response is not None else None,
        }


@dataclass(frozen=True)
class TeamCapabilityReport:
    """Aggregated capability and tool-list audit across a bounded agent team."""

    correlation_id: str
    audits: tuple[CapabilityAudit, ...]
    effective_skills: tuple[str, ...]
    effective_tools: tuple[str, ...]
    required_skills: tuple[str, ...] = ()
    required_tools: tuple[str, ...] = ()
    missing_skills: tuple[str, ...] = ()
    missing_tools: tuple[str, ...] = ()
    team_ready: bool = True

    def to_dict(self) -> dict[str, object]:
        return {
            "correlation_id": self.correlation_id,
            "team_ready": self.team_ready,
            "effective_skills": list(self.effective_skills),
            "effective_tools": list(self.effective_tools),
            "required_skills": list(self.required_skills),
            "required_tools": list(self.required_tools),
            "missing_skills": list(self.missing_skills),
            "missing_tools": list(self.missing_tools),
            "audits": [audit.to_dict() for audit in self.audits],
        }

    def format_text(self) -> str:
        """Render a concise human-readable capability & tool-list audit."""
        lines = [
            f"correlation_id: {self.correlation_id}",
            f"team_ready: {self.team_ready}",
            f"effective_skills: {', '.join(self.effective_skills) or '(none)'}",
            f"effective_tools: {', '.join(self.effective_tools) or '(none)'}",
        ]
        if self.missing_skills:
            lines.append(f"missing_skills: {', '.join(self.missing_skills)}")
        if self.missing_tools:
            lines.append(f"missing_tools: {', '.join(self.missing_tools)}")
        for audit in self.audits:
            lines.append("")
            lines.append(
                f"[{audit.role}] id={audit.agent_id} kind={audit.kind} source={audit.source} ready={audit.ready}"
            )
            lines.append(f"  declared_skills: {', '.join(audit.declared_skills) or '(none)'}")
            lines.append(f"  granted_skills:  {', '.join(audit.granted_skills) or '(none)'}")
            lines.append(f"  declared_tools:  {', '.join(audit.declared_tools) or '(none)'}")
            lines.append(f"  granted_tools:   {', '.join(audit.granted_tools) or '(none)'}")
            for item, reason in audit.rejected_items:
                lines.append(f"  rejected {item}: {escape_delimiters(reason)}")
            for warning in audit.warnings:
                lines.append(f"  warning: {escape_delimiters(warning)}")
        return "\n".join(lines)


def _call_with_optional_timeout(
    fn: Callable[[], AgentCapabilityCard],
    timeout_seconds: float | None,
) -> tuple[AgentCapabilityCard | None, Exception | None, bool]:
    """Run a capability probe without letting a slow plugin block discovery."""
    if timeout_seconds is None:
        try:
            return fn(), None, False
        except Exception as exc:
            return None, exc, False

    outcome: list[AgentCapabilityCard | None] = [None]
    failure: list[Exception | None] = [None]
    done = threading.Event()

    def _worker() -> None:
        try:
            outcome[0] = fn()
        except Exception as exc:
            failure[0] = exc
        finally:
            done.set()

    threading.Thread(target=_worker, daemon=True).start()
    if not done.wait(timeout=timeout_seconds):
        return None, None, True
    return outcome[0], failure[0], False


def _sanitize_skill(skill: SkillDescriptor) -> SkillDescriptor:
    return SkillDescriptor(
        name=skill.name,
        description=escape_delimiters(skill.description),
        origin=skill.origin,
        domains=skill.domains,
        confidence_basis=skill.confidence_basis,
        deterministic=skill.deterministic,
        requires_network=skill.requires_network,
        version=skill.version,
        limitations=escape_delimiters(skill.limitations),
    )


def _sanitize_tool(spec: CommandSpec) -> CommandSpec:
    return CommandSpec(
        name=spec.name,
        purpose=escape_delimiters(spec.purpose),
        when_to_use=escape_delimiters(spec.when_to_use),
        when_not_to_use=escape_delimiters(spec.when_not_to_use),
        side_effect=spec.side_effect,
        idempotent=spec.idempotent,
        requires_approval=spec.requires_approval,
        args=spec.args,
        return_format=escape_delimiters(spec.return_format),
        example=spec.example,
    )


def _schema_drift_reason(declared: CommandSpec, registered: CommandSpec) -> str | None:
    """Verify declared tool contract matches host CommandRegistry invariants."""
    if declared.side_effect != registered.side_effect:
        return (
            f"side_effect mismatch (declared {declared.side_effect!r} vs host {registered.side_effect!r})"
        )
    if registered.requires_approval and not declared.requires_approval:
        return "agent attempted to downgrade requires_approval from True to False"
    reg_args = {arg.name: arg for arg in registered.args}
    decl_args = {arg.name: arg for arg in declared.args}
    missing_req = sorted(name for name, arg in reg_args.items() if arg.required and name not in decl_args)
    if missing_req:
        return f"declared tool omits required host argument(s): {', '.join(missing_req)}"
    extra_args = sorted(set(decl_args) - set(reg_args))
    if extra_args:
        return f"declared tool adds unregistered argument(s): {', '.join(extra_args)}"
    for name, reg_arg in reg_args.items():
        if decl_args[name].arg_type != reg_arg.arg_type:
            return (
                f"argument {name!r} type mismatch "
                f"(declared {decl_args[name].arg_type!r} vs host {reg_arg.arg_type!r})"
            )
        if reg_arg.required and not decl_args[name].required:
            return f"declared tool attempted to make required argument {name!r} optional"
    return None


def audit_agent_capabilities(
    expected_role: str,
    card: AgentCapabilityCard,
    request: CapabilityRequest,
    *,
    registry: CommandRegistry,
    allow_write_tools: bool = False,
    allow_approval_tools: bool = False,
    allow_network: bool = False,
) -> CapabilityAudit:
    """Audit one self-reported capability card against host policy and schemas."""
    warnings: list[str] = []
    rejected: list[tuple[str, str]] = []
    poisoned: list[str] = []

    if card.source == "inferred_legacy":
        warnings.append("agent does not implement describe_capabilities(); capabilities unknown")
    if card.role != expected_role:
        warnings.append(f"declared role {card.role!r} does not match expected role {expected_role!r}")
    protocol_ok = card.protocol_version == CAPABILITY_PROTOCOL_VERSION
    if not protocol_ok:
        warnings.append(
            f"unsupported capability protocol_version {card.protocol_version!r} "
            f"(expected {CAPABILITY_PROTOCOL_VERSION!r})"
        )

    granted_skills: list[str] = []
    safe_skills: list[SkillDescriptor] = []
    seen_skills: set[str] = set()
    for skill in card.skills if request.include_skills else ():
        if not isinstance(skill, SkillDescriptor):
            rejected.append(("skill:<invalid>", "entry is not a SkillDescriptor"))
            continue
        if skill.name in seen_skills:
            rejected.append((f"skill:{skill.name}", "duplicate skill declaration"))
            continue
        seen_skills.add(skill.name)
        desc_perception = perceive(f"{skill.description}\n{skill.limitations}", trust_tier="agent_proposal")
        if desc_perception.injection_risk:
            poisoned.append(f"skill:{skill.name}")
            rejected.append((f"skill:{skill.name}", "high-severity override/control-token in skill description"))
            continue
        if skill.requires_network and not allow_network:
            rejected.append((f"skill:{skill.name}", "requires network access, which is disabled by host policy"))
            continue
        if skill.origin == "declared_unverified":
            warnings.append(f"skill {skill.name!r} is self-reported/unverified; treat outputs as ungrounded")
        safe_skills.append(_sanitize_skill(skill))
        granted_skills.append(skill.name)

    granted_tools: list[str] = []
    safe_tools: list[CommandSpec] = []
    seen_tools: set[str] = set()
    for tool in card.tools if request.include_tools else ():
        if not isinstance(tool, CommandSpec):
            rejected.append(("tool:<invalid>", "entry is not a CommandSpec"))
            continue
        if tool.name in seen_tools:
            rejected.append((f"tool:{tool.name}", "duplicate tool declaration"))
            continue
        seen_tools.add(tool.name)
        tool_text = "\n".join((tool.purpose, tool.when_to_use, tool.when_not_to_use, tool.return_format))
        tool_perception = perceive(tool_text, trust_tier="agent_proposal")
        if tool_perception.injection_risk:
            poisoned.append(f"tool:{tool.name}")
            rejected.append((f"tool:{tool.name}", "high-severity override/control-token in tool description"))
            continue
        if tool.side_effect == "write" and not allow_write_tools:
            rejected.append((f"tool:{tool.name}", "write side_effect is disallowed by host policy"))
            continue
        if tool.requires_approval and not allow_approval_tools:
            rejected.append((f"tool:{tool.name}", "requires_approval tools are disallowed without approval"))
            continue
        registered = registry.get(tool.name)
        if registered is None:
            rejected.append((f"tool:{tool.name}", "tool is not registered in the host CommandRegistry"))
            continue
        drift = _schema_drift_reason(tool, registered)
        if drift is not None:
            rejected.append((f"tool:{tool.name}", f"schema drift against host CommandRegistry: {drift}"))
            continue
        safe_tools.append(_sanitize_tool(tool))
        granted_tools.append(tool.name)

    response = ToolListResponse(
        correlation_id=request.correlation_id,
        agent_id=card.agent_id,
        role=expected_role,
        protocol_version=card.protocol_version,
        skills=tuple(safe_skills),
        tools=tuple(safe_tools),
        source=card.source,
        trust_tier="agent_proposal",
        warnings=tuple(warnings),
    )
    ready = protocol_ok and card.role == expected_role and not poisoned
    return CapabilityAudit(
        agent_id=card.agent_id,
        role=expected_role,
        kind=card.kind,
        source=card.source,
        protocol_ok=protocol_ok,
        ready=ready,
        declared_skills=tuple(s.name for s in card.skills if isinstance(s, SkillDescriptor)),
        granted_skills=tuple(granted_skills),
        declared_tools=tuple(t.name for t in card.tools if isinstance(t, CommandSpec)),
        granted_tools=tuple(granted_tools),
        rejected_items=tuple(rejected),
        poisoned_descriptions=tuple(poisoned),
        warnings=tuple(warnings),
        response=response,
    )


def discover_agent_capabilities(
    expected_role: str,
    agent: Any,
    request: CapabilityRequest,
    *,
    registry: CommandRegistry,
    timeout_seconds: float | None = None,
    allow_write_tools: bool = False,
    allow_approval_tools: bool = False,
    allow_network: bool = False,
) -> CapabilityAudit:
    """Query one agent's capability card safely and return a host-audited record."""
    if not hasattr(agent, "describe_capabilities") or not callable(agent.describe_capabilities):
        fallback = AgentCapabilityCard(
            agent_id=f"{type(agent).__name__}",
            role=getattr(agent, "role", expected_role),
            kind="legacy",
            source="inferred_legacy",
            supports_structured_commands=False,
        )
        return audit_agent_capabilities(
            expected_role,
            fallback,
            request,
            registry=registry,
            allow_write_tools=allow_write_tools,
            allow_approval_tools=allow_approval_tools,
            allow_network=allow_network,
        )

    card, exc, timed_out = _call_with_optional_timeout(agent.describe_capabilities, timeout_seconds)
    if timed_out:
        return CapabilityAudit(
            agent_id=type(agent).__name__,
            role=expected_role,
            kind="legacy",
            source="self_reported",
            protocol_ok=False,
            ready=False,
            declared_skills=(),
            granted_skills=(),
            declared_tools=(),
            granted_tools=(),
            warnings=(f"capability discovery timed out after {timeout_seconds}s",),
        )
    if exc is not None:
        return CapabilityAudit(
            agent_id=type(agent).__name__,
            role=expected_role,
            kind="legacy",
            source="self_reported",
            protocol_ok=False,
            ready=False,
            declared_skills=(),
            granted_skills=(),
            declared_tools=(),
            granted_tools=(),
            warnings=(f"describe_capabilities() raised {type(exc).__name__}",),
        )
    if not isinstance(card, AgentCapabilityCard):
        return CapabilityAudit(
            agent_id=type(agent).__name__,
            role=expected_role,
            kind="legacy",
            source="self_reported",
            protocol_ok=False,
            ready=False,
            declared_skills=(),
            granted_skills=(),
            declared_tools=(),
            granted_tools=(),
            warnings=("describe_capabilities() did not return an AgentCapabilityCard",),
        )
    return audit_agent_capabilities(
        expected_role,
        card,
        request,
        registry=registry,
        allow_write_tools=allow_write_tools,
        allow_approval_tools=allow_approval_tools,
        allow_network=allow_network,
    )


def discover_team_capabilities(
    agents_by_role: dict[str, Any],
    *,
    registry: CommandRegistry,
    correlation_id: str | None = None,
    required_skills: tuple[str, ...] = (),
    required_tools: tuple[str, ...] = (),
    timeout_seconds: float | None = None,
    allow_write_tools: bool = False,
    allow_approval_tools: bool = False,
    allow_network: bool = False,
) -> TeamCapabilityReport:
    """Execute the capability/tool-list handshake across all team roles."""
    req = CapabilityRequest(
        correlation_id=correlation_id or new_correlation_id(),
        required_skills=required_skills,
        required_tools=required_tools,
    )
    audits = tuple(
        discover_agent_capabilities(
            role,
            agent,
            req,
            registry=registry,
            timeout_seconds=timeout_seconds,
            allow_write_tools=allow_write_tools,
            allow_approval_tools=allow_approval_tools,
            allow_network=allow_network,
        )
        for role, agent in agents_by_role.items()
    )
    effective_skills = tuple(sorted({skill for audit in audits for skill in audit.granted_skills}))
    effective_tools = tuple(sorted({tool for audit in audits for tool in audit.granted_tools}))
    missing_skills = tuple(sorted(set(required_skills) - set(effective_skills)))
    missing_tools = tuple(sorted(set(required_tools) - set(effective_tools)))
    team_ready = all(audit.ready for audit in audits) and not missing_skills and not missing_tools
    return TeamCapabilityReport(
        correlation_id=req.correlation_id,
        audits=audits,
        effective_skills=effective_skills,
        effective_tools=effective_tools,
        required_skills=required_skills,
        required_tools=required_tools,
        missing_skills=missing_skills,
        missing_tools=missing_tools,
        team_ready=team_ready,
    )


def builtin_assistant_skills() -> tuple[SkillDescriptor, ...]:
    """Return PyAI's core offline symbolic skills (honest scope, zero network)."""
    return (
        SkillDescriptor(
            name="arithmetic",
            description="Evaluate bounded numeric arithmetic expressions via AST parsing (no eval).",
            origin="builtin_symbolic",
            domains=("math",),
            confidence_basis="exact_rule",
            deterministic=True,
            requires_network=False,
            limitations="Numbers, parentheses, and basic arithmetic operators only (max exponent 12).",
        ),
        SkillDescriptor(
            name="unit_conversion",
            description="Convert compatible length, mass, and temperature units using exact factors.",
            origin="builtin_symbolic",
            domains=("math", "science"),
            confidence_basis="exact_rule",
            deterministic=True,
            requires_network=False,
            limitations="Supported categories only: length, mass, and temperature.",
        ),
        SkillDescriptor(
            name="planning_template",
            description="Generate an ordered, reversible starter checklist anchored to user constraints.",
            origin="builtin_symbolic",
            domains=("planning",),
            confidence_basis="heuristic",
            deterministic=True,
            requires_network=False,
            limitations="Template-level planning only; does not verify external world state.",
        ),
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
        SkillDescriptor(
            name="benchmark_suite",
            description="Run cross-entropy, combinatorial growth, and failure-mode benchmarks vs Markov-3.",
            origin="builtin_symbolic",
            domains=("evaluation", "information_theory"),
            confidence_basis="mdl_dag",
            deterministic=True,
            requires_network=False,
        ),
        SkillDescriptor(
            name="safety_policy_gate",
            description="Conservative pre- and post-execution deny-list check over raw request, context, and proposals.",
            origin="builtin_symbolic",
            domains=("safety",),
            confidence_basis="exact_rule",
            deterministic=True,
            requires_network=False,
            limitations="Pattern-based deny-list; not a complete semantic safety guarantee.",
        ),
        SkillDescriptor(
            name="perception_protocol",
            description="Deterministic trigger detection, XML/chat delimiter escaping, and typed command validation.",
            origin="builtin_symbolic",
            domains=("orchestration", "security"),
            confidence_basis="exact_rule",
            deterministic=True,
            requires_network=False,
        ),
    )
