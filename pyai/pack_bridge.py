"""Thin bridge letting AgentManager expose and execute read-only domain pack commands.

Kept separate from ``pyai/agents.py`` so orchestration and pack routing stay small
and independently testable. Pure Python standard library only.
"""

from __future__ import annotations

import re

from .agent_core import AgentManager, AgentResult, AgentTask
from .agents_simulated import SimulatedCritic, SimulatedPlanner, SimulatedSynthesizer
from .capabilities import AgentCapabilityCard, SkillDescriptor
from .packs import PackRegistry
from .policy import SafetyPolicy
from .protocol import Command, CommandRegistry, CommandSpec, Observation
from .spelling import should_skip_token

_SPELLING_TRIGGER_RE = re.compile(
    r"\b(?:spell(?:ing)?(?:\s+suggestions?|\s+checks?)?|typos?|misspell(?:ed|ings?)?)\b",
    re.I,
)
_CLAUSE_STOP_RE = re.compile(
    r"\b(?:without|while|before|after|using|instead|unless|against|from|inside)\b",
    re.I,
)
_TOKEN_RE = re.compile(r"[A-Za-z0-9_:/.-]+")
_SPELL_STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "check", "checklist",
    "for", "if", "in", "into", "is", "it", "my", "no", "not", "of", "on", "or",
    "organize", "our", "short", "spell", "spelling", "suggestion", "suggestions",
    "test", "testing", "text", "that", "the", "these", "this", "to", "typo", "typos",
    "user", "words", "word", "with", "misspelled", "misspelling", "misspellings",
    "draft", "plan", "list", "run", "make", "create",
})


def build_merged_registry(
    base_registry: CommandRegistry,
    pack_registry: PackRegistry | None,
) -> CommandRegistry:
    """Return a CommandRegistry combining core specs with read-only pack specs."""
    if pack_registry is None:
        return base_registry
    merged = CommandRegistry()
    for name in base_registry.names():
        spec = base_registry.get(name)
        if spec is not None:
            merged.register(spec)
    for name in pack_registry.command_names():
        if merged.get(name) is not None:
            continue
        spec = pack_registry.command_registry.get(name)
        if spec is not None and spec.side_effect == "read" and not spec.requires_approval:
            merged.register(spec)
    return merged


def execute_if_pack_read(
    command: Command,
    command_registry: CommandRegistry,
    pack_registry: PackRegistry | None,
    *,
    correlation_id: str,
    context: str,
    timeout_seconds: float | None = None,
) -> Observation:
    """Validate every command; execute ONLY allowlisted read-only pack commands."""
    validation = command_registry.validate(command, correlation_id=correlation_id)
    if validation.status != "ok" or pack_registry is None:
        return validation
    if command.name not in pack_registry.command_names():
        return validation
    spec = command_registry.get(command.name)
    if spec is None or spec.side_effect != "read" or spec.requires_approval:
        return validation
    return pack_registry.invoke(
        command,
        correlation_id=correlation_id,
        context=context,
        timeout_seconds=timeout_seconds,
    )


def _extract_spelling_candidates(request: str, *, max_words: int = 8) -> list[str]:
    match = _SPELLING_TRIGGER_RE.search(request)
    if match is None:
        return []
    tail = request[match.end():]
    stop = _CLAUSE_STOP_RE.search(tail)
    segment = tail[:stop.start()] if stop is not None else tail
    seen: set[str] = set()
    candidates: list[str] = []
    for raw in _TOKEN_RE.findall(segment):
        tok = raw.strip(".,;:!?\"'()[]{}")
        if not tok or tok.lower() in _SPELL_STOPWORDS:
            continue
        if tok.lower() in seen:
            continue
        # Preserve original token so guardrail skips (URLs/code/caps) remain auditable.
        if should_skip_token(tok) is not None:
            continue
        seen.add(tok.lower())
        candidates.append(tok)
        if len(candidates) >= max_words:
            break
    return candidates


def plan_pack_read_commands(request: str, pack_registry: PackRegistry | None) -> tuple[Command, ...]:
    """Deterministically propose bounded read-only pack commands for recognized intents."""
    if pack_registry is None:
        return ()
    commands: list[Command] = []
    if "suggest_spelling" in pack_registry.command_names():
        for word in _extract_spelling_candidates(request):
            commands.append(Command(name="suggest_spelling", args={"word": word}))
    return tuple(commands)


def _pack_read_tools(pack_registry: PackRegistry | None) -> tuple[CommandSpec, ...]:
    if pack_registry is None:
        return ()
    specs: list[CommandSpec] = []
    for name in pack_registry.command_names():
        spec = pack_registry.command_registry.get(name)
        if spec is not None and spec.side_effect == "read" and not spec.requires_approval:
            specs.append(spec)
    return tuple(specs)


def _observation_lines(observations: tuple[Observation, ...]) -> list[str]:
    lines: list[str] = []
    for obs in observations:
        if obs.command_name == "suggest_spelling" and obs.status == "ok":
            word = str(obs.data.get("word", ""))
            source = str(obs.data.get("source", "unknown"))
            suggestions = [str(s["word"]) for s in obs.data.get("suggestions", [])[:3]]
            if obs.data.get("skipped"):
                lines.append(f"- `{word}`: skipped ({obs.data.get('skip_reason')})")
            elif suggestions:
                lines.append(f"- `{word}` -> {', '.join(suggestions)} (source={source}, evidence=spelling_suggestion; original kept)")
            else:
                lines.append(f"- `{word}` -> no match in {source} (needs larger local wordlist via --build-deletes)")
    return lines


class PackAwareSimulatedPlanner:
    """Deterministic planner that also emits read-only domain pack commands when matched."""

    role = "planner"

    def __init__(self, pack_registry: PackRegistry) -> None:
        self._base = SimulatedPlanner()
        self._pack_registry = pack_registry

    def describe_capabilities(self) -> AgentCapabilityCard:
        base_card = self._base.describe_capabilities()
        return AgentCapabilityCard(
            agent_id="pack_aware_planner",
            role=self.role,
            kind="simulated",
            skills=(
                *base_card.skills,
                SkillDescriptor(
                    name="pack_read_routing",
                    description="Emit bounded read-only domain pack commands for recognized intents.",
                    origin="builtin_symbolic",
                    domains=("planning", "english_language"),
                    confidence_basis="exact_rule",
                    deterministic=True,
                    requires_network=False,
                    limitations="Matches explicit spelling-check intents only; never invokes write tools.",
                ),
            ),
            tools=(*base_card.tools, *_pack_read_tools(self._pack_registry)),
            supports_structured_commands=True,
        )

    def run(self, task: AgentTask) -> AgentResult:
        base_res = self._base.run(task)
        pack_cmds = plan_pack_read_commands(task.request, self._pack_registry)
        return AgentResult(
            role=self.role,
            content=base_res.content,
            status=base_res.status,
            commands=(*base_res.commands, *pack_cmds),
            confidence_basis="heuristic" if not pack_cmds else "exact_rule",
        )


class PackAwareSimulatedCritic:
    """Deterministic critic that inspects executed pack observations for gaps."""

    role = "critic"

    def __init__(self) -> None:
        self._base = SimulatedCritic()

    def describe_capabilities(self) -> AgentCapabilityCard:
        return self._base.describe_capabilities()

    def run(self, task: AgentTask) -> AgentResult:
        base_res = self._base.run(task)
        obs = task.envelope.observations if task.envelope is not None else ()
        misses: list[str] = []
        for item in obs:
            if item.command_name == "suggest_spelling" and item.status == "ok":
                if not item.data.get("skipped") and not item.data.get("suggestions"):
                    misses.append(str(item.data.get("word", "")))
        if not misses:
            return base_res
        gap = (
            f" Missing starter-pack matches for: {', '.join(misses)}"
            " (compile local_packs/english_lexicon.db with --build-deletes for full coverage)."
        )
        content = (base_res.content + gap)[:400]
        return AgentResult(
            role=self.role,
            content=content,
            status="needs_review",
            commands=(Command(name="review_proposal", args={"verdict": "revise", "finding": content}),),
            confidence_basis="exact_rule",
        )


class PackAwareSimulatedSynthesizer:
    """Deterministic synthesizer grounding final checklist steps in tool Observations."""

    role = "synthesizer"

    def __init__(self) -> None:
        self._base = SimulatedSynthesizer()

    def describe_capabilities(self) -> AgentCapabilityCard:
        return self._base.describe_capabilities()

    def run(self, task: AgentTask) -> AgentResult:
        base_res = self._base.run(task)
        if base_res.status != "ok":
            return base_res
        obs = task.envelope.observations if task.envelope is not None else ()
        obs_lines = _observation_lines(obs)
        if not obs_lines:
            return base_res
        lines = [
            base_res.content,
            "",
            "Tool observations (read-only; user text never overwritten):",
            *obs_lines,
        ]
        if task.prior_results and "build-deletes" in task.prior_results[1].content:
            lines.append("Note: compile local_packs/english_lexicon.db with --build-deletes to cover missed words.")
        return AgentResult(role=self.role, content="\n".join(lines), status="ok", confidence_basis="exact_rule")


def pack_aware_simulated_manager(
    pack_registry: PackRegistry,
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
    """Construct the simulated 3-role team bridged to read-only PackRegistry commands."""
    return AgentManager(
        PackAwareSimulatedPlanner(pack_registry),
        PackAwareSimulatedCritic(),
        PackAwareSimulatedSynthesizer(),
        policy=policy,
        command_registry=command_registry,
        pack_registry=pack_registry,
        max_calls=max_calls,
        timeout_seconds=timeout_seconds,
        task_type="planning",
        block_on_injection=block_on_injection,
        required_skills=required_skills,
        required_tools=required_tools,
        enforce_capabilities=enforce_capabilities,
    )
