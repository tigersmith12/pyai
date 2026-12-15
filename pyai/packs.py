"""Pure-stdlib domain pack framework with zero-trust loading and gated invocation.

Connects modular domain packs (taxonomy, math, science, coding, writing,
songwriting, or user-supplied pure-data JSON packs) into PyAI's existing
``CommandRegistry``, ``SafetyPolicy``, and ``capabilities`` contracts:

1. **Manifest & collision control**: Every ``DomainPack`` declares a unique
   snake_case ``pack_id``, version, domain, provenance, ``SkillDescriptor``s,
   ``CommandSpec``s, pure-data payload, and deterministic ``PackCheck`` probes.
   Duplicate pack IDs, skill names, or command names are rejected.
2. **Zero-trust intake**: All skill, command, and check descriptions are scanned
   with ``perceive()`` against prompt-injection ("tool poisoning"). Packs
   declaring ``write``, ``requires_approval``, or ``requires_network`` items
   are denied unless explicitly enabled on ``PackRegistry``.
3. **Pure-data JSON loading**: ``load_json_pack()`` loads metadata, skills,
   templates/lexicons, and optional local ``sqlite3`` FTS5 DB paths without
   executing code (no ``eval``, ``exec``, or dynamic imports). Path traversal
   outside the pack directory is blocked.
4. **Gated invocation bridge**: ``PackRegistry.invoke()`` enforces allowlist
   lookup -> ``CommandRegistry.validate()`` -> pre-execution ``SafetyPolicy``
   gate -> optional timeout -> output-size cap -> post-execution
   ``SafetyPolicy`` gate -> ``Observation(trust_tier="tool_result")``.
5. **Deterministic self-verification**: ``verify_pack()`` executes every
   ``PackCheck`` probe so PyAI separates *declared* skills from *verified* ones.

Pure Python standard library only; zero neural dependencies.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import re
import sqlite3
import threading
from typing import Any, Callable

from .capabilities import (
    AgentCapabilityCard,
    SkillDescriptor,
    audit_agent_capabilities,
    CapabilityRequest,
)
from .models import Action
from .policy import SafetyPolicy
from .protocol import (
    ArgSpec,
    Command,
    CommandRegistry,
    CommandSpec,
    Observation,
    escape_delimiters,
    new_correlation_id,
    perceive,
)

PACK_SCHEMA_VERSION = "1.0"
PACK_PROVENANCES: tuple[str, ...] = ("builtin", "user_local", "external_unverified")
_PACK_ID_RE = re.compile(r"^[a-z][a-z0-9]*(?:_[a-z0-9]+)*$")
_TOKEN_RE = re.compile(r"[a-z0-9_]+")

PackHandler = Callable[[dict[str, Any], dict[str, Any]], tuple[str, dict[str, Any]]]


@dataclass(frozen=True)
class PackCheck:
    """One deterministic smoke probe proving a pack command behaves as declared."""

    name: str
    command: str
    args: dict[str, Any] = field(default_factory=dict)
    expect_status: str = "ok"
    summary_contains: tuple[str, ...] = ()
    data_equals: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class PackCheckResult:
    """Outcome of running one ``PackCheck`` probe through the gated dispatcher."""

    name: str
    command: str
    passed: bool
    status: str
    reason: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class PackVerification:
    """Verification report distinguishing declared pack skills from tested ones."""

    pack_id: str
    verified: bool
    checks_run: int
    checks_passed: int
    results: tuple[PackCheckResult, ...] = ()
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, object]:
        return {
            "pack_id": self.pack_id,
            "verified": self.verified,
            "checks_run": self.checks_run,
            "checks_passed": self.checks_passed,
            "results": [r.to_dict() for r in self.results],
            "warnings": list(self.warnings),
        }


@dataclass(frozen=True)
class DomainPack:
    """Self-contained declarative + optional read/propose handler domain pack."""

    pack_id: str
    version: str
    domain: str
    description: str
    provenance: str = "builtin"
    schema_version: str = PACK_SCHEMA_VERSION
    skills: tuple[SkillDescriptor, ...] = ()
    commands: tuple[CommandSpec, ...] = ()
    handlers: dict[str, PackHandler] = field(default_factory=dict)
    data: dict[str, Any] = field(default_factory=dict)
    checks: tuple[PackCheck, ...] = ()
    fts_db_path: Path | None = None
    requires_network: bool = False
    limitations: str = ""

    def __post_init__(self) -> None:
        if not _PACK_ID_RE.fullmatch(self.pack_id):
            raise ValueError(f"pack_id {self.pack_id!r} must be lowercase snake_case.")
        if not _PACK_ID_RE.fullmatch(self.domain):
            raise ValueError(f"domain {self.domain!r} must be lowercase snake_case.")
        if self.provenance not in PACK_PROVENANCES:
            raise ValueError(f"Unknown provenance {self.provenance!r}; expected one of {PACK_PROVENANCES}")
        if self.schema_version != PACK_SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported pack schema_version {self.schema_version!r}; expected {PACK_SCHEMA_VERSION!r}"
            )
        cmd_names = {spec.name for spec in self.commands}
        orphan_handlers = sorted(set(self.handlers) - cmd_names)
        if orphan_handlers:
            raise ValueError(f"Pack {self.pack_id!r} defines handler(s) without CommandSpec: {orphan_handlers}")

    def to_capability_card(self, *, role: str = "planner") -> AgentCapabilityCard:
        """Expose this pack's skills and commands in the capability protocol format."""
        return AgentCapabilityCard(
            agent_id=f"pack_{self.pack_id}",
            role=role,
            kind="deterministic_local" if self.provenance != "external_unverified" else "local_model_plugin",
            skills=self.skills,
            tools=self.commands,
            supports_structured_commands=bool(self.commands),
            metadata={
                "pack_id": self.pack_id,
                "version": self.version,
                "domain": self.domain,
                "provenance": self.provenance,
                "has_fts_index": self.fts_db_path is not None,
            },
        )

    def summary_dict(self) -> dict[str, object]:
        return {
            "pack_id": self.pack_id,
            "version": self.version,
            "domain": self.domain,
            "description": escape_delimiters(self.description),
            "provenance": self.provenance,
            "schema_version": self.schema_version,
            "skills": [skill.name for skill in self.skills],
            "commands": [spec.name for spec in self.commands],
            "handlers": sorted(self.handlers),
            "checks": [chk.name for chk in self.checks],
            "has_fts_index": self.fts_db_path is not None,
            "requires_network": self.requires_network,
            "limitations": escape_delimiters(self.limitations),
        }


def _scan_pack_text(pack: DomainPack) -> None:
    """Reject packs whose metadata, skill docs, or command docs contain override payloads."""
    fields: list[tuple[str, str]] = [
        ("pack.description", pack.description),
        ("pack.limitations", pack.limitations),
    ]
    for skill in pack.skills:
        fields.append((f"skill:{skill.name}.description", skill.description))
        fields.append((f"skill:{skill.name}.limitations", skill.limitations))
    for spec in pack.commands:
        fields.append((f"command:{spec.name}.purpose", spec.purpose))
        fields.append((f"command:{spec.name}.when_to_use", spec.when_to_use))
        fields.append((f"command:{spec.name}.when_not_to_use", spec.when_not_to_use))
        fields.append((f"command:{spec.name}.return_format", spec.return_format))

    for label, text in fields:
        if not text:
            continue
        result = perceive(text, trust_tier="agent_proposal")
        if result.injection_risk:
            raise ValueError(
                f"Pack {pack.pack_id!r} rejected: high-severity override/control-token trigger in {label}"
            )


def _run_handler_with_timeout(
    handler: PackHandler,
    args: dict[str, Any],
    data: dict[str, Any],
    timeout_seconds: float | None,
) -> tuple[tuple[str, dict[str, Any]] | None, Exception | None, bool]:
    """Execute one pack handler with optional wall-clock timeout guard."""
    if timeout_seconds is None:
        try:
            return handler(args, data), None, False
        except Exception as exc:
            return None, exc, False

    outcome: list[tuple[str, dict[str, Any]] | None] = [None]
    failure: list[Exception | None] = [None]
    done = threading.Event()

    def _worker() -> None:
        try:
            outcome[0] = handler(args, data)
        except Exception as exc:
            failure[0] = exc
        finally:
            done.set()

    threading.Thread(target=_worker, daemon=True).start()
    if not done.wait(timeout=timeout_seconds):
        return None, None, True
    return outcome[0], failure[0], False


def _pure_data_search_handler(args: dict[str, Any], data: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """Built-in safe search over pure-data JSON ``entries`` (zero code execution)."""
    query = str(args.get("query", "")).strip()
    limit = int(args.get("limit", 5))
    entries = data.get("entries", [])
    if not isinstance(entries, list):
        return "Pack contains no searchable entries list.", {"matches": [], "count": 0}
    q_tokens = _TOKEN_RE.findall(query.lower())
    if not q_tokens:
        return "Query produced no searchable tokens.", {"matches": [], "count": 0}
    scored: list[tuple[int, dict[str, Any]]] = []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        haystack = " ".join(str(v) for v in entry.values()).lower()
        h_tokens = _TOKEN_RE.findall(haystack)
        score = sum(h_tokens.count(tok) for tok in q_tokens)
        if score > 0:
            scored.append((score, entry))
    scored.sort(key=lambda item: (-item[0], str(item[1].get("id", item[1].get("title", "")))))
    matches = [item[1] for item in scored[:limit]]
    return f"Found {len(matches)} matching entry(ies) for {query!r}.", {
        "query": query,
        "count": len(matches),
        "matches": matches,
    }


def _arg_spec_from_dict(raw: dict[str, Any]) -> ArgSpec:
    enum_val = raw.get("enum", ())
    return ArgSpec(
        name=str(raw["name"]),
        arg_type=str(raw["arg_type"]),
        required=bool(raw.get("required", True)),
        description=str(raw.get("description", "")),
        enum=tuple(enum_val) if isinstance(enum_val, (list, tuple)) else (),
        max_length=raw.get("max_length"),
        min_value=raw.get("min_value"),
        max_value=raw.get("max_value"),
    )


def _command_spec_from_dict(raw: dict[str, Any]) -> CommandSpec:
    raw_args = raw.get("args", [])
    args = tuple(_arg_spec_from_dict(item) for item in raw_args)
    return CommandSpec(
        name=str(raw["name"]),
        purpose=str(raw["purpose"]),
        when_to_use=str(raw["when_to_use"]),
        when_not_to_use=str(raw["when_not_to_use"]),
        side_effect=str(raw.get("side_effect", "read")),
        idempotent=bool(raw.get("idempotent", True)),
        requires_approval=bool(raw.get("requires_approval", False)),
        args=args,
        return_format=str(raw.get("return_format", "Observation(status, summary, data)")),
        example=raw.get("example", {}) if isinstance(raw.get("example", {}), dict) else {},
    )


def _skill_from_dict(raw: dict[str, Any]) -> SkillDescriptor:
    domains = raw.get("domains", ())
    return SkillDescriptor(
        name=str(raw["name"]),
        description=str(raw["description"]),
        origin=str(raw.get("origin", "domain_pack")),
        domains=tuple(str(d) for d in domains) if isinstance(domains, (list, tuple)) else (),
        confidence_basis=str(raw.get("confidence_basis", "exact_rule")),
        deterministic=bool(raw.get("deterministic", True)),
        requires_network=bool(raw.get("requires_network", False)),
        version=str(raw.get("version", "1.0")),
        limitations=str(raw.get("limitations", "")),
    )


def _check_from_dict(raw: dict[str, Any]) -> PackCheck:
    contains = raw.get("summary_contains", ())
    return PackCheck(
        name=str(raw["name"]),
        command=str(raw["command"]),
        args=dict(raw.get("args", {})),
        expect_status=str(raw.get("expect_status", "ok")),
        summary_contains=tuple(str(s) for s in contains) if isinstance(contains, (list, tuple)) else (),
        data_equals=dict(raw.get("data_equals", {})),
    )


def load_json_pack(
    path: str | Path,
    *,
    provenance: str = "user_local",
    extra_handlers: dict[str, PackHandler] | None = None,
) -> DomainPack:
    """Load a pure-data domain pack from JSON with zero arbitrary code execution.

    If a pack JSON defines ``entries`` and declares a ``search_<...>`` command
    without a custom handler, PyAI attaches the built-in read-only token search
    handler automatically. Any ``fts_db`` path must stay inside the pack's own
    parent directory (path-traversal blocked).
    """
    pack_path = Path(path).resolve()
    raw = json.loads(pack_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("Pack JSON root must be an object.")

    skills = tuple(_skill_from_dict(item) for item in raw.get("skills", []))
    commands = tuple(_command_spec_from_dict(item) for item in raw.get("commands", []))
    checks = tuple(_check_from_dict(item) for item in raw.get("checks", []))
    data = raw.get("data", {})
    if not isinstance(data, dict):
        raise ValueError("Pack JSON 'data' field must be an object.")

    fts_db_path: Path | None = None
    raw_fts = raw.get("fts_db")
    if raw_fts:
        candidate = (pack_path.parent / str(raw_fts)).resolve()
        try:
            candidate.relative_to(pack_path.parent)
        except ValueError as exc:
            raise ValueError(f"fts_db path {raw_fts!r} escapes pack directory {pack_path.parent}") from exc
        if not candidate.exists():
            raise ValueError(f"Referenced fts_db file does not exist: {candidate}")
        fts_db_path = candidate

    handlers: dict[str, PackHandler] = dict(extra_handlers or {})
    if "entries" in data:
        for spec in commands:
            if spec.name not in handlers and spec.side_effect == "read" and spec.name.startswith("search_"):
                handlers[spec.name] = _pure_data_search_handler

    return DomainPack(
        pack_id=str(raw["pack_id"]),
        version=str(raw.get("version", "1.0")),
        domain=str(raw["domain"]),
        description=str(raw.get("description", "")),
        provenance=provenance,
        schema_version=str(raw.get("schema_version", PACK_SCHEMA_VERSION)),
        skills=skills,
        commands=commands,
        handlers=handlers,
        data=data,
        checks=checks,
        fts_db_path=fts_db_path,
        requires_network=bool(raw.get("requires_network", False)),
        limitations=str(raw.get("limitations", "")),
    )


def fts_available() -> bool:
    """Return True if the bundled Python ``sqlite3`` supports FTS5 virtual tables."""
    try:
        conn = sqlite3.connect(":memory:")
        try:
            conn.execute("CREATE VIRTUAL TABLE _probe USING fts5(body)")
        finally:
            conn.close()
        return True
    except sqlite3.OperationalError:
        return False


def open_readonly_sqlite(path: str | Path) -> sqlite3.Connection:
    """Open an existing local SQLite pack database strictly read-only."""
    resolved = Path(path).resolve()
    if not resolved.exists():
        raise FileNotFoundError(f"SQLite pack DB not found: {resolved}")
    uri = f"file:{resolved.as_posix()}?mode=ro"
    return sqlite3.connect(uri, uri=True)


def build_fts_index(
    conn: sqlite3.Connection,
    docs: list[tuple[str, str, str, str]],
) -> None:
    """Populate an FTS5 index table ``pack_docs(doc_id, category, title, body)``."""
    conn.execute("DROP TABLE IF EXISTS pack_docs")
    conn.execute(
        "CREATE VIRTUAL TABLE pack_docs USING fts5("
        "doc_id UNINDEXED, category, title, body)"
    )
    conn.executemany(
        "INSERT INTO pack_docs(doc_id, category, title, body) VALUES (?, ?, ?, ?)",
        docs,
    )


_FTS_NOISE = frozenset({"and", "or", "not", "near"})


def search_fts_index(
    conn: sqlite3.Connection,
    query: str,
    *,
    limit: int = 8,
    category: str | None = None,
) -> list[dict[str, object]]:
    """Query ``pack_docs`` safely using parameterized FTS5 token prefixes."""
    raw_tokens = _TOKEN_RE.findall(query.lower())
    filtered = [tok for tok in raw_tokens if tok not in _FTS_NOISE]
    tokens = filtered or raw_tokens
    if not tokens:
        return []
    # Quote every extracted alphanumeric token so user punctuation cannot break FTS5 syntax.
    fts_query = " ".join(f'"{tok}"*' for tok in tokens[:12])
    if category:
        rows = conn.execute(
            "SELECT doc_id, category, title, body, bm25(pack_docs) AS rank "
            "FROM pack_docs WHERE pack_docs MATCH ? AND category = ? "
            "ORDER BY rank, doc_id LIMIT ?",
            (fts_query, category, max(1, min(50, int(limit)))),
        ).fetchall()
    else:
        rows = conn.execute(
            "SELECT doc_id, category, title, body, bm25(pack_docs) AS rank "
            "FROM pack_docs WHERE pack_docs MATCH ? "
            "ORDER BY rank, doc_id LIMIT ?",
            (fts_query, max(1, min(50, int(limit)))),
        ).fetchall()
    return [
        {
            "doc_id": row[0],
            "category": row[1],
            "title": row[2],
            "body": row[3],
            "rank": round(float(row[4]), 4),
        }
        for row in rows
    ]


class PackRegistry:
    """Manages loaded domain packs, unified CommandRegistry, and gated dispatch."""

    def __init__(
        self,
        *,
        base_registry: CommandRegistry | None = None,
        policy: SafetyPolicy | None = None,
        allow_write_tools: bool = False,
        allow_approval_tools: bool = False,
        allow_network: bool = False,
        default_timeout_seconds: float | None = 5.0,
        max_output_chars: int = 8000,
    ) -> None:
        self.policy = policy or SafetyPolicy()
        self.allow_write_tools = allow_write_tools
        self.allow_approval_tools = allow_approval_tools
        self.allow_network = allow_network
        self.default_timeout_seconds = default_timeout_seconds
        self.max_output_chars = max_output_chars

        self.command_registry = CommandRegistry()
        if base_registry is not None:
            for name in base_registry.names():
                spec = base_registry.get(name)
                if spec is not None:
                    self.command_registry.register(spec)

        self._packs: dict[str, DomainPack] = {}
        self._skill_owners: dict[str, str] = {}
        self._command_owners: dict[str, str] = {}
        self._verifications: dict[str, PackVerification] = {}

    def register(self, pack: DomainPack, *, verify: bool = True) -> PackVerification | None:
        """Validate, poison-scan, collision-check, and register a ``DomainPack``."""
        if pack.pack_id in self._packs:
            raise ValueError(f"Duplicate pack_id: {pack.pack_id!r}")
        if pack.requires_network and not self.allow_network:
            raise ValueError(f"Pack {pack.pack_id!r} requires network access, which is disabled.")
        _scan_pack_text(pack)

        for skill in pack.skills:
            if skill.requires_network and not self.allow_network:
                raise ValueError(f"Skill {skill.name!r} in pack {pack.pack_id!r} requires network access.")
            if skill.name in self._skill_owners:
                raise ValueError(
                    f"Skill name collision: {skill.name!r} already owned by {self._skill_owners[skill.name]!r}"
                )

        for spec in pack.commands:
            if spec.side_effect == "write" and not self.allow_write_tools:
                raise ValueError(
                    f"Command {spec.name!r} in pack {pack.pack_id!r} uses disallowed side_effect='write'."
                )
            if spec.requires_approval and not self.allow_approval_tools:
                raise ValueError(
                    f"Command {spec.name!r} in pack {pack.pack_id!r} requires approval and is disallowed."
                )
            if self.command_registry.get(spec.name) is not None:
                raise ValueError(f"Command name collision: {spec.name!r} is already registered.")

        # Commit atomically only after all validation gates pass.
        for spec in pack.commands:
            self.command_registry.register(spec)
            self._command_owners[spec.name] = pack.pack_id
        for skill in pack.skills:
            self._skill_owners[skill.name] = pack.pack_id
        self._packs[pack.pack_id] = pack

        if verify:
            report = self.verify_pack(pack.pack_id)
            self._verifications[pack.pack_id] = report
            return report
        return None

    def pack_ids(self) -> tuple[str, ...]:
        return tuple(sorted(self._packs))

    def get(self, pack_id: str) -> DomainPack | None:
        return self._packs.get(pack_id)

    def skill_names(self) -> tuple[str, ...]:
        return tuple(sorted(self._skill_owners))

    def command_names(self) -> tuple[str, ...]:
        return tuple(sorted(self._command_owners))

    def verification(self, pack_id: str) -> PackVerification | None:
        return self._verifications.get(pack_id)

    def audit_pack(self, pack_id: str) -> dict[str, object]:
        """Audit a registered pack via the same capability protocol used for agents."""
        pack = self._packs[pack_id]
        card = pack.to_capability_card()
        audit = audit_agent_capabilities(
            card.role,
            card,
            CapabilityRequest(correlation_id=new_correlation_id()),
            registry=self.command_registry,
            allow_write_tools=self.allow_write_tools,
            allow_approval_tools=self.allow_approval_tools,
            allow_network=self.allow_network,
        )
        return audit.to_dict()

    def invoke(
        self,
        command: Command,
        *,
        correlation_id: str = "",
        context: str = "",
        timeout_seconds: float | None = None,
    ) -> Observation:
        """Validate, safety-gate, and execute one registered read/propose pack command."""
        corr_id = correlation_id or new_correlation_id()
        validation = self.command_registry.validate(command, correlation_id=corr_id)
        if validation.status != "ok":
            return validation

        pack_id = self._command_owners.get(command.name)
        if pack_id is None:
            return Observation(
                command_name=command.name,
                status="denied",
                summary=f"Command {command.name!r} is registered for schema validation only (no pack handler).",
                correlation_id=corr_id,
                retry_hint="Invoke a command owned by a registered domain pack.",
            )
        pack = self._packs[pack_id]
        handler = pack.handlers.get(command.name)
        if handler is None:
            return Observation(
                command_name=command.name,
                status="denied",
                summary=f"Pack {pack_id!r} declares {command.name!r} without an executable handler.",
                correlation_id=corr_id,
            )

        spec = self.command_registry.get(command.name)
        assert spec is not None
        if spec.side_effect == "write" and not self.allow_write_tools:
            return Observation(
                command_name=command.name,
                status="denied",
                summary=f"Command {command.name!r} requires write permission, which is disabled.",
                correlation_id=corr_id,
            )
        if spec.requires_approval and not self.allow_approval_tools:
            return Observation(
                command_name=command.name,
                status="denied",
                summary=f"Command {command.name!r} requires explicit approval before execution.",
                correlation_id=corr_id,
            )

        arg_preview = json.dumps(command.args, ensure_ascii=False, sort_keys=True)
        pre_gate = self.policy.evaluate(
            arg_preview,
            context,
            Action(skill=f"pack:{pack_id}:{command.name}", description=f"Invoke {command.name} with {arg_preview}"),
        )
        if not pre_gate.allowed:
            return Observation(
                command_name=command.name,
                status="denied",
                summary=pre_gate.reason,
                correlation_id=corr_id,
                data={"rule": pre_gate.rule},
            )

        timeout = self.default_timeout_seconds if timeout_seconds is None else timeout_seconds
        outcome, exc, timed_out = _run_handler_with_timeout(handler, command.args, pack.data, timeout)
        if timed_out:
            return Observation(
                command_name=command.name,
                status="error",
                summary=f"Command {command.name!r} timed out after {timeout}s.",
                correlation_id=corr_id,
            )
        if exc is not None:
            return Observation(
                command_name=command.name,
                status="error",
                summary=f"Command {command.name!r} failed ({type(exc).__name__}).",
                correlation_id=corr_id,
            )
        if (
            not isinstance(outcome, tuple)
            or len(outcome) != 2
            or not isinstance(outcome[0], str)
            or not isinstance(outcome[1], dict)
        ):
            return Observation(
                command_name=command.name,
                status="error",
                summary=f"Command {command.name!r} returned an invalid handler payload.",
                correlation_id=corr_id,
            )

        summary, payload = outcome
        serialized = json.dumps(payload, ensure_ascii=False, sort_keys=True)
        post_gate = self.policy.evaluate(
            arg_preview,
            context,
            Action(skill=f"pack_output:{pack_id}:{command.name}", description=f"{summary}\n{serialized}"),
        )
        if not post_gate.allowed:
            return Observation(
                command_name=command.name,
                status="denied",
                summary=post_gate.reason,
                correlation_id=corr_id,
                data={"rule": post_gate.rule},
            )

        if len(serialized) > self.max_output_chars:
            summary = f"{summary} [output truncated at {self.max_output_chars} chars]"
            payload = {
                "truncated": True,
                "max_output_chars": self.max_output_chars,
                "preview": serialized[: self.max_output_chars],
            }

        return Observation(
            command_name=command.name,
            status="ok",
            summary=escape_delimiters(summary),
            correlation_id=corr_id,
            data=payload,
            trust_tier="tool_result",
        )

    def verify_pack(self, pack_id: str) -> PackVerification:
        """Execute a pack's deterministic ``PackCheck`` probes through ``invoke()``."""
        pack = self._packs[pack_id]
        warnings: list[str] = []
        if not pack.checks:
            warnings.append("pack declares no self-verification checks; skills are unverified")
            report = PackVerification(
                pack_id=pack_id,
                verified=False,
                checks_run=0,
                checks_passed=0,
                warnings=tuple(warnings),
            )
            self._verifications[pack_id] = report
            return report

        results: list[PackCheckResult] = []
        for check in pack.checks:
            obs = self.invoke(Command(name=check.command, args=check.args))
            ok = obs.status == check.expect_status
            reason = ""
            if not ok:
                reason = f"expected status {check.expect_status!r}, got {obs.status!r} ({obs.summary})"
            if ok:
                for needle in check.summary_contains:
                    if needle.lower() not in obs.summary.lower():
                        ok = False
                        reason = f"summary missing expected substring {needle!r}"
                        break
            if ok:
                for key, expected in check.data_equals.items():
                    if obs.data.get(key) != expected:
                        ok = False
                        reason = f"data[{key!r}] expected {expected!r}, got {obs.data.get(key)!r}"
                        break
            results.append(
                PackCheckResult(
                    name=check.name,
                    command=check.command,
                    passed=ok,
                    status=obs.status,
                    reason=reason or "passed",
                )
            )
        passed = sum(1 for r in results if r.passed)
        report = PackVerification(
            pack_id=pack_id,
            verified=passed == len(results),
            checks_run=len(results),
            checks_passed=passed,
            results=tuple(results),
            warnings=tuple(warnings),
        )
        self._verifications[pack_id] = report
        return report

    def export_report(self) -> dict[str, object]:
        """Serialize registered packs, skill/command owners, and verification status."""
        packs_out: list[dict[str, object]] = []
        for pid in self.pack_ids():
            pack = self._packs[pid]
            ver = self._verifications.get(pid)
            packs_out.append({
                "pack": pack.summary_dict(),
                "verification": ver.to_dict() if ver is not None else None,
            })
        return {
            "pack_count": len(packs_out),
            "skills": list(self.skill_names()),
            "commands": list(self.command_names()),
            "fts5_available": fts_available(),
            "packs": packs_out,
        }

    def format_text(self) -> str:
        """Render a concise human-readable summary of all loaded domain packs."""
        lines = [
            f"loaded_packs: {len(self._packs)} | fts5_available: {fts_available()}",
            f"pack_skills: {', '.join(self.skill_names()) or '(none)'}",
            f"pack_commands: {', '.join(self.command_names()) or '(none)'}",
        ]
        for pid in self.pack_ids():
            pack = self._packs[pid]
            ver = self._verifications.get(pid)
            ver_label = (
                f"verified={ver.verified} ({ver.checks_passed}/{ver.checks_run})"
                if ver is not None
                else "unverified"
            )
            lines.extend([
                "",
                f"[{pid}] v{pack.version} domain={pack.domain} provenance={pack.provenance} {ver_label}",
                f"  description: {escape_delimiters(pack.description)}",
                f"  skills:      {', '.join(s.name for s in pack.skills) or '(none)'}",
                f"  commands:    {', '.join(c.name for c in pack.commands) or '(none)'}",
            ])
            if pack.limitations:
                lines.append(f"  limits:      {escape_delimiters(pack.limitations)}")
            if ver is not None:
                for res in ver.results:
                    if not res.passed:
                        lines.append(f"  FAILED check {res.name}: {res.reason}")
                for warn in ver.warnings:
                    lines.append(f"  warning: {warn}")
        return "\n".join(lines)
