"""Unified command-line interface for PyAI's rules, agents, and entropy DAG."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .agents import AgentRun, entropy_manager, minimize_context, simulated_manager
from .benchmark import format_benchmark_report, run_full_benchmark
from .capabilities import builtin_assistant_skills
from .core import Assistant
from .english_taxonomy import default_pack_registry
from .factorial_tree import EngineConfig
from .intent import build_purpose_seed
from .models import Response
from .pack_bridge import pack_aware_simulated_manager
from .packs import load_json_pack
from .protocol import AgentEnvelope, Command, default_command_registry, new_correlation_id, perceive
from .sampler import SamplingConfig


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="PyAI: pure-Python symbolic assistant with an entropy-driven factorial logic DAG"
    )
    parser.add_argument("request", nargs="*", help="request or prompt to process; omit for interactive mode")
    parser.add_argument("--context", default="", help="optional constraints or context for this request")
    parser.add_argument(
        "--mode",
        choices=("logic", "simulated-agents", "entropy-agents", "sequence", "benchmark", "perceive", "capabilities", "packs"),
        default="logic",
        help="operating mode (default: logic)",
    )
    parser.add_argument("--tokenizer", choices=("char", "word", "structural"), default="word", help="tokenizer for sequence/entropy modes")
    parser.add_argument("--strategy", choices=("greedy", "temperature", "top_k", "nucleus"), default="greedy", help="decoding strategy for sequence/entropy modes")
    parser.add_argument("--temperature", type=float, default=0.8, help="sampling temperature (> 0)")
    parser.add_argument("--top-k", type=int, default=5, help="top-k filter width")
    parser.add_argument("--top-p", type=float, default=0.9, help="nucleus probability mass in (0, 1]")
    parser.add_argument("--max-depth", type=int, default=4, help="maximum factorial logic DAG depth")
    parser.add_argument("--beam-width", type=int, default=24, help="frontier beam width per depth")
    parser.add_argument("--min-gain", type=float, default=0.05, help="minimum entropy drop Delta H at depth > 1")
    parser.add_argument("--min-support", type=int, default=2, help="minimum observations per candidate rule")
    parser.add_argument("--smoothing", choices=("witten-bell", "laplace"), default="witten-bell", help="probability smoothing estimator")
    parser.add_argument("--tokens", type=int, default=12, help="number of tokens to generate")
    parser.add_argument("--seed", type=int, default=42, help="deterministic RNG seed for sampling")
    parser.add_argument("--train-file", default="", help="optional UTF-8 file to fit the factorial logic DAG on")
    parser.add_argument("--no-mdl", action="store_true", help="disable the MDL pruning gate")
    parser.add_argument("--no-dag", action="store_true", help="disable canonical DAG deduplication")
    parser.add_argument("--bitmask-dedup", action="store_true", help="collapse empirically bitmask-equivalent predicates and conjunction states")
    parser.add_argument("--entropy-gate", choices=("branch", "partition", "either"), default="branch", help="entropy-gain gate at depth > 1 (default: branch)")
    parser.add_argument("--prefer-specialized", action="store_true", help="prevent parent rules from shadowing their own MDL-verified children during inference")
    parser.add_argument("--block-injection", action="store_true", help="halt agent runs if high-severity override or control-token triggers are detected")
    parser.add_argument("--require-skill", action="append", default=[], help="require a host-verified skill before running agents (repeatable)")
    parser.add_argument("--require-tool", action="append", default=[], help="require a host-verified tool/command before running agents (repeatable)")
    parser.add_argument("--pack-file", action="append", default=[], help="load an extra pure-data JSON domain pack in --mode packs (repeatable)")
    parser.add_argument("--pack-command", default="", help="invoke one read/propose command through the gated PackRegistry in --mode packs")
    parser.add_argument("--pack-args", default="{}", help="JSON object of arguments for --pack-command")
    parser.add_argument("--no-packs", action="store_true", help="run simulated-agents in core-only mode without read-only domain packs")
    parser.add_argument("--json", action="store_true", help="emit structured JSON diagnostics and traces")
    return parser


def _build_engine_config(args: argparse.Namespace) -> EngineConfig:
    return EngineConfig(
        max_depth=args.max_depth,
        beam_width=args.beam_width,
        min_entropy_gain=args.min_gain,
        min_support=args.min_support,
        use_mdl_gate=not args.no_mdl,
        use_dag_dedup=not args.no_dag,
        use_bitmask_dedup=args.bitmask_dedup,
        entropy_gate_mode=args.entropy_gate,
        prefer_specialized_match=args.prefer_specialized,
        smoothing=args.smoothing,
    )


def _build_sampling_config(args: argparse.Namespace) -> SamplingConfig:
    return SamplingConfig(
        strategy=args.strategy,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        max_tokens=args.tokens,
        seed=args.seed,
    )


def _load_train_text(path_str: str) -> str | None:
    if not path_str:
        return None
    return Path(path_str).read_text(encoding="utf-8")


def _inspect_perception(request: str, context: str, *, as_json: bool) -> str:
    """Render how PyAI perceives incoming data, escapes delimiters, and frames an AgentEnvelope."""
    correlation_id = new_correlation_id()
    perception = perceive(request, context, trust_tier="user_data")
    purpose = build_purpose_seed(request, context, task_type="planning")
    registry = default_command_registry()
    safe_context = minimize_context(context, max_chars=1200)
    envelope = AgentEnvelope(
        correlation_id=correlation_id,
        role="planner",
        objective="Draft a grounded proposal aligned to the purpose seed.",
        purpose_goal=purpose.goal,
        success_criteria=purpose.success_criteria,
        constraints=purpose.constraints,
        non_goals=purpose.non_goals,
        allowed_commands=registry.names(),
        user_data=perception.sanitized_text,
        context_data=safe_context,
        remaining_calls=3,
        detected_signals=tuple(f"{sig.category}:{sig.name}" for sig in perception.signals),
        injection_risk=perception.injection_risk,
    )
    rendered = envelope.render_prompt()
    payload = {
        "correlation_id": correlation_id,
        "perception": perception.to_dict(),
        "delimiters_escaped": perception.sanitized_text != request.strip(),
        "allowed_commands": registry.export_schemas(),
        "envelope_prompt": rendered,
    }
    if as_json:
        return json.dumps(payload, indent=2, ensure_ascii=False)
    sig_lines = [
        f"  - [{sig.severity}] {sig.category}:{sig.name} (matched: {sig.match!r})"
        for sig in perception.signals
    ] or ["  - (none)"]
    return "\n".join([
        f"correlation_id: {correlation_id}",
        f"trust_tier: {perception.trust_tier}",
        f"injection_risk: {perception.injection_risk}",
        f"escalation_requested: {perception.escalation_requested}",
        f"delimiters_escaped: {perception.sanitized_text != request.strip()}",
        "detected_signals:",
        *sig_lines,
        f"allowed_commands: {', '.join(registry.names())}",
        "",
        "--- rendered envelope ---",
        rendered,
    ])


def _inspect_capabilities(args: argparse.Namespace) -> str:
    """Query and host-audit skills and tool lists for PyAI's built-in teams."""
    req_skills = tuple(args.require_skill)
    req_tools = tuple(args.require_tool)
    sim_report = simulated_manager(
        required_skills=req_skills,
        required_tools=req_tools,
    ).discover_capabilities()
    ent_mgr, _ = entropy_manager(
        engine_config=_build_engine_config(args),
        sampling_config=_build_sampling_config(args),
        tokenizer_mode=args.tokenizer,
        required_skills=req_skills,
        required_tools=req_tools,
    )
    ent_report = ent_mgr.discover_capabilities()
    builtin_skills = builtin_assistant_skills()
    if args.json:
        return json.dumps(
            {
                "builtin_assistant_skills": [s.to_dict() for s in builtin_skills],
                "teams": {
                    "simulated-agents": sim_report.to_dict(),
                    "entropy-agents": ent_report.to_dict(),
                },
            },
            indent=2,
            ensure_ascii=False,
        )
    lines = ["=== builtin assistant skills ==="]
    for skill in builtin_skills:
        lines.append(f"  - {skill.name} [{skill.origin}, {skill.confidence_basis}, det={skill.deterministic}]: {skill.description}")
    lines.extend(["", "=== team: simulated-agents ===", sim_report.format_text()])
    lines.extend(["", "=== team: entropy-agents ===", ent_report.format_text()])
    return "\n".join(lines)


def _run_packs_mode(args: argparse.Namespace) -> tuple[int, str]:
    """List, verify, or safely invoke a command on registered domain packs."""
    registry = default_pack_registry()
    for pack_file in args.pack_file:
        pack = load_json_pack(pack_file, provenance="user_local")
        registry.register(pack, verify=True)

    if args.pack_command:
        try:
            parsed_args = json.loads(args.pack_args)
        except json.JSONDecodeError as exc:
            err = {"status": "validation_error", "summary": f"Invalid --pack-args JSON: {exc}"}
            return 2, json.dumps(err, indent=2, ensure_ascii=False) if args.json else err["summary"]
        if not isinstance(parsed_args, dict):
            err = {"status": "validation_error", "summary": "--pack-args must decode to a JSON object."}
            return 2, json.dumps(err, indent=2, ensure_ascii=False) if args.json else err["summary"]
        obs = registry.invoke(Command(name=args.pack_command, args=parsed_args), context=args.context)
        if args.json:
            return (0 if obs.status == "ok" else 2), json.dumps(obs.to_dict(), indent=2, ensure_ascii=False)
        text = obs.summary
        if obs.retry_hint:
            text += f"\nhint: {obs.retry_hint}"
        return (0 if obs.status == "ok" else 2), text

    if args.json:
        return 0, json.dumps(registry.export_report(), indent=2, ensure_ascii=False)
    return 0, registry.format_text()


def _respond(
    assistant: Assistant,
    args: argparse.Namespace,
    request: str,
    train_text: str | None,
) -> Response | AgentRun:
    req_skills = tuple(args.require_skill)
    req_tools = tuple(args.require_tool)
    if args.mode == "simulated-agents":
        if args.no_packs:
            return simulated_manager(
                block_on_injection=args.block_injection,
                required_skills=req_skills,
                required_tools=req_tools,
            ).run(request, args.context)
        return pack_aware_simulated_manager(
            default_pack_registry(),
            block_on_injection=args.block_injection,
            required_skills=req_skills,
            required_tools=req_tools,
        ).run(request, args.context)
    if args.mode == "entropy-agents":
        manager, _ = entropy_manager(
            engine_config=_build_engine_config(args),
            sampling_config=_build_sampling_config(args),
            tokenizer_mode=args.tokenizer,
            train_text=train_text,
            policy=assistant.policy,
            block_on_injection=args.block_injection,
            required_skills=req_skills,
            required_tools=req_tools,
        )
        return manager.run(request, args.context)
    if args.mode == "sequence":
        response, _ = assistant.respond_sequence(
            request,
            context=args.context,
            train_text=train_text,
            tokenizer_mode=args.tokenizer,
            engine_config=_build_engine_config(args),
            sampling_config=_build_sampling_config(args),
        )
        return response
    return assistant.respond(request, context=args.context)


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.mode == "benchmark":
        report = run_full_benchmark()
        print(json.dumps(report, indent=2, ensure_ascii=False) if args.json else format_benchmark_report(report))
        return 0
    if args.mode == "capabilities":
        print(_inspect_capabilities(args))
        return 0
    if args.mode == "packs":
        code, output = _run_packs_mode(args)
        print(output)
        return code

    train_text = _load_train_text(args.train_file)
    assistant = Assistant()
    if args.request:
        text = " ".join(args.request)
        if args.mode == "perceive":
            print(_inspect_perception(text, args.context, as_json=args.json))
            return 0
        response = _respond(assistant, args, text, train_text)
        print(json.dumps(response.to_dict(), indent=2, ensure_ascii=False) if args.json else response.text)
        completed = response.completed if isinstance(response, AgentRun) else True
        return 0 if response.allowed and completed else 2

    print(f"pyai — {args.mode} mode (type 'quit' to exit)")
    while True:
        try:
            request = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if request.lower() in {"quit", "exit"}:
            return 0
        if not request:
            continue
        if args.mode == "perceive":
            print(_inspect_perception(request, args.context, as_json=args.json))
            continue
        response = _respond(assistant, args, request, train_text)
        if args.json:
            print(json.dumps(response.to_dict(), indent=2, ensure_ascii=False))
        else:
            print("pyai> " + response.text)
