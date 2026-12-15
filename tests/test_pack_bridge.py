"""Tests for the thin PackRegistry <-> AgentManager bridge and entropy input guard."""

from contextlib import redirect_stdout
import io
import json
import unittest

from pyai import (
    Command,
    DomainPack,
    PackRegistry,
    build_merged_registry,
    default_command_registry,
    default_pack_registry,
    execute_if_pack_read,
    pack_aware_simulated_manager,
    plan_pack_read_commands,
)
from pyai.cli import main as cli_main
from pyai.entropy import shannon_entropy
from pyai.protocol import ArgSpec, CommandSpec


class PackBridgeTests(unittest.TestCase):
    def test_pack_aware_simulated_manager_executes_read_commands_and_grounds_output(self) -> None:
        pack_reg = default_pack_registry()
        req = "Organize a short checklist to test spelling suggestions for teh, recieve, and langauge without changing user text."
        ctx = "Use PyAI's local english_lexicon pack first. api_key=sk-demo-not-real-123456"

        run = pack_aware_simulated_manager(pack_reg).run(req, ctx)
        self.assertTrue(run.allowed)
        self.assertTrue(run.completed)
        cmd_names = [o.command_name for o in run.command_observations]
        self.assertEqual(cmd_names[0], "draft_plan")
        self.assertEqual(cmd_names.count("suggest_spelling"), 3)
        self.assertEqual(cmd_names[-1], "review_proposal")

        spell_obs = {o.data["word"]: o for o in run.command_observations if o.command_name == "suggest_spelling"}
        self.assertEqual(spell_obs["teh"].data["suggestions"][0]["word"], "the")
        self.assertEqual(spell_obs["langauge"].data["suggestions"][0]["word"], "language")
        self.assertEqual(spell_obs["recieve"].data["suggestions"], [])
        self.assertTrue(run.disagreement_flagged)
        self.assertIn("`teh` -> the", run.text)
        self.assertIn("`langauge` -> language", run.text)
        self.assertIn("`recieve` -> no match", run.text)
        self.assertIn("build-deletes", run.text)

    def test_execute_if_pack_read_never_runs_propose_or_approval_commands(self) -> None:
        called: list[str] = []

        def _handler(args: dict[str, object], _data: dict[str, object]) -> tuple[str, dict[str, object]]:
            called.append(str(args.get("x", "")))
            return "ran", {"ran": True}

        pack = DomainPack(
            pack_id="guard_test",
            version="1.0",
            domain="testing",
            description="Guardrail test pack.",
            provenance="user_local",
            commands=(
                CommandSpec(
                    name="read_item",
                    purpose="Read test item.",
                    when_to_use="In test.",
                    when_not_to_use="Never outside test.",
                    side_effect="read",
                    args=(ArgSpec("x", "str", True),),
                ),
                CommandSpec(
                    name="propose_item",
                    purpose="Propose test item.",
                    when_to_use="In test.",
                    when_not_to_use="Never outside test.",
                    side_effect="propose",
                    args=(ArgSpec("x", "str", True),),
                ),
            ),
            handlers={"read_item": _handler, "propose_item": _handler},
        )
        pack_reg = PackRegistry()
        pack_reg.register(pack, verify=False)
        merged = build_merged_registry(default_command_registry(), pack_reg)
        self.assertIsNotNone(merged.get("read_item"))
        self.assertIsNone(merged.get("propose_item"))

        # Propose command stays validation-only if passed directly.
        obs_prop = execute_if_pack_read(
            Command(name="propose_item", args={"x": "nope"}),
            pack_reg.command_registry,
            pack_reg,
            correlation_id="req-test",
            context="",
        )
        self.assertEqual(obs_prop.status, "ok")
        self.assertEqual(called, [])

        # Read command executes.
        obs_read = execute_if_pack_read(
            Command(name="read_item", args={"x": "ok"}),
            merged,
            pack_reg,
            correlation_id="req-test",
            context="",
        )
        self.assertEqual(obs_read.data.get("ran"), True)
        self.assertEqual(called, ["ok"])

    def test_plan_pack_read_commands_skips_code_identifiers_and_urls(self) -> None:
        pack_reg = default_pack_registry()
        cmds = plan_pack_read_commands(
            "check spelling for foo_bar, https://example.com, Atlanta, and teh without modifying text",
            pack_reg,
        )
        self.assertEqual([c.args["word"] for c in cmds], ["teh"])

    def test_cli_simulated_agents_bridged_and_no_packs_opt_out(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = cli_main([
                "--mode", "simulated-agents", "--json",
                "Organize a short checklist to test spelling suggestions for teh and langauge without changing user text.",
            ])
        self.assertEqual(code, 0)
        payload = json.loads(buf.getvalue())
        self.assertIn("suggest_spelling", [o["command_name"] for o in payload["command_observations"]])

        buf2 = io.StringIO()
        with redirect_stdout(buf2):
            code2 = cli_main([
                "--mode", "simulated-agents", "--no-packs", "--json",
                "Organize a short checklist to test spelling suggestions for teh and langauge without changing user text.",
            ])
        self.assertEqual(code2, 0)
        payload2 = json.loads(buf2.getvalue())
        self.assertNotIn("suggest_spelling", [o["command_name"] for o in payload2["command_observations"]])

    def test_shannon_entropy_rejects_non_mapping(self) -> None:
        with self.assertRaises(TypeError):
            shannon_entropy([1, 2, 3])  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
