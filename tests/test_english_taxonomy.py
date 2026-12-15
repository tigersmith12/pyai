"""Tests for PyAI's starter English taxonomy domain pack."""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest

from pyai import Command, build_english_taxonomy_pack, default_pack_registry
from pyai.cli import main as cli_main


class EnglishTaxonomyPackTests(unittest.TestCase):
    def setUp(self) -> None:
        self.registry = default_pack_registry()
        self.pack = build_english_taxonomy_pack()

    def test_pack_loads_via_pure_data_json_and_passes_all_self_checks(self) -> None:
        ver = self.registry.verification("english_taxonomy")
        self.assertIsNotNone(ver)
        assert ver is not None
        self.assertTrue(ver.verified, msg=str(ver.to_dict()))
        self.assertEqual(ver.checks_passed, ver.checks_run)
        self.assertGreaterEqual(ver.checks_run, 7)

        audit = self.registry.audit_pack("english_taxonomy")
        self.assertTrue(audit["ready"])
        self.assertEqual(len(audit["granted_skills"]), 3)
        self.assertEqual(len(audit["granted_tools"]), 5)

    def test_taxonomy_hierarchy_has_no_dangling_parents_or_cycles(self) -> None:
        nodes = self.pack.data["nodes"]
        by_id = {n["id"]: n for n in nodes}
        self.assertEqual(len(by_id), len(nodes), "duplicate node IDs found")
        for nid, node in by_id.items():
            parent = node["parent"]
            if parent is not None:
                self.assertIn(parent, by_id, f"dangling parent {parent!r} on {nid!r}")
            seen: set[str] = set()
            cur = nid
            while cur is not None:
                self.assertNotIn(cur, seen, f"cycle detected involving {cur!r}")
                seen.add(cur)
                cur = by_id[cur]["parent"]

    def test_lookup_and_children_browsing(self) -> None:
        # Alias & normalization lookup
        obs = self.registry.invoke(Command(name="lookup_taxonomy", args={"term": "FANBOYS"}))
        self.assertEqual(obs.status, "ok")
        self.assertTrue(obs.data["found"])
        self.assertEqual(obs.data["id"], "coordinating_conjunction")
        self.assertEqual(obs.data["ancestors"], ["parts_of_speech", "function_word", "conjunction"])

        # Missing term
        missing = self.registry.invoke(Command(name="lookup_taxonomy", args={"term": "nonexistent_term"}))
        self.assertEqual(missing.status, "ok")
        self.assertFalse(missing.data["found"])

        # Children of root & leaf
        root = self.registry.invoke(Command(name="list_taxonomy_children", args={"parent": "root"}))
        self.assertEqual(root.status, "ok")
        child_ids = [c["id"] for c in root.data["children"]]
        self.assertIn("parts_of_speech", child_ids)
        self.assertIn("semantic_relations", child_ids)
        self.assertIn("morphology", child_ids)

        leaf = self.registry.invoke(Command(name="list_taxonomy_children", args={"parent": "modal_auxiliary"}))
        self.assertEqual(leaf.status, "ok")
        self.assertEqual(leaf.data["count"], 0)

    def test_word_classification_lexicon_affix_plural_and_unknown(self) -> None:
        dog = self.registry.invoke(Command(name="classify_english_word", args={"word": "dog"}))
        self.assertEqual(dog.data["evidence"], "seed_lexicon")
        self.assertIn("animal", dog.data["hypernyms"])
        self.assertIn("hound", dog.data["synonyms"])

        dogs = self.registry.invoke(Command(name="classify_english_word", args={"word": "dogs"}))
        self.assertEqual(dogs.data["evidence"], "affix_heuristic")
        self.assertEqual(dogs.data["affixes"]["stem_guess"], "dog")
        self.assertEqual(dogs.data["affixes"]["suffix"], "s")

        unhapp = self.registry.invoke(Command(name="classify_english_word", args={"word": "unhappiness"}))
        self.assertEqual(unhapp.data["evidence"], "affix_heuristic")
        self.assertIn("noun", unhapp.data["pos_guesses"])
        self.assertEqual(unhapp.data["affixes"]["prefix"], "un")
        self.assertEqual(unhapp.data["affixes"]["suffix"], "ness")

        unknown = self.registry.invoke(Command(name="classify_english_word", args={"word": "qxzpt"}))
        self.assertEqual(unknown.data["evidence"], "unknown")
        self.assertEqual(unknown.data["pos_guesses"], [])

        invalid = self.registry.invoke(Command(name="classify_english_word", args={"word": "123!"}))
        self.assertEqual(invalid.data["evidence"], "invalid")

    def test_analyze_text_cues_and_register_detection(self) -> None:
        q = self.registry.invoke(
            Command(name="analyze_english_text", args={"text": "Why did the quick dog jump carefully?"})
        )
        self.assertEqual(q.data["sentence_type_cue"], "interrogative")
        self.assertGreater(q.data["content_word_ratio"], 0.4)

        formal = self.registry.invoke(
            Command(
                name="analyze_english_text",
                args={"text": "Therefore, we verify the schema because the constraint is clear."},
            )
        )
        self.assertIn("formal", formal.data["register_cues"])
        self.assertIn("technical", formal.data["register_cues"])
        self.assertEqual(formal.data["structure_cue"], "complex_candidate")

        informal = self.registry.invoke(
            Command(name="analyze_english_text", args={"text": "Hey, I'm gonna check it!"})
        )
        self.assertIn("informal", informal.data["register_cues"])
        self.assertEqual(informal.data["sentence_type_cue"], "exclamative")

        imperative = self.registry.invoke(
            Command(name="analyze_english_text", args={"text": "Verify the rule now."})
        )
        self.assertEqual(imperative.data["sentence_type_cue"], "imperative")

    def test_search_taxonomy_filters_and_handles_punctuation(self) -> None:
        tax = self.registry.invoke(
            Command(name="search_taxonomy", args={"query": "hypernym", "category": "taxonomy", "limit": 5})
        )
        self.assertEqual(tax.status, "ok")
        self.assertGreaterEqual(tax.data["count"], 1)
        self.assertTrue(all(m["category"] == "taxonomy" for m in tax.data["matches"]))

        lex = self.registry.invoke(
            Command(name="search_taxonomy", args={"query": "mammal", "category": "lexicon", "limit": 5})
        )
        self.assertEqual(lex.status, "ok")
        self.assertTrue(any(m["title"] == "dog" for m in lex.data["matches"]))

        weird = self.registry.invoke(
            Command(name="search_taxonomy", args={"query": 'hypernym" OR *', "limit": 5})
        )
        self.assertEqual(weird.status, "ok")
        self.assertGreaterEqual(weird.data["count"], 1)

    def test_cli_packs_mode_invoke_and_external_json_pack(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = cli_main(["--mode", "packs", "--json"])
        self.assertEqual(code, 0)
        report = json.loads(buf.getvalue())
        self.assertEqual(report["pack_count"], 3)
        self.assertTrue(all(p["verification"]["verified"] for p in report["packs"]))

        buf_cmd = io.StringIO()
        with redirect_stdout(buf_cmd):
            code_cmd = cli_main([
                "--mode",
                "packs",
                "--pack-command",
                "lookup_taxonomy",
                "--pack-args",
                '{"term": "modal"}',
                "--json",
            ])
        self.assertEqual(code_cmd, 0)
        obs = json.loads(buf_cmd.getvalue())
        self.assertEqual(obs["status"], "ok")
        self.assertEqual(obs["data"]["id"], "modal_auxiliary")

        buf_bad = io.StringIO()
        with redirect_stdout(buf_bad):
            code_bad = cli_main(["--mode", "packs", "--pack-command", "lookup_taxonomy", "--pack-args", "not-json"])
        self.assertEqual(code_bad, 2)

        # User-supplied pure-data JSON pack via --pack-file
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "tiny.json"
            p.write_text(
                json.dumps({
                    "pack_id": "tiny_terms",
                    "version": "1.0",
                    "domain": "terms",
                    "description": "Tiny user pack.",
                    "skills": [{"name": "tiny_search", "description": "Search tiny entries."}],
                    "commands": [{
                        "name": "search_tiny",
                        "purpose": "Search tiny entries.",
                        "when_to_use": "When searching tiny entries.",
                        "when_not_to_use": "Otherwise.",
                        "side_effect": "read",
                        "args": [{"name": "query", "arg_type": "str", "required": True}],
                    }],
                    "checks": [{"name": "find_alpha", "command": "search_tiny", "args": {"query": "alpha"}, "data_equals": {"count": 1}}],
                    "data": {"entries": [{"id": "1", "title": "alpha", "body": "first greek letter"}]},
                }),
                encoding="utf-8",
            )
            buf_ext = io.StringIO()
            with redirect_stdout(buf_ext):
                code_ext = cli_main(["--mode", "packs", "--pack-file", str(p), "--json"])
            self.assertEqual(code_ext, 0)
            ext_report = json.loads(buf_ext.getvalue())
            self.assertEqual(ext_report["pack_count"], 4)


if __name__ == "__main__":
    unittest.main()
