"""Tests for the English POS + inflection lexicon pack and SQLite builder."""

from pathlib import Path
import tempfile
import unittest

from pyai import (
    Command,
    PackRegistry,
    build_english_lexicon_pack,
    build_pos_lexicon_db,
    default_pack_registry,
)


class EnglishLexiconPackTests(unittest.TestCase):
    def setUp(self) -> None:
        self.registry = default_pack_registry()

    def test_starter_pack_passes_all_checks_and_audit(self) -> None:
        ver = self.registry.verification("english_lexicon")
        self.assertIsNotNone(ver)
        assert ver is not None
        self.assertTrue(ver.verified, msg=str(ver.to_dict()))
        self.assertTrue(self.registry.audit_pack("english_lexicon")["ready"])

    def test_irregular_and_regular_inflection_and_lemmatization(self) -> None:
        cases = [
            (("go", "past"), "went", "irregular_table"),
            (("write", "past_participle"), "written", "irregular_table"),
            (("forgive", "present_participle"), "forgiving", "irregular_table"),
            (("child", "plural"), "children", "irregular_table"),
            (("good", "superlative"), "best", "irregular_table"),
            (("city", "plural"), "cities", "regular_rule"),
            (("box", "plural"), "boxes", "regular_rule"),
            (("try", "past"), "tried", "regular_rule"),
            (("bake", "present_participle"), "baking", "regular_rule"),
            (("stop", "past"), "stopped", "regular_rule"),
            (("tie", "present_participle"), "tying", "regular_rule"),
        ]
        for (lemma, form), expected, src in cases:
            obs = self.registry.invoke(Command(name="inflect_word", args={"lemma": lemma, "form": form}))
            self.assertEqual(obs.status, "ok")
            self.assertEqual(obs.data["result"], expected)
            self.assertEqual(obs.data["source"], src)

        self.assertEqual(
            self.registry.invoke(Command(name="lemmatize_word", args={"word": "children"})).data["lemma"],
            "child",
        )
        self.assertEqual(
            self.registry.invoke(Command(name="lemmatize_word", args={"word": "stopping", "pos": "verb"})).data["lemma"],
            "stop",
        )
        self.assertEqual(
            self.registry.invoke(Command(name="lemmatize_word", args={"word": "studied", "pos": "verb"})).data["lemma"],
            "study",
        )
        self.assertEqual(
            self.registry.invoke(Command(name="lemmatize_word", args={"word": "cities", "pos": "noun"})).data["lemma"],
            "city",
        )

    def test_lookup_unknown_and_disk_backed_local_db_builder(self) -> None:
        miss = self.registry.invoke(Command(name="lookup_lexicon", args={"word": "qxzpt"}))
        self.assertFalse(miss.data["found"])
        self.assertEqual(miss.data["source"], "unknown")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            tsv = tmp_dir / "unimorph_eng.tsv"
            tsv.write_text(
                "walk\twalked\tV;PST\n"
                "walk\twalking\tV;V.PTCP;PRS\n"
                "nebula\tnebulae\tN;PL\n",
                encoding="utf-8",
            )
            db_path = tmp_dir / "english_lexicon.db"
            stats = build_pos_lexicon_db(tsv, db_path, fmt="unimorph")
            self.assertEqual(stats["rows_indexed"], 3)
            self.assertTrue(Path(stats["manifest_path"]).exists())

            local_reg = PackRegistry()
            local_reg.register(build_english_lexicon_pack(local_db_path=db_path), verify=False)
            hit = local_reg.invoke(Command(name="lookup_lexicon", args={"word": "nebulae"}))
            self.assertTrue(hit.data["found"])
            self.assertEqual(hit.data["source"], "local_db")
            self.assertEqual(hit.data["lemma"], "nebula")

            lem = local_reg.invoke(Command(name="lemmatize_word", args={"word": "nebulae"}))
            self.assertEqual(lem.data["rule"], "local_db")
            self.assertEqual(lem.data["lemma"], "nebula")

            srch = local_reg.invoke(Command(name="search_lexicon", args={"query": "nebula"}))
            self.assertGreaterEqual(srch.data["count"], 1)


if __name__ == "__main__":
    unittest.main()
