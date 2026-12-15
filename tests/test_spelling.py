"""Tests for PyAI's pure-stdlib spelling suggestion engine (SymSpell + D-L + Soundex)."""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest

from pyai import (
    Command,
    EngineConfig,
    FactorialLogicEngine,
    PackRegistry,
    SymSpellIndex,
    Tokenizer,
    build_english_lexicon_pack,
    build_pos_lexicon_db,
    damerau_levenshtein,
    default_pack_registry,
    generate_deletes,
    phonetic_key,
    should_skip_token,
    soundex,
)
from pyai.cli import main as cli_main


class SpellingUnitTests(unittest.TestCase):
    def test_damerau_levenshtein_handles_edits_and_transpositions(self) -> None:
        self.assertEqual(damerau_levenshtein("same", "same"), 0)
        self.assertEqual(damerau_levenshtein("teh", "the"), 1)
        self.assertEqual(damerau_levenshtein("recieve", "receive"), 1)
        self.assertEqual(damerau_levenshtein("aple", "apple"), 1)
        self.assertEqual(damerau_levenshtein("appple", "apple"), 1)
        self.assertEqual(damerau_levenshtein("ca", "abc"), 2)  # true D-L beats OSA here
        self.assertGreater(damerau_levenshtein("cat", "elephant", max_distance=2), 2)

    def test_soundex_and_phonetic_key(self) -> None:
        self.assertEqual(soundex("Robert"), "R163")
        self.assertEqual(soundex("Rupert"), "R163")
        self.assertEqual(soundex("Ashcraft"), "A261")
        self.assertEqual(phonetic_key("fantom"), phonetic_key("phantom"))
        self.assertEqual(phonetic_key("nite"), phonetic_key("night"))

    def test_generate_deletes_respects_distance_and_prefix_length(self) -> None:
        dels = generate_deletes("dog", max_distance=2, prefix_length=7)
        self.assertIn("og", dels)
        self.assertIn("dg", dels)
        self.assertIn("do", dels)
        self.assertIn("d", dels)
        self.assertEqual(generate_deletes("dog", max_distance=0), set())

    def test_should_skip_token_guardrails(self) -> None:
        self.assertEqual(should_skip_token(""), "empty")
        self.assertEqual(should_skip_token("https://example.com"), "url_or_email")
        self.assertEqual(should_skip_token("user@example.com"), "url_or_email")
        self.assertEqual(should_skip_token("42px"), "numeric")
        self.assertEqual(should_skip_token("don't"), "contraction")
        self.assertEqual(should_skip_token("foo_bar"), "code_identifier")
        self.assertEqual(should_skip_token("camelCase"), "code_identifier")
        self.assertEqual(should_skip_token("Atlanta"), "proper_noun_or_capitalized")
        self.assertIsNone(should_skip_token("teh"))
        self.assertIsNone(should_skip_token("Atlanta", allow_capitalized=True))

    def test_symspell_index_and_entropy_dag_surprisal_tie_breaker(self) -> None:
        idx = SymSpellIndex(max_distance=2)
        count = idx.build({"the": 100, "them": 20, "then": 15, "phantom": 10, "definitely": 30, "receive": 25})
        self.assertEqual(count, 6)

        self.assertEqual(idx.suggest("teh")[0].word, "the")
        self.assertEqual(idx.suggest("teh")[0].distance, 1)
        self.assertEqual(idx.suggest("recieve")[0].word, "receive")
        self.assertEqual(idx.suggest("fantom", include_phonetic=True)[0].word, "phantom")
        self.assertEqual(idx.suggest("the")[0].method, "exact")

        # Entropy-DAG context tie-breaker favors 'then' after 'and' when 'and then' is trained heavily.
        corpus = " ".join(["start and then end"] * 12 + ["start and them end"] * 2)
        engine = FactorialLogicEngine(
            config=EngineConfig(max_depth=2, beam_width=16, min_entropy_gain=0.05),
            tokenizer=Tokenizer("word"),
        )
        engine.fit_text(corpus)
        # 'thex' is distance 1 from both 'them' and 'then'
        ranked = idx.suggest("thex", engine=engine, history=["start", "and"])
        self.assertEqual(ranked[0].word, "then")
        self.assertIsNotNone(ranked[0].context_surprisal_bits)
        self.assertLess(ranked[0].context_surprisal_bits, ranked[1].context_surprisal_bits)


class SpellingPackIntegrationTests(unittest.TestCase):
    def test_english_lexicon_suggest_spelling_and_sqlite_delete_index(self) -> None:
        reg = default_pack_registry()
        ver = reg.verification("english_lexicon")
        self.assertIsNotNone(ver)
        assert ver is not None
        self.assertTrue(ver.verified, msg=str(ver.to_dict()))
        self.assertEqual(ver.checks_run, 9)

        teh = reg.invoke(Command(name="suggest_spelling", args={"word": "teh"}))
        self.assertEqual(teh.status, "ok")
        self.assertEqual(teh.data["suggestions"][0]["word"], "the")
        self.assertEqual(teh.data["source"], "starter_symspell")

        skip = reg.invoke(Command(name="suggest_spelling", args={"word": "foo_bar"}))
        self.assertTrue(skip.data["skipped"])
        self.assertEqual(skip.data["skip_reason"], "code_identifier")

        # Build disk-backed lexicon DB WITH SymSpell delete index tables
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            tsv = tmp_dir / "eng.tsv"
            tsv.write_text(
                "receive\treceived\tV;PST\n"
                "phantom\tphantom\tN;SG\n"
                "definitely\tdefinitely\tADV\n",
                encoding="utf-8",
            )
            db_path = tmp_dir / "english_lexicon.db"
            stats = build_pos_lexicon_db(tsv, db_path, fmt="tsv", build_deletes=True)
            self.assertTrue(stats["delete_index"])
            self.assertGreaterEqual(stats["spell_words_indexed"], 4)

            local_reg = PackRegistry()
            local_reg.register(build_english_lexicon_pack(local_db_path=db_path), verify=False)
            hit = local_reg.invoke(Command(name="suggest_spelling", args={"word": "recieved"}))
            self.assertEqual(hit.data["source"], "local_db_symspell")
            self.assertEqual(hit.data["suggestions"][0]["word"], "received")

            ph_hit = local_reg.invoke(Command(name="suggest_spelling", args={"word": "fantom"}))
            self.assertEqual(ph_hit.data["source"], "local_db_symspell")
            self.assertEqual(ph_hit.data["suggestions"][0]["word"], "phantom")

    def test_cli_suggest_spelling_invocation(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = cli_main([
                "--mode",
                "packs",
                "--pack-command",
                "suggest_spelling",
                "--pack-args",
                '{"word": "langauge"}',
                "--json",
            ])
        self.assertEqual(code, 0)
        obs = json.loads(buf.getvalue())
        self.assertEqual(obs["status"], "ok")
        self.assertEqual(obs["data"]["suggestions"][0]["word"], "language")


if __name__ == "__main__":
    unittest.main()
