"""Tests for the WordNet-style semantic pack and Princeton/OEWN data.* parser."""

from pathlib import Path
import tempfile
import unittest

from pyai import (
    Command,
    PackRegistry,
    build_english_wordnet_pack,
    build_wordnet_db,
    default_pack_registry,
)


class EnglishWordNetPackTests(unittest.TestCase):
    def setUp(self) -> None:
        self.registry = default_pack_registry()
        self.pack = build_english_wordnet_pack()

    def test_starter_wordnet_checks_and_graph_integrity(self) -> None:
        ver = self.registry.verification("english_wordnet")
        self.assertIsNotNone(ver)
        assert ver is not None
        self.assertTrue(ver.verified, msg=str(ver.to_dict()))
        self.assertTrue(self.registry.audit_pack("english_wordnet")["ready"])

        ids = {s["id"] for s in self.pack.data["synsets"]}
        for syn in self.pack.data["synsets"]:
            for rel_type, targets in (syn.get("relations") or {}).items():
                for tgt in targets:
                    self.assertIn(tgt, ids, f"dangling {rel_type} target {tgt!r} from {syn['id']!r}")

    def test_relations_inverse_hyponyms_and_lowest_common_hypernym(self) -> None:
        # Inverse hyponym inferred automatically from hypernym edges
        rels = self.registry.invoke(Command(name="find_word_relations", args={"word": "mammal", "relation": "hyponym"}))
        self.assertTrue(rels.data["found"])
        hyponym_ids = [item["id"] for item in rels.data["relations"]["hyponym"]]
        self.assertIn("n:dog.01", hyponym_ids)
        self.assertIn("n:cat.01", hyponym_ids)

        # Antonym relation
        ant = self.registry.invoke(Command(name="find_word_relations", args={"word": "fast", "relation": "antonym"}))
        self.assertEqual(ant.data["relations"]["antonym"][0]["id"], "a:slow.01")

        # Compare concepts: dog & cat share mammal (dist=2); dog & oak share living_thing
        dc = self.registry.invoke(Command(name="compare_concepts", args={"concept_a": "dog", "concept_b": "cat"}))
        self.assertEqual(dc.data["lowest_common_hypernym"], "n:mammal.01")
        self.assertEqual(dc.data["distance"], 2)

        do = self.registry.invoke(Command(name="compare_concepts", args={"concept_a": "dog", "concept_b": "oak"}))
        self.assertEqual(do.data["lowest_common_hypernym"], "n:living_thing.01")
        self.assertGreater(do.data["distance"], dc.data["distance"])

    def test_princeton_wordnet_data_parser_and_local_db_upgrade(self) -> None:
        # Synthetic official Princeton WordNet / Open English WordNet data.noun format lines
        sample_noun = (
            "  Header license line\n"
            "00001740 03 n 01 entity 0 001 ~ 02084071 n 0000 | that which is perceived or known\n"
            "01861778 05 n 01 mammal 0 001 @ 00001740 n 0000 | warm-blooded vertebrate\n"
            "02084071 05 n 02 dog 0 domestic_dog 0 001 @ 01861778 n 0000 | domesticated canine; \"the dog barked\"\n"
            "02121620 05 n 01 cat 0 001 @ 01861778 n 0000 | small domesticated feline\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            dict_dir = Path(tmp) / "dict"
            dict_dir.mkdir()
            (dict_dir / "data.noun").write_text(sample_noun, encoding="utf-8")
            db_path = Path(tmp) / "english_wordnet.db"
            stats = build_wordnet_db(dict_dir, db_path)
            self.assertEqual(stats["synsets_indexed"], 4)
            self.assertEqual(stats["lemmas_indexed"], 5)
            self.assertTrue(Path(stats["manifest_path"]).exists())

            local_reg = PackRegistry()
            local_reg.register(build_english_wordnet_pack(local_db_path=db_path), verify=False)
            syn = local_reg.invoke(Command(name="lookup_synset", args={"query": "domestic dog"}))
            self.assertTrue(syn.data["found"])
            self.assertEqual(syn.data["source"], "local_db")
            self.assertEqual(syn.data["synsets"][0]["id"], "n:02084071")
            self.assertIn("the dog barked", syn.data["synsets"][0]["examples"])

            cmp_obs = local_reg.invoke(Command(name="compare_concepts", args={"concept_a": "dog", "concept_b": "cat"}))
            self.assertTrue(cmp_obs.data["connected"])
            self.assertEqual(cmp_obs.data["lowest_common_hypernym"], "n:01861778")
            self.assertEqual(cmp_obs.data["distance"], 2)


if __name__ == "__main__":
    unittest.main()
