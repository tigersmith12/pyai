import unittest

from pyai.factorial_tree import EngineConfig, FactorialLogicEngine
from pyai.tokenizer import UNK_TOKEN, Tokenizer


class FactorialLogicEngineTests(unittest.TestCase):
    def test_dag_deduplication_shares_equivalent_permutations(self):
        tokens = list("ABABABABABABABAB")
        dedup_engine = FactorialLogicEngine(
            EngineConfig(max_depth=3, beam_width=16, min_entropy_gain=0.0, use_mdl_gate=False, use_dag_dedup=True, use_entropy_pruning=False, use_beam_pruning=False, max_predicates=10),
            Tokenizer("char"),
        )
        tree_engine = FactorialLogicEngine(
            EngineConfig(max_depth=3, beam_width=16, min_entropy_gain=0.0, use_mdl_gate=False, use_dag_dedup=False, use_entropy_pruning=False, use_beam_pruning=False, max_predicates=10),
            Tokenizer("char"),
        )
        dedup_stats = dedup_engine.fit(tokens)
        tree_stats = tree_engine.fit(tokens)

        self.assertGreater(dedup_stats.dag_dedup_hits, 0)
        self.assertEqual(tree_stats.dag_dedup_hits, 0)
        self.assertLess(dedup_stats.nodes_created, tree_stats.nodes_created)

    def test_exact_cycle_prediction_and_trace_accounting(self):
        tokens = list("ABCABCABCABCABCABC")
        engine = FactorialLogicEngine(
            EngineConfig(max_depth=4, beam_width=24, min_entropy_gain=0.05, min_support=2, context_window=4),
            Tokenizer("char"),
        )
        stats = engine.fit(tokens)
        self.assertGreater(stats.active_rule_nodes, 0)
        self.assertGreater(stats.pruned_total, 0)

        pred = engine.predict_distribution(list("ABCA"), position=18)
        self.assertAlmostEqual(sum(pred.distribution.values()), 1.0, places=12)
        top_tok, top_prob = pred.top_candidates(1)[0]
        self.assertEqual(top_tok, "B")
        self.assertGreater(top_prob, 0.75)
        self.assertEqual(pred.backoff_chain[-1].depth, 0)
        self.assertEqual(pred.backoff_chain[0].state_id, pred.winning_node.state_id)
        self.assertGreater(pred.surprisal_of("UNSEEN_SYMBOL"), pred.surprisal_of("B"))
        self.assertGreater(pred.distribution[UNK_TOKEN], 0.0)

    def test_laplace_smoothing_and_unseen_context_backoff(self):
        engine = FactorialLogicEngine(
            EngineConfig(max_depth=3, smoothing="laplace", laplace_alpha=0.5),
            Tokenizer("word"),
        )
        engine.fit(["x", "y", "x", "y", "x", "y"])
        pred = engine.predict_distribution(["unknown_a", "unknown_b"], position=10)
        self.assertAlmostEqual(sum(pred.distribution.values()), 1.0, places=12)
        self.assertTrue(all(p > 0.0 for p in pred.distribution.values()))
        self.assertEqual(pred.smoothing, "laplace")

    def test_determinism_across_runs(self):
        seq = list("ABACABACABACABAC")
        cfg = EngineConfig(max_depth=3, beam_width=12, max_predicates=20)
        e1 = FactorialLogicEngine(cfg, Tokenizer("char"))
        e2 = FactorialLogicEngine(cfg, Tokenizer("char"))
        s1 = e1.fit(seq)
        s2 = e2.fit(seq)
        self.assertEqual(s1.nodes_created, s2.nodes_created)
        self.assertEqual(s1.dag_dedup_hits, s2.dag_dedup_hits)
        self.assertEqual(e1.top_rules(5), e2.top_rules(5))

    def test_mdl_gate_blocks_noise_overfitting(self):
        # Balanced pseudo-periodic sequence with flat transitions for deep noise.
        seq = list("ABCD" * 8)
        no_mdl = FactorialLogicEngine(
            EngineConfig(max_depth=3, beam_width=16, min_entropy_gain=0.0, use_mdl_gate=False, use_entropy_pruning=False, use_beam_pruning=False, max_predicates=8),
            Tokenizer("char"),
        )
        with_mdl = FactorialLogicEngine(
            EngineConfig(max_depth=3, beam_width=16, min_entropy_gain=0.05, use_mdl_gate=True, use_entropy_pruning=True, use_beam_pruning=True, max_predicates=8),
            Tokenizer("char"),
        )
        s_nomdl = no_mdl.fit(seq)
        s_mdl = with_mdl.fit(seq)
        self.assertLessEqual(s_mdl.nodes_created, s_nomdl.nodes_created)
        for node in with_mdl.nodes.values():
            if node.active_for_inference and node.depth > 0:
                self.assertGreater(node.mdl_gain_bits, 0.0)

    def test_partition_split_gate_retains_noisy_subregime_nodes(self):
        from pyai.benchmark import make_rule_governed_sequence

        tokens = make_rule_governed_sequence(240)
        branch_eng = FactorialLogicEngine(
            EngineConfig(max_depth=4, beam_width=64, max_predicates=160, context_window=6, entropy_gate_mode="branch"),
            Tokenizer("word"),
        )
        part_eng = FactorialLogicEngine(
            EngineConfig(max_depth=4, beam_width=64, max_predicates=160, context_window=6, entropy_gate_mode="partition"),
            Tokenizer("word"),
        )
        either_eng = FactorialLogicEngine(
            EngineConfig(max_depth=4, beam_width=64, max_predicates=160, context_window=6, entropy_gate_mode="either"),
            Tokenizer("word"),
        )
        branch_eng.fit(tokens)
        part_eng.fit(tokens)
        either_eng.fit(tokens)

        noisy_branch = [
            n for n in branch_eng.nodes.values()
            if n.depth > 1 and n.active_for_inference and n.entropy_gain_bits < 0.0
        ]
        noisy_part = [
            n for n in part_eng.nodes.values()
            if n.depth > 1 and n.active_for_inference and n.entropy_gain_bits < 0.0
        ]
        noisy_either = [
            n for n in either_eng.nodes.values()
            if n.depth > 1 and n.active_for_inference and n.entropy_gain_bits < 0.0
        ]
        self.assertEqual(noisy_branch, [])
        self.assertGreater(len(noisy_part), 0)
        self.assertGreater(len(noisy_either), 0)
        self.assertTrue(all(n.split_gain_bits >= 0.05 and n.mdl_gain_bits > 0.0 for n in noisy_part))

    def test_bitmask_dedup_collapses_data_dependent_aliases(self):
        from pyai.benchmark import STRUCTURED_TEXT_TEST, STRUCTURED_TEXT_TRAIN

        tok = Tokenizer("structural")
        train = tok.tokenize(STRUCTURED_TEXT_TRAIN)
        test = tok.tokenize(STRUCTURED_TEXT_TEST)

        plain = FactorialLogicEngine(
            EngineConfig(max_depth=4, beam_width=64, max_predicates=160, context_window=6, use_bitmask_dedup=False),
            tok,
        )
        dedup = FactorialLogicEngine(
            EngineConfig(max_depth=4, beam_width=64, max_predicates=160, context_window=6, use_bitmask_dedup=True),
            tok,
        )
        s_plain = plain.fit(train)
        s_dedup = dedup.fit(train)

        self.assertEqual(s_plain.bitmask_dedup_hits, 0)
        self.assertGreater(s_dedup.predicate_aliases_merged, 0)
        self.assertGreater(s_dedup.bitmask_dedup_hits, 0)
        self.assertLess(s_dedup.nodes_created, s_plain.nodes_created // 3)
        self.assertTrue(any("OP" in alias for vals in dedup.predicate_aliases.values() for alias in vals))

        ev_plain = plain.evaluate_tokens(test, initial_context=train[-6:], start_position=len(train) - 6)
        ev_dedup = dedup.evaluate_tokens(test, initial_context=train[-6:], start_position=len(train) - 6)
        self.assertAlmostEqual(ev_plain.cross_entropy_bits, ev_dedup.cross_entropy_bits, places=4)

    def test_prefer_specialized_match_overrides_direct_mdl_parent_only(self):
        from pyai.benchmark import make_rule_governed_sequence

        tokens = make_rule_governed_sequence(240)
        eng = FactorialLogicEngine(
            EngineConfig(max_depth=4, beam_width=64, max_predicates=160, context_window=6, entropy_gate_mode="partition", prefer_specialized_match=True),
            Tokenizer("word"),
        )
        eng.fit(tokens)
        pred = eng.predict_distribution(tokens[-6:], position=len(tokens))
        self.assertAlmostEqual(sum(pred.distribution.values()), 1.0, places=12)
        self.assertEqual(pred.backoff_chain[-1].depth, 0)


if __name__ == "__main__":
    unittest.main()
