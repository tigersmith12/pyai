import unittest

from pyai.benchmark import (
    FAILURE_MODE_ANALYSIS,
    MarkovBaseline,
    format_benchmark_report,
    run_combinatorial_stress_test,
    run_cross_entropy_benchmark,
    run_full_benchmark,
)


class BenchmarkTests(unittest.TestCase):
    def test_markov_baseline_normalizes_and_scores(self):
        mb = MarkovBaseline(order=2, smoothing="witten-bell")
        mb.fit(["a", "b", "c", "a", "b", "c"])
        dist = mb.predict_distribution(["a", "b"])
        self.assertAlmostEqual(sum(dist.values()), 1.0, places=12)
        self.assertGreater(dist["c"], dist["a"])
        metrics = mb.evaluate_tokens(["a", "b", "c"])
        self.assertLess(metrics["cross_entropy_bits"], 2.0)

    def test_combinatorial_stress_test_all_depths(self):
        rows = run_combinatorial_stress_test(depths=(2, 4, 6, 8), unpruned_node_cap=400, max_predicates=12, beam_width=12)
        self.assertEqual(len(rows), 12)
        depths = sorted({r.depth for r in rows})
        self.assertEqual(depths, [2, 4, 6, 8])
        d8_unpruned = next(r for r in rows if r.depth == 8 and r.variant == "unpruned_factorial")
        d8_pruned = next(r for r in rows if r.depth == 8 and r.variant == "pruned_mdl_dag")
        d8_bitmask = next(r for r in rows if r.depth == 8 and r.variant == "pruned_dag_bitmask")
        self.assertTrue(d8_unpruned.hit_node_cap)
        self.assertLess(d8_pruned.nodes_created, d8_unpruned.nodes_created)
        self.assertLessEqual(d8_bitmask.nodes_created, d8_pruned.nodes_created)

    def test_cross_entropy_beats_markov_on_long_range_structured_logs(self):
        ce = run_cross_entropy_benchmark()
        st = ce["structured_logs"]
        dag_bpt = st["factorial_dag"]["cross_entropy_bits"]
        bm_bpt = st["factorial_dag_partition_bitmask"]["cross_entropy_bits"]
        markov3_bpt = next(m["cross_entropy_bits"] for m in st["markov_baselines"] if m["order"] == 3)
        self.assertLess(dag_bpt, markov3_bpt)
        self.assertLess(bm_bpt, markov3_bpt)
        self.assertLess(
            st["factorial_dag_partition_bitmask"]["nodes_created"],
            st["factorial_dag"]["nodes_created"] // 3,
        )

        proto = ce["rule_governed_protocol"]
        markov1_bpt = next(m["cross_entropy_bits"] for m in proto["markov_baselines"] if m["order"] == 1)
        self.assertLess(proto["factorial_dag"]["cross_entropy_bits"], markov1_bpt)
        self.assertLess(proto["factorial_dag_partition_bitmask"]["cross_entropy_bits"], markov1_bpt)

    def test_full_benchmark_report_contains_failure_modes(self):
        report = run_full_benchmark(depths=(2, 4), unpruned_node_cap=300)
        text = format_benchmark_report(report)
        self.assertIn("Combinatorial Stress Test", text)
        self.assertIn("Cross-Entropy & Compression Metric", text)
        self.assertIn("Traceable Inference Walkthrough", text)
        self.assertIn("Failure Mode Analysis", text)
        self.assertGreaterEqual(len(FAILURE_MODE_ANALYSIS), 3)


if __name__ == "__main__":
    unittest.main()
