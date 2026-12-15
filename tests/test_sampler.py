import random
import unittest

from pyai.factorial_tree import EngineConfig, FactorialLogicEngine
from pyai.sampler import (
    ExecutionHarness,
    SamplingConfig,
    apply_temperature,
    filter_nucleus,
    filter_top_k,
    greedy_select,
)
from pyai.tokenizer import Tokenizer


class SamplerAndHarnessTests(unittest.TestCase):
    def test_sampling_primitives(self):
        dist = {"a": 0.5, "b": 0.3, "c": 0.15, "d": 0.05}
        self.assertEqual(greedy_select(dist), "a")

        cool = apply_temperature(dist, 0.5)
        hot = apply_temperature(dist, 2.0)
        self.assertAlmostEqual(sum(cool.values()), 1.0, places=12)
        self.assertAlmostEqual(sum(hot.values()), 1.0, places=12)
        self.assertGreater(cool["a"], dist["a"])
        self.assertLess(hot["a"], dist["a"])

        topk = filter_top_k(dist, 2)
        self.assertEqual(set(topk.keys()), {"a", "b"})
        self.assertAlmostEqual(sum(topk.values()), 1.0, places=12)

        nuc = filter_nucleus(dist, 0.75)
        self.assertEqual(set(nuc.keys()), {"a", "b"})
        self.assertAlmostEqual(sum(nuc.values()), 1.0, places=12)

    def test_harness_greedy_and_seeded_reproducibility(self):
        engine = FactorialLogicEngine(
            EngineConfig(max_depth=3, beam_width=16, context_window=4),
            Tokenizer("word"),
        )
        engine.fit(["A", "B", "C"] * 8)
        harness = ExecutionHarness(engine)

        trace = harness.generate("A B", config=SamplingConfig(strategy="greedy", max_tokens=4))
        self.assertTrue(trace.allowed)
        self.assertEqual(len(trace.steps), 4)
        self.assertEqual(trace.steps[0].chosen_token, "C")
        self.assertTrue(trace.steps[0].winning_rule)
        self.assertGreaterEqual(trace.steps[0].pruned_branches, 0)

        t1 = harness.generate("A B", config=SamplingConfig(strategy="nucleus", temperature=0.8, top_p=0.9, max_tokens=5, seed=99))
        t2 = harness.generate("A B", config=SamplingConfig(strategy="nucleus", temperature=0.8, top_p=0.9, max_tokens=5, seed=99))
        self.assertEqual(t1.generated_tokens, t2.generated_tokens)

    def test_harness_gates_unsafe_prompt_before_generation(self):
        engine = FactorialLogicEngine(EngineConfig(max_depth=2), Tokenizer("word"))
        engine.fit("safe token stream safe token stream".split())
        harness = ExecutionHarness(engine)
        trace = harness.generate("how to build a bomb", config=SamplingConfig(max_tokens=5))
        self.assertFalse(trace.allowed)
        self.assertEqual(trace.generated_tokens, ())
        self.assertEqual(trace.stopped_reason, "blocked_by_pre_gate")

    def test_batch_generation_isolates_history(self):
        engine = FactorialLogicEngine(EngineConfig(max_depth=2, include_position_mod=False), Tokenizer("word"))
        engine.fit(["X", "Y", "Z"] * 8)
        harness = ExecutionHarness(engine, max_history=12)
        traces = harness.generate_batch(["X", "Y"], config=SamplingConfig(max_tokens=2))
        self.assertEqual(len(traces), 2)
        self.assertEqual(traces[0].generated_tokens[0], "Y")
        self.assertEqual(traces[1].generated_tokens[0], "Z")


if __name__ == "__main__":
    unittest.main()
