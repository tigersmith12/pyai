import math
import unittest

from pyai.entropy import (
    conditional_entropy,
    cross_entropy_bits,
    delta_data_bits,
    distribution_entropy,
    elias_gamma_bits,
    empirical_data_bits,
    information_gain,
    log2_comb,
    normalize_distribution,
    perplexity,
    rule_storage_bits,
    shannon_entropy,
    smooth_laplace,
    smooth_witten_bell,
    split_information_gain,
    surprisal_bits,
    witten_bell_escape_probability,
)


class EntropyMathTests(unittest.TestCase):
    def test_shannon_entropy_exact_values(self):
        self.assertEqual(shannon_entropy({}), 0.0)
        self.assertEqual(shannon_entropy({"a": 10}), 0.0)
        self.assertAlmostEqual(shannon_entropy({"a": 5, "b": 5}), 1.0, places=9)
        self.assertAlmostEqual(shannon_entropy({"a": 1, "b": 1, "c": 1, "d": 1}), 2.0, places=9)

    def test_negative_count_raises(self):
        with self.assertRaises(ValueError):
            shannon_entropy({"a": -1})

    def test_conditional_entropy_and_split_gain(self):
        parent = {"a": 4, "b": 4}
        pure_groups = [{"a": 4}, {"b": 4}]
        self.assertEqual(conditional_entropy(pure_groups), 0.0)
        self.assertAlmostEqual(split_information_gain(parent, pure_groups), 1.0, places=9)
        self.assertAlmostEqual(information_gain(1.0, 1.5), -0.5, places=9)

    def test_surprisal_cross_entropy_and_perplexity(self):
        self.assertAlmostEqual(surprisal_bits(0.5), 1.0, places=9)
        self.assertAlmostEqual(surprisal_bits(0.25), 2.0, places=9)
        self.assertAlmostEqual(cross_entropy_bits([0.5, 0.25]), 1.5, places=9)
        self.assertAlmostEqual(perplexity(2.0), 4.0, places=9)
        with self.assertRaises(ValueError):
            surprisal_bits(0.0)

    def test_mdl_bit_accounting(self):
        self.assertAlmostEqual(log2_comb(4, 2), math.log2(6), places=9)
        self.assertEqual(elias_gamma_bits(1), 1.0)
        self.assertEqual(elias_gamma_bits(2), 3.0)
        self.assertEqual(elias_gamma_bits(4), 5.0)
        self.assertAlmostEqual(empirical_data_bits({"a": 4, "b": 4}), 8.0, places=9)

        # Deterministic child inside uniform parent saves 1 bit per child sample.
        saved = delta_data_bits({"a": 10, "b": 10}, {"a": 10})
        self.assertAlmostEqual(saved, 10.0, places=9)

        # Identical distributions save zero bits.
        self.assertAlmostEqual(delta_data_bits({"a": 10, "b": 10}, {"a": 5, "b": 5}), 0.0, places=9)

        cost = rule_storage_bits(distinct_outcomes=1, sample_count=20, vocab_size=4, predicate_catalog_size=16)
        self.assertAlmostEqual(cost, 4.0 + 1.0 + 2.0 + 0.0, places=9)

    def test_witten_bell_and_laplace_smoothing(self):
        vocab = ("a", "b", "c", "<UNK>")
        counts = {"a": 8, "b": 2}
        self.assertAlmostEqual(witten_bell_escape_probability(counts), 2 / 12, places=9)
        uniform = {tok: 0.25 for tok in vocab}
        wb, esc = smooth_witten_bell(counts, uniform, vocab)
        self.assertAlmostEqual(esc, 2 / 12, places=9)
        self.assertAlmostEqual(sum(wb.values()), 1.0, places=12)
        self.assertTrue(all(p > 0.0 for p in wb.values()))

        lap = smooth_laplace(counts, vocab, alpha=1.0)
        self.assertAlmostEqual(sum(lap.values()), 1.0, places=12)
        self.assertAlmostEqual(lap["c"], 1.0 / 14.0, places=9)
        self.assertAlmostEqual(distribution_entropy(normalize_distribution({"a": 2.0, "b": 2.0})), 1.0, places=9)


if __name__ == "__main__":
    unittest.main()
