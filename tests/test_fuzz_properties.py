"""Deterministic property-based and adversarial fuzz checks (stdlib only).

All randomized cases use fixed seeds so failures are reproducible offline with
no external fuzzing packages. Covers:
1. Tokenizer / detokenizer edge cases (Unicode, emoji, quotes, control chars,
   operators, long strings, empty/whitespace inputs).
2. Algebraic soundness of predicate canonicalization (commutativity,
   idempotence, double negation, UNSAT soundness, entailment equivalence).
3. Shannon entropy, conditional entropy, MDL bit, and smoothing invariants.
4. FactorialLogicEngine on adversarial corpora (length-1, constant, literal
   sentinel tokens, Unicode, pure noise) and larger structured streams (~1,200 tokens).
5. Sampler numerical stability at extreme temperatures, top-k, and top-p values.
"""

from __future__ import annotations

from collections import Counter
import math
import random
import string
import unittest

from pyai.agents import minimize_context
from pyai.entropy import (
    conditional_entropy,
    delta_data_bits,
    rule_storage_bits,
    shannon_entropy,
    smooth_laplace,
    smooth_witten_bell,
    split_information_gain,
    surprisal_bits,
)
from pyai.factorial_tree import EngineConfig, FactorialLogicEngine
from pyai.sampler import (
    ExecutionHarness,
    SamplingConfig,
    apply_temperature,
    filter_nucleus,
    filter_top_k,
)
from pyai.tokenizer import (
    BOS_TOKEN,
    UNK_TOKEN,
    Tokenizer,
    canonicalize_predicates,
    class_pred,
    classify_token,
    cycle_pred,
    exact_pred,
    negate_pred,
    offset_eq_pred,
    pos_mod_pred,
    state_hash,
)


def _random_predicate_pool(rng: random.Random):
    tokens = ["a", "b", "5", "9", "=", "\n", "Hi"]
    classes = ["LOWER", "NUM", "OP", "NL", "TITLE", "BOS"]
    pool = []
    for _ in range(4):
        pool.append(exact_pred(rng.choice([-1, -2, -3]), rng.choice(tokens)))
        pool.append(class_pred(rng.choice([-1, -2, -3]), rng.choice(classes)))
    pool.append(offset_eq_pred(-1, -2))
    pool.append(offset_eq_pred(-1, -3))
    pool.append(offset_eq_pred(-2, -3))
    pool.append(cycle_pred(1, 2))
    pool.append(cycle_pred(2, 2))
    pool.append(pos_mod_pred(2, rng.choice([0, 1])))
    pool.append(pos_mod_pred(4, rng.choice([0, 1, 2, 3])))
    base = list(pool)
    for _ in range(6):
        pool.append(negate_pred(rng.choice(base)))
    return pool


class FuzzAndPropertyTests(unittest.TestCase):
    def test_tokenizer_adversarial_streams(self):
        rng = random.Random(2026)
        alphabet = (
            string.ascii_letters
            + string.digits
            + string.punctuation
            + " \t\r\n"
            + "αβγλ日本語🔥\x00é"
        )
        samples = [
            "",
            "   \t\r\n  ",
            '"unterminated string with == and <= 123',
            "'escaped \\' quote' -> foo::bar ** 2 // 3 != 0 && 1 || 2",
            "9" * 80 + "." + "1" * 40,
            "a" * 2000,
            "(\n{\n[\n]\n}\n)",
            f"{BOS_TOKEN} {UNK_TOKEN} \x00 🔥",
        ]
        for _ in range(60):
            length = rng.randint(0, 180)
            samples.append("".join(rng.choice(alphabet) for _ in range(length)))

        char_tok = Tokenizer("char")
        word_tok = Tokenizer("word")
        struct_tok = Tokenizer("structural")

        for text in samples:
            c_tokens = char_tok.tokenize(text)
            self.assertEqual(char_tok.detokenize(c_tokens), text)

            for tok in (word_tok, struct_tok):
                tokens = tok.tokenize(text)
                self.assertIsInstance(tokens, list)
                for item in tokens:
                    self.assertTrue(item)
                    self.assertIsInstance(classify_token(item), str)
                self.assertIsInstance(tok.detokenize(tokens), str)

    def test_canonicalization_algebraic_soundness(self):
        rng = random.Random(1337)
        contexts = [
            tuple(rng.choice(["a", "b", "5", "9", "=", "\n", "Hi"]) for _ in range(rng.randint(0, 5)))
            for _ in range(40)
        ]
        positions = [rng.randint(0, 15) for _ in range(40)]

        for _ in range(180):
            pool = _random_predicate_pool(rng)
            chosen = [rng.choice(pool) for _ in range(rng.randint(1, 4))]
            canon = canonicalize_predicates(chosen)

            # Permutation invariance (commutativity).
            shuffled = list(chosen)
            rng.shuffle(shuffled)
            canon_shuffled = canonicalize_predicates(shuffled)
            self.assertEqual(canon, canon_shuffled)

            if canon is None:
                # UNSAT soundness: no context+position may satisfy all original predicates.
                for ctx, pos in zip(contexts, positions):
                    self.assertFalse(
                        all(p.evaluate(ctx, pos) for p in chosen),
                        msg=f"UNSAT false positive for {chosen} on ctx={ctx}, pos={pos}",
                    )
            else:
                # Idempotence and stable hash invariance.
                self.assertEqual(canonicalize_predicates(canon + canon), canon)
                self.assertEqual(state_hash(canon), state_hash(canon_shuffled))
                # Semantic equivalence of entailment reduction.
                for ctx, pos in zip(contexts, positions):
                    lhs = all(p.evaluate(ctx, pos) for p in chosen)
                    rhs = all(p.evaluate(ctx, pos) for p in canon)
                    self.assertEqual(
                        lhs,
                        rhs,
                        msg=f"Equivalence mismatch: {chosen} -> {canon} on ctx={ctx}, pos={pos}",
                    )

    def test_entropy_mdl_and_smoothing_properties(self):
        rng = random.Random(77)
        vocab = ("a", "b", "c", "d", "e", UNK_TOKEN)
        for _ in range(100):
            n_groups = rng.randint(1, 4)
            groups = []
            merged: Counter[str] = Counter()
            for _ in range(n_groups):
                g = {sym: rng.randint(0, 15) for sym in vocab[:-1]}
                groups.append(g)
                merged.update(g)

            h_parent = shannon_entropy(merged)
            self.assertGreaterEqual(h_parent, 0.0)
            support = sum(1 for c in merged.values() if c > 0)
            if support > 0:
                self.assertLessEqual(h_parent, math.log2(support) + 1e-9)

            h_cond = conditional_entropy(groups)
            self.assertLessEqual(h_cond, h_parent + 1e-9)
            self.assertGreaterEqual(split_information_gain(merged, groups), 0.0)

            child = groups[0]
            self.assertGreaterEqual(delta_data_bits(merged, child, vocab_size=len(vocab)), 0.0)
            distinct_c = sum(1 for c in child.values() if c > 0)
            total_c = sum(child.values())
            if distinct_c > 0 and total_c > 0:
                cost = rule_storage_bits(distinct_c, total_c, len(vocab), 12)
                self.assertTrue(math.isfinite(cost) and cost >= 0.0)

            uniform = {t: 1.0 / len(vocab) for t in vocab}
            wb, esc = smooth_witten_bell(child, uniform, vocab)
            self.assertAlmostEqual(sum(wb.values()), 1.0, places=12)
            self.assertTrue(0.0 <= esc <= 1.0)
            self.assertTrue(all(p > 0.0 and math.isfinite(surprisal_bits(p)) for p in wb.values()))

            lap = smooth_laplace(child, vocab, alpha=rng.uniform(0.01, 5.0))
            self.assertAlmostEqual(sum(lap.values()), 1.0, places=12)
            self.assertTrue(all(p > 0.0 for p in lap.values()))

    def test_engine_adversarial_sequences_and_configurations(self):
        rng = random.Random(31415)
        adversarial = [
            ["only"],
            ["a"] * 40,
            [BOS_TOKEN, UNK_TOKEN, "\n", "🔥", "\x00"] * 10,
            [rng.choice([f"t{i}" for i in range(10)]) for _ in range(120)],  # pure noise
        ]
        configs = [
            EngineConfig(max_depth=3, beam_width=12, max_predicates=24, entropy_gate_mode="branch", use_bitmask_dedup=False, smoothing="witten-bell"),
            EngineConfig(max_depth=3, beam_width=12, max_predicates=24, entropy_gate_mode="partition", use_bitmask_dedup=True, smoothing="witten-bell"),
            EngineConfig(max_depth=3, beam_width=12, max_predicates=24, entropy_gate_mode="either", use_bitmask_dedup=True, prefer_specialized_match=True, smoothing="laplace"),
        ]
        for seq in adversarial:
            for cfg in configs:
                engine = FactorialLogicEngine(cfg, Tokenizer("word"))
                stats = engine.fit(seq)
                self.assertGreaterEqual(stats.nodes_created, 1)
                self.assertGreaterEqual(stats.pruned_total, 0)
                for node in engine.nodes.values():
                    if node.depth > 0 and node.active_for_inference:
                        self.assertGreater(node.mdl_gain_bits, 0.0)
                pred = engine.predict_distribution(seq[-4:], position=len(seq))
                self.assertAlmostEqual(sum(pred.distribution.values()), 1.0, places=12)
                self.assertTrue(all(math.isfinite(p) and p > 0.0 for p in pred.distribution.values()))
                ev = engine.evaluate_tokens(["UNSEEN_TOK", seq[0]], initial_context=seq[-4:], start_position=len(seq) - 4)
                self.assertTrue(math.isfinite(ev.cross_entropy_bits) and ev.cross_entropy_bits >= 0.0)

    def test_engine_larger_corpus_stays_bounded_and_calibrated(self):
        rng = random.Random(9001)
        services = ("auth", "billing", "search", "edge", "cache")
        codes = (("200", "ok"), ("404", "skip"), ("503", "retry"), ("429", "backoff"))
        lines = []
        for idx in range(120):
            svc = services[idx % len(services)]
            code, mode = rng.choice(codes)
            lat = str(10 + (idx * 7) % 90)
            lines.append(f"svc={svc} code={code} lat={lat} mode={mode}")
        corpus = "\n".join(lines) + "\n"

        tok = Tokenizer("structural")
        tokens = tok.tokenize(corpus)
        self.assertGreater(len(tokens), 1200)
        split = int(len(tokens) * 0.85)
        train, test = tokens[:split], tokens[split:]

        cfg = EngineConfig(
            max_depth=4,
            beam_width=32,
            max_predicates=80,
            context_window=6,
            entropy_gate_mode="partition",
            use_bitmask_dedup=True,
        )
        engine = FactorialLogicEngine(cfg, tok)
        stats = engine.fit(train)
        ev = engine.evaluate_tokens(test, initial_context=train[-6:], start_position=len(train) - 6)
        self.assertGreater(stats.bitmask_dedup_hits, 0)
        self.assertLess(ev.cross_entropy_bits, ev.uniform_bits_per_token)
        self.assertTrue(math.isfinite(ev.perplexity))

    def test_sampler_extreme_parameters_and_empty_prompt(self):
        dist = {"a": 0.9, "b": 0.09, "c": 0.009, "d": 0.001}
        for temp in (1e-3, 0.05, 1.0, 10.0, 100.0):
            scaled = apply_temperature(dist, temp)
            self.assertAlmostEqual(sum(scaled.values()), 1.0, places=12)
            self.assertTrue(all(math.isfinite(p) and p >= 0.0 for p in scaled.values()))

        self.assertEqual(set(filter_top_k(dist, 99).keys()), set(dist.keys()))
        self.assertEqual(set(filter_top_k(dist, 1).keys()), {"a"})
        self.assertEqual(set(filter_nucleus(dist, 1e-9).keys()), {"a"})
        self.assertEqual(set(filter_nucleus(dist, 1.0).keys()), set(dist.keys()))

        engine = FactorialLogicEngine(EngineConfig(max_depth=2, max_predicates=16), Tokenizer("char"))
        engine.fit(list("ABABABABABABABAB"))
        harness = ExecutionHarness(engine)
        empty_trace = harness.generate("", config=SamplingConfig(max_tokens=3))
        self.assertTrue(empty_trace.allowed)
        self.assertEqual(len(empty_trace.generated_tokens), 3)
        zero_trace = harness.generate("AB", config=SamplingConfig(max_tokens=0))
        self.assertEqual(zero_trace.generated_tokens, ())

        # minimize_context bounds + redaction on noisy strings
        noisy = "   token=secret12345\n\n" + ("word " * 500)
        minimized = minimize_context(noisy, max_chars=80)
        self.assertLessEqual(len(minimized), 80)
        self.assertIn("[REDACTED]", minimized)
        self.assertNotIn("secret12345", minimized)


if __name__ == "__main__":
    unittest.main()
