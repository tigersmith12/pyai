import unittest

from pyai.tokenizer import (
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


class TokenizerAndPredicateTests(unittest.TestCase):
    def test_char_word_and_structural_tokenizers(self):
        char_tok = Tokenizer("char")
        tokens = char_tok.tokenize("ab cd!")
        self.assertEqual(tokens, ["a", "b", " ", "c", "d", "!"])
        self.assertEqual(char_tok.detokenize(tokens), "ab cd!")

        word_tok = Tokenizer("word")
        wtokens = word_tok.tokenize("hello, world 42!")
        self.assertEqual(wtokens, ["hello", ",", "world", "42", "!"])
        self.assertEqual(word_tok.detokenize(wtokens), "hello, world 42!")

        struct_tok = Tokenizer("structural")
        stokens = struct_tok.tokenize("if x >= 10: y='ok'")
        self.assertIn(">=", stokens)
        self.assertIn("10", stokens)
        self.assertIn("'ok'", stokens)
        self.assertEqual(classify_token("10"), "NUM")
        self.assertEqual(classify_token(">="), "OP")
        self.assertEqual(classify_token("'ok'"), "STR")

    def test_predicate_evaluations(self):
        ctx = ("A", "B", "A", "B")
        self.assertTrue(exact_pred(-1, "B").evaluate(ctx))
        self.assertFalse(exact_pred(-1, "A").evaluate(ctx))
        self.assertTrue(class_pred(-2, "UPPER").evaluate(ctx))
        self.assertTrue(offset_eq_pred(-1, -3).evaluate(ctx))
        self.assertFalse(offset_eq_pred(-1, -2).evaluate(ctx))
        self.assertTrue(cycle_pred(2, 2).evaluate(ctx))
        self.assertFalse(cycle_pred(1, 2).evaluate(ctx))
        self.assertTrue(pos_mod_pred(4, 2).evaluate(ctx, position=10))
        self.assertFalse(pos_mod_pred(4, 2).evaluate(ctx, position=None))
        self.assertTrue(negate_pred(exact_pred(-1, "Z")).evaluate(ctx))

    def test_canonicalization_dedup_entailment_and_unsat(self):
        p1 = exact_pred(-1, "5")
        p2 = class_pred(-1, "NUM")
        p3 = negate_pred(exact_pred(-1, "9"))
        # Double negation collapses.
        self.assertEqual(negate_pred(negate_pred(p1)), p1)

        # Commutativity + entailment: exact(-1)='5' entails class(-1)=NUM and not(exact(-1)='9').
        c_a = canonicalize_predicates([p1, p2, p3])
        c_b = canonicalize_predicates([p3, p2, p1])
        self.assertEqual(c_a, (p1,))
        self.assertEqual(c_a, c_b)
        self.assertEqual(state_hash(c_a), state_hash(c_b))

        # Contradictions return None (UNSAT).
        self.assertIsNone(canonicalize_predicates([exact_pred(-1, "a"), exact_pred(-1, "b")]))
        self.assertIsNone(canonicalize_predicates([p1, negate_pred(p1)]))
        self.assertIsNone(canonicalize_predicates([exact_pred(-1, "5"), class_pred(-1, "LOWER")]))
        self.assertIsNone(canonicalize_predicates([exact_pred(-1, "a"), exact_pred(-2, "b"), offset_eq_pred(-1, -2)]))
        self.assertIsNone(canonicalize_predicates([pos_mod_pred(3, 0), pos_mod_pred(3, 1)]))
        self.assertIsNone(canonicalize_predicates([pos_mod_pred(2, 0), pos_mod_pred(4, 1)]))
        self.assertIsNotNone(canonicalize_predicates([pos_mod_pred(2, 0), pos_mod_pred(4, 2)]))


if __name__ == "__main__":
    unittest.main()
