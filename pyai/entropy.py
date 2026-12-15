"""Exact Shannon information theory and Minimum Description Length (MDL) accounting.

Every calculation is strictly symbolic and traceable to symbol frequency counts
and base-2 logarithms. No neural weights, embeddings, or external libraries are
used anywhere in this module.

Key definitions:
- Shannon entropy (bits):
      H(X) = -sum_{x: c(x) > 0} P(x) * log2(P(x))
- Empirical conditional entropy (bits):
      H(Y | X) = sum_v (N_v / N) * H(Y | X = v)
- Branch entropy reduction (conditional information gain):
      Delta H = H_parent - H_child
- Surprisal (self-information, bits):
      I(x) = -log2(P(x))
- Two-part MDL description length (bits):
      L(Model, Data) = L_model(rule, support) + L_data(Data | Model)
  where comparing a child rule against its parent on the SAME subset D_c gives:
      Delta Data Bits = N_c * D_KL(P_child || P_parent)
                      = sum_{y: c_c(y) > 0} c_c(y) * (log2(N_p / c_p(y)) - log2(N_c / c_c(y)))
  and adding a child rule pays explicit storage cost:
      Delta Rule Bits = log2(max(|P|, 2))          # predicate identifier
                      + elias_gamma_bits(k_c)      # distinct outcome count k_c >= 1
                      + log2(C(V, k_c))            # which k_c symbols appear
                      + ((k_c - 1) / 2) * log2(max(N_c, 2))  # Rissanen precision bits
"""

from __future__ import annotations

import math
from typing import Mapping, Sequence

LN2 = math.log(2.0)


def _clean_zero(value: float) -> float:
    return 0.0 if value == 0.0 else value


def log2_comb(n: int, k: int) -> float:
    """Exact base-2 logarithm of binomial coefficient C(n, k) via lgamma."""
    if k < 0 or k > n:
        raise ValueError(f"Invalid binomial parameters: n={n}, k={k}")
    if k == 0 or k == n:
        return 0.0
    value = (math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)) / LN2
    return _clean_zero(max(0.0, value))


def elias_gamma_bits(positive_int: int) -> float:
    """Prefix-free Elias gamma code length in bits for integers >= 1."""
    if positive_int < 1:
        raise ValueError(f"Elias gamma requires positive integer, got {positive_int}")
    return float(2 * int(math.floor(math.log2(positive_int))) + 1)


def shannon_entropy(counts: Mapping[str, int]) -> float:
    """Compute exact empirical Shannon entropy H(X) in bits from symbol counts."""
    if not isinstance(counts, Mapping):
        raise TypeError(
            f"shannon_entropy expects a mapping of symbol -> count, got {type(counts).__name__}"
        )
    total = 0
    for count in counts.values():
        if count < 0:
            raise ValueError(f"Symbol count cannot be negative: {count}")
        total += count
    if total <= 0:
        return 0.0
    entropy = 0.0
    for count in counts.values():
        if count == 0:
            continue
        prob = count / total
        entropy -= prob * math.log2(prob)
    return _clean_zero(max(0.0, entropy))


def distribution_entropy(distribution: Mapping[str, float]) -> float:
    """Compute Shannon entropy H(P) in bits for a normalized probability dictionary."""
    entropy = 0.0
    for prob in distribution.values():
        if prob < 0.0:
            raise ValueError(f"Probability cannot be negative: {prob}")
        if prob == 0.0:
            continue
        entropy -= prob * math.log2(prob)
    return _clean_zero(max(0.0, entropy))


def conditional_entropy(groups: Sequence[Mapping[str, int]]) -> float:
    """Compute weighted conditional entropy H(Y | X) in bits across partition groups."""
    grand_total = sum(sum(group.values()) for group in groups)
    if grand_total <= 0:
        return 0.0
    weighted = 0.0
    for group in groups:
        group_total = sum(group.values())
        if group_total > 0:
            weighted += (group_total / grand_total) * shannon_entropy(group)
    return _clean_zero(max(0.0, weighted))


def information_gain(parent_entropy_bits: float, child_entropy_bits: float) -> float:
    """Compute branch entropy reduction Delta H = H_parent - H_child (bits).

    Note: For a single subset child C of P, Delta H can be negative when C
    selects a noisier region than P. Negative values are preserved so callers
    can prune unhelpful specializations explicitly.
    """
    return _clean_zero(parent_entropy_bits - child_entropy_bits)


def split_information_gain(
    parent_counts: Mapping[str, int],
    child_groups: Sequence[Mapping[str, int]],
) -> float:
    """Compute non-negative partition information gain H(Y|P) - H(Y|split)."""
    return _clean_zero(max(0.0, shannon_entropy(parent_counts) - conditional_entropy(child_groups)))


def surprisal_bits(probability: float) -> float:
    """Compute exact self-information I(x) = -log2(P(x)) in bits."""
    if probability <= 0.0:
        raise ValueError(f"Surprisal is undefined for non-positive probability: {probability}")
    return _clean_zero(max(0.0, -math.log2(probability)))


def cross_entropy_bits(probabilities: Sequence[float]) -> float:
    """Compute mean bits-per-token cross-entropy -(1/T) sum log2(p_t)."""
    if not probabilities:
        return 0.0
    total = sum(surprisal_bits(p) for p in probabilities)
    return _clean_zero(total / len(probabilities))


def perplexity(mean_bits_per_token: float) -> float:
    """Compute perplexity 2^{H_cross}, guarding float overflow."""
    if mean_bits_per_token > 1000.0:
        return float("inf")
    return math.pow(2.0, mean_bits_per_token)


def empirical_data_bits(counts: Mapping[str, int]) -> float:
    """Compute empirical data encoding length N * H(Y | node) in bits."""
    total = sum(counts.values())
    if total <= 0:
        return 0.0
    return _clean_zero(total * shannon_entropy(counts))


def delta_data_bits(
    parent_counts: Mapping[str, int],
    child_counts: Mapping[str, int],
    *,
    vocab_size: int | None = None,
) -> float:
    """Exact bit savings encoding child's observations using child MLE vs parent MLE.

    Equals N_c * D_KL(P_child || P_parent), guaranteeing apples-to-apples
    comparison on the exact same N_c observed tokens. When parent lacks a token
    (e.g., synthetic test comparison), a minimal Laplace offset prevents
    division by zero; during valid tree expansion child support is always a
    subset of parent support.
    """
    child_total = sum(child_counts.values())
    parent_total = sum(parent_counts.values())
    if child_total <= 0 or parent_total <= 0:
        return 0.0

    needs_fallback = any(parent_counts.get(sym, 0) == 0 for sym, c in child_counts.items() if c > 0)
    eff_vocab = max(vocab_size or len(set(parent_counts) | set(child_counts)), 1)
    saved = 0.0
    for sym, c_count in child_counts.items():
        if c_count <= 0:
            continue
        p_child = c_count / child_total
        if needs_fallback:
            p_parent = (parent_counts.get(sym, 0) + 1.0) / (parent_total + eff_vocab)
        else:
            p_parent = parent_counts[sym] / parent_total
        saved += c_count * (math.log2(p_child) - math.log2(p_parent))
    return _clean_zero(max(0.0, saved))


def rule_storage_bits(
    distinct_outcomes: int,
    sample_count: int,
    vocab_size: int,
    predicate_catalog_size: int,
    *,
    predicate_count: int = 1,
) -> float:
    """Compute explicit two-part MDL storage cost in bits for a rule node.

    Components:
    1. Predicate identification: predicate_count * log2(max(|P|, 2)) bits.
    2. Distinct symbol count header: Elias gamma code length for k_c >= 1.
    3. Subset identity: log2(C(V, k_c)) bits to name which k_c symbols occur.
    4. Parameter precision (Rissanen/BIC): ((k_c - 1) / 2) * log2(max(N_c, 2)).
    """
    if distinct_outcomes <= 0 or sample_count <= 0:
        return 0.0
    eff_vocab = max(vocab_size, distinct_outcomes, 2)
    eff_catalog = max(predicate_catalog_size, 2)
    pred_bits = predicate_count * math.log2(eff_catalog)
    header_bits = elias_gamma_bits(distinct_outcomes)
    subset_bits = log2_comb(eff_vocab, distinct_outcomes)
    param_bits = 0.5 * (distinct_outcomes - 1) * math.log2(max(sample_count, 2))
    return _clean_zero(pred_bits + header_bits + subset_bits + param_bits)


def witten_bell_escape_probability(counts: Mapping[str, int]) -> float:
    """Compute Witten-Bell escape mass lambda = T / (N + T).

    T is the number of distinct observed symbol types and N is total token count.
    When N == 0, all mass escapes (lambda = 1.0).
    """
    total = sum(counts.values())
    if total <= 0:
        return 1.0
    distinct = sum(1 for c in counts.values() if c > 0)
    if distinct <= 0:
        return 1.0
    return distinct / (total + distinct)


def smooth_laplace(
    counts: Mapping[str, int],
    vocabulary: Sequence[str],
    *,
    alpha: float = 1.0,
) -> dict[str, float]:
    """Return a normalized add-alpha (Laplace) smoothed probability distribution."""
    if alpha <= 0.0:
        raise ValueError(f"Laplace alpha must be positive, got {alpha}")
    if not vocabulary:
        raise ValueError("Vocabulary must be non-empty.")
    total = sum(counts.get(tok, 0) for tok in vocabulary)
    denom = total + alpha * len(vocabulary)
    return {tok: (counts.get(tok, 0) + alpha) / denom for tok in vocabulary}


def smooth_witten_bell(
    counts: Mapping[str, int],
    backoff_distribution: Mapping[str, float],
    vocabulary: Sequence[str],
) -> tuple[dict[str, float], float]:
    """Interpolate node empirical MLE with a backoff distribution via Witten-Bell.

    P(y | s) = (1 - lambda) * (c_s(y) / N_s) + lambda * P_backoff(y)
    where lambda = T_s / (N_s + T_s). Returns (distribution, escape_weight).
    """
    if not vocabulary:
        raise ValueError("Vocabulary must be non-empty.")
    total = sum(counts.get(tok, 0) for tok in vocabulary)
    if total <= 0:
        return dict(backoff_distribution), 1.0
    distinct = sum(1 for tok in vocabulary if counts.get(tok, 0) > 0)
    escape = distinct / (total + distinct)
    keep = 1.0 - escape
    dist = {
        tok: keep * (counts.get(tok, 0) / total) + escape * backoff_distribution[tok]
        for tok in vocabulary
    }
    return dist, escape


def normalize_distribution(distribution: Mapping[str, float]) -> dict[str, float]:
    """Ensure a probability dictionary sums to 1.0 without altering ratios."""
    total = sum(distribution.values())
    if total <= 0.0:
        raise ValueError("Cannot normalize a distribution with non-positive mass.")
    return {tok: prob / total for tok, prob in distribution.items()}
