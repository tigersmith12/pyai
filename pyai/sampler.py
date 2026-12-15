"""Pure-Python execution harness and from-scratch sequence sampler.

Supports deterministic decoding strategies implemented exclusively with Python's
standard library:
- ``greedy``: deterministic argmax with lexicographic tie-breaking.
- ``temperature``: log-space temperature scaling + categorical sampling.
- ``top_k``: retain top ``k`` probability candidates, renormalize, sample.
- ``nucleus``: smallest top-mass subset with cumulative mass >= ``top_p``, sample.

Every generated token is checked through PyAI's ``SafetyPolicy`` gate before
being returned and produces a complete inspection trace naming the winning DAG
rule, depth, entropy in bits, MDL gain, surprisal, and pruned branch count.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import random
from typing import Mapping, Sequence

from .entropy import normalize_distribution, surprisal_bits
from .factorial_tree import FactorialLogicEngine
from .models import Action, GateResult
from .policy import SafetyPolicy


@dataclass(frozen=True)
class SamplingConfig:
    """Configuration for deterministic or stochastic token generation."""

    strategy: str = "greedy"
    temperature: float = 1.0
    top_k: int = 5
    top_p: float = 0.9
    max_tokens: int = 16
    seed: int | None = 42
    stop_tokens: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.strategy not in ("greedy", "temperature", "top_k", "nucleus"):
            raise ValueError(f"Unsupported strategy {self.strategy!r}")
        if self.temperature <= 0.0:
            raise ValueError("temperature must be > 0")
        if self.top_k < 1:
            raise ValueError("top_k must be >= 1")
        if not 0.0 < self.top_p <= 1.0:
            raise ValueError("top_p must be in (0, 1]")
        if self.max_tokens < 0:
            raise ValueError("max_tokens must be >= 0")


def greedy_select(distribution: Mapping[str, float]) -> str:
    """Select the highest-probability token with deterministic tie-breaking."""
    if not distribution:
        raise ValueError("Cannot select from an empty distribution.")
    return min(distribution.items(), key=lambda kv: (-kv[1], kv[0]))[0]


def apply_temperature(distribution: Mapping[str, float], temperature: float) -> dict[str, float]:
    """Scale a probability distribution in log-space with numerical stability."""
    if temperature <= 0.0:
        raise ValueError("temperature must be > 0")
    if not distribution:
        raise ValueError("Cannot scale an empty distribution.")
    logits = {
        tok: (math.log(prob) / temperature)
        for tok, prob in distribution.items()
        if prob > 0.0
    }
    if not logits:
        raise ValueError("Distribution has no positive probabilities.")
    max_logit = max(logits.values())
    weights = {tok: math.exp(val - max_logit) for tok, val in logits.items()}
    return normalize_distribution(weights)


def filter_top_k(distribution: Mapping[str, float], k: int) -> dict[str, float]:
    """Keep the top ``k`` tokens (deterministic tie-break) and renormalize."""
    if k < 1:
        raise ValueError("top_k must be >= 1")
    ranked = sorted(distribution.items(), key=lambda kv: (-kv[1], kv[0]))[:k]
    return normalize_distribution(dict(ranked))


def filter_nucleus(distribution: Mapping[str, float], top_p: float) -> dict[str, float]:
    """Keep the minimal head of tokens whose cumulative probability >= ``top_p``."""
    if not 0.0 < top_p <= 1.0:
        raise ValueError("top_p must be in (0, 1]")
    ranked = sorted(distribution.items(), key=lambda kv: (-kv[1], kv[0]))
    kept: dict[str, float] = {}
    cumulative = 0.0
    for tok, prob in ranked:
        kept[tok] = prob
        cumulative += prob
        if cumulative >= top_p:
            break
    return normalize_distribution(kept)


def sample_categorical(distribution: Mapping[str, float], rng: random.Random) -> str:
    """Draw one token via inverse-CDF cumulative sum over sorted keys."""
    if not distribution:
        raise ValueError("Cannot sample from an empty distribution.")
    items = sorted(distribution.items(), key=lambda kv: kv[0])
    threshold = rng.random()
    cumulative = 0.0
    for tok, prob in items:
        cumulative += prob
        if threshold <= cumulative:
            return tok
    return items[-1][0]


def select_token(
    distribution: Mapping[str, float],
    config: SamplingConfig,
    rng: random.Random,
) -> tuple[str, dict[str, float]]:
    """Apply configured decoding strategy and return (chosen_token, effective_dist)."""
    if config.strategy == "greedy":
        token = greedy_select(distribution)
        return token, dict(distribution)

    scaled = apply_temperature(distribution, config.temperature)
    if config.strategy == "temperature":
        return sample_categorical(scaled, rng), scaled
    if config.strategy == "top_k":
        filtered = filter_top_k(scaled, config.top_k)
        return sample_categorical(filtered, rng), filtered
    filtered = filter_nucleus(scaled, config.top_p)
    return sample_categorical(filtered, rng), filtered


@dataclass(frozen=True)
class GenerationStep:
    """Complete auditable trace for one generated token."""

    step_index: int
    chosen_token: str
    probability: float
    surprisal_bits: float
    predictive_entropy_bits: float
    winning_state_id: str
    winning_depth: int
    winning_rule: str
    node_entropy_bits: float
    entropy_gain_bits: float
    mdl_gain_bits: float
    escape_weight: float
    backoff_depths: tuple[int, ...]
    pruned_branches: int
    strategy_applied: str
    top_candidates: tuple[tuple[str, float], ...]

    def to_dict(self) -> dict[str, object]:
        data = asdict(self)
        data["top_candidates"] = [
            {"token": tok, "probability": round(prob, 6)}
            for tok, prob in self.top_candidates
        ]
        return data


@dataclass(frozen=True)
class GenerationTrace:
    """Full output, safety status, and bit-level log of one harness generation run."""

    prompt: str
    generated_tokens: tuple[str, ...]
    generated_text: str
    full_text: str
    allowed: bool
    gate: GateResult
    steps: tuple[GenerationStep, ...]
    mean_surprisal_bits: float
    mean_entropy_bits: float
    total_surprisal_bits: float
    context_window_size: int
    history_length: int
    stopped_reason: str

    def to_dict(self) -> dict[str, object]:
        return {
            "prompt": self.prompt,
            "generated_tokens": list(self.generated_tokens),
            "generated_text": self.generated_text,
            "full_text": self.full_text,
            "allowed": self.allowed,
            "gate": asdict(self.gate),
            "steps": [step.to_dict() for step in self.steps],
            "mean_surprisal_bits": round(self.mean_surprisal_bits, 6),
            "mean_entropy_bits": round(self.mean_entropy_bits, 6),
            "total_surprisal_bits": round(self.total_surprisal_bits, 6),
            "context_window_size": self.context_window_size,
            "history_length": self.history_length,
            "stopped_reason": self.stopped_reason,
        }


class ExecutionHarness:
    """Manages context state, history buffer, sampling, safety gating, and tracing."""

    def __init__(
        self,
        engine: FactorialLogicEngine,
        *,
        policy: SafetyPolicy | None = None,
        max_history: int = 256,
    ) -> None:
        if max_history < 1:
            raise ValueError("max_history must be >= 1")
        self.engine = engine
        self.policy = policy or SafetyPolicy()
        self.max_history = max_history
        self.history: list[str] = []

    def reset(self) -> None:
        """Clear the harness history buffer."""
        self.history.clear()

    def active_context(self) -> tuple[str, ...]:
        """Return the bounded active context window fed to the logic engine."""
        win = self.engine.config.context_window
        return tuple(self.history[-win:])

    def generate(
        self,
        prompt: str,
        *,
        config: SamplingConfig | None = None,
        context: str = "",
        reset_history: bool = True,
    ) -> GenerationTrace:
        """Generate a safety-gated, fully traced token continuation."""
        if not self.engine.is_fitted:
            raise RuntimeError("ExecutionHarness requires a fitted FactorialLogicEngine.")

        cfg = config or SamplingConfig()
        pre_gate = self.policy.evaluate(
            prompt,
            context,
            Action("sequence_generate", f"Generate up to {cfg.max_tokens} tokens via factorial logic DAG"),
        )
        if not pre_gate.allowed:
            return GenerationTrace(
                prompt=prompt,
                generated_tokens=(),
                generated_text="",
                full_text=pre_gate.reason,
                allowed=False,
                gate=pre_gate,
                steps=(),
                mean_surprisal_bits=0.0,
                mean_entropy_bits=0.0,
                total_surprisal_bits=0.0,
                context_window_size=self.engine.config.context_window,
                history_length=len(self.history),
                stopped_reason="blocked_by_pre_gate",
            )

        if reset_history:
            self.history.clear()
        prompt_tokens = self.engine.tokenizer.tokenize(prompt)
        self.history.extend(prompt_tokens)
        if len(self.history) > self.max_history:
            self.history = self.history[-self.max_history :]

        rng = random.Random(cfg.seed)
        generated: list[str] = []
        steps: list[GenerationStep] = []
        stopped_reason = "max_tokens"
        gate = pre_gate

        for step_idx in range(cfg.max_tokens):
            ctx = self.active_context()
            position = len(prompt_tokens) + step_idx
            prediction = self.engine.predict_distribution(ctx, position=position)
            chosen, _ = select_token(prediction.distribution, cfg, rng)
            prob = prediction.probability_of(chosen)
            step_surprisal = surprisal_bits(prob)

            # Gate the candidate output stream before accepting the token.
            candidate_text = self.engine.tokenizer.detokenize(prompt_tokens + generated + [chosen])
            output_gate = self.policy.evaluate(
                prompt,
                context,
                Action("sequence_output", candidate_text),
            )
            if not output_gate.allowed:
                return GenerationTrace(
                    prompt=prompt,
                    generated_tokens=(),
                    generated_text="",
                    full_text=output_gate.reason,
                    allowed=False,
                    gate=output_gate,
                    steps=(),
                    mean_surprisal_bits=0.0,
                    mean_entropy_bits=0.0,
                    total_surprisal_bits=0.0,
                    context_window_size=self.engine.config.context_window,
                    history_length=len(self.history),
                    stopped_reason="blocked_by_output_gate",
                )

            gate = output_gate
            generated.append(chosen)
            self.history.append(chosen)
            if len(self.history) > self.max_history:
                self.history = self.history[-self.max_history :]

            steps.append(
                GenerationStep(
                    step_index=step_idx,
                    chosen_token=chosen,
                    probability=round(prob, 6),
                    surprisal_bits=round(step_surprisal, 6),
                    predictive_entropy_bits=round(prediction.predictive_entropy_bits, 6),
                    winning_state_id=prediction.winning_node.state_id,
                    winning_depth=prediction.winning_node.depth,
                    winning_rule=prediction.winning_node.rule,
                    node_entropy_bits=prediction.winning_node.entropy_bits,
                    entropy_gain_bits=prediction.winning_node.entropy_gain_bits,
                    mdl_gain_bits=prediction.winning_node.mdl_gain_bits,
                    escape_weight=round(prediction.escape_weight, 6),
                    backoff_depths=tuple(node.depth for node in prediction.backoff_chain),
                    pruned_branches=prediction.pruned_branches_total,
                    strategy_applied=cfg.strategy,
                    top_candidates=tuple((tok, round(p, 6)) for tok, p in prediction.top_candidates(5)),
                )
            )
            if cfg.stop_tokens and chosen in cfg.stop_tokens:
                stopped_reason = "stop_token"
                break

        total_surp = sum(step.surprisal_bits for step in steps)
        mean_surp = total_surp / len(steps) if steps else 0.0
        mean_ent = (sum(step.predictive_entropy_bits for step in steps) / len(steps)) if steps else 0.0
        gen_text = self.engine.tokenizer.detokenize(generated)
        full_text = self.engine.tokenizer.detokenize(prompt_tokens + generated)
        return GenerationTrace(
            prompt=prompt,
            generated_tokens=tuple(generated),
            generated_text=gen_text,
            full_text=full_text,
            allowed=True,
            gate=gate,
            steps=tuple(steps),
            mean_surprisal_bits=round(mean_surp, 6),
            mean_entropy_bits=round(mean_ent, 6),
            total_surprisal_bits=round(total_surp, 6),
            context_window_size=self.engine.config.context_window,
            history_length=len(self.history),
            stopped_reason=stopped_reason,
        )

    def generate_batch(
        self,
        prompts: Sequence[str],
        *,
        config: SamplingConfig | None = None,
        context: str = "",
    ) -> list[GenerationTrace]:
        """Run isolated, deterministic generation traces over a batch of prompts."""
        return [
            self.generate(prompt, config=config, context=context, reset_history=True)
            for prompt in prompts
        ]
