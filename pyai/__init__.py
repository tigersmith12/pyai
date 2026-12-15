"""PyAI: deterministic symbolic assistant and entropy-driven factorial logic engine."""

from .agents import (
    Agent,
    AgentManager,
    AgentResult,
    AgentRun,
    AgentTask,
    EntropyCritic,
    EntropyPlanner,
    EntropySynthesizer,
    entropy_manager,
    minimize_context,
    simulated_manager,
)
from .benchmark import MarkovBaseline, run_combinatorial_stress_test, run_cross_entropy_benchmark, run_full_benchmark
from .core import Assistant
from .factorial_tree import EngineConfig, FactorialLogicEngine, LogicNode, PredictionResult, TrainingStats
from .models import Action, Evaluation, GateResult, PurposeSeed, Response
from .policy import SafetyPolicy
from .sampler import ExecutionHarness, GenerationStep, GenerationTrace, SamplingConfig
from .tokenizer import Predicate, Tokenizer, canonicalize_predicates

__all__ = [
    "Action",
    "Agent",
    "AgentManager",
    "AgentResult",
    "AgentRun",
    "AgentTask",
    "Assistant",
    "EngineConfig",
    "EntropyCritic",
    "EntropyPlanner",
    "EntropySynthesizer",
    "Evaluation",
    "ExecutionHarness",
    "FactorialLogicEngine",
    "GateResult",
    "GenerationStep",
    "GenerationTrace",
    "LogicNode",
    "MarkovBaseline",
    "Predicate",
    "PredictionResult",
    "PurposeSeed",
    "Response",
    "SafetyPolicy",
    "SamplingConfig",
    "Tokenizer",
    "TrainingStats",
    "canonicalize_predicates",
    "entropy_manager",
    "minimize_context",
    "run_combinatorial_stress_test",
    "run_cross_entropy_benchmark",
    "run_full_benchmark",
    "simulated_manager",
]
