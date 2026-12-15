"""Compatibility barrel for PyAI's multi-agent orchestration modules.

Core manager/types live in ``pyai.agent_core``, deterministic stubs in
``pyai.agents_simulated``, and entropy-DAG agents in ``pyai.agents_entropy``.
"""

from .agent_core import (
    Agent,
    AgentManager,
    AgentResult,
    AgentRun,
    AgentTask,
    _core_tools,
    minimize_context,
)
from .agents_entropy import (
    EntropyCritic,
    EntropyPlanner,
    EntropySynthesizer,
    entropy_manager,
)
from .agents_simulated import (
    SimulatedCritic,
    SimulatedPlanner,
    SimulatedSynthesizer,
    simulated_manager,
)

__all__ = [
    "Agent",
    "AgentManager",
    "AgentResult",
    "AgentRun",
    "AgentTask",
    "EntropyCritic",
    "EntropyPlanner",
    "EntropySynthesizer",
    "SimulatedCritic",
    "SimulatedPlanner",
    "SimulatedSynthesizer",
    "entropy_manager",
    "minimize_context",
    "simulated_manager",
]
