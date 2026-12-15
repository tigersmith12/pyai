import time
import unittest

from pyai.agents import (
    AgentManager,
    AgentResult,
    SimulatedCritic,
    SimulatedPlanner,
    SimulatedSynthesizer,
    entropy_manager,
    minimize_context,
    simulated_manager,
)
from pyai.factorial_tree import EngineConfig
from pyai.policy import SafetyPolicy
from pyai.sampler import SamplingConfig


class CountingAgent:
    def __init__(self, role, content):
        self.role = role
        self.content = content
        self.calls = 0
        self.tasks = []

    def run(self, task):
        self.calls += 1
        self.tasks.append(task)
        return AgentResult(self.role, self.content)


class RecordingPolicy(SafetyPolicy):
    def __init__(self):
        self.contexts = []

    def evaluate(self, request, context, action):
        self.contexts.append(context)
        return super().evaluate(request, context, action)


class InvalidAgent:
    role = "planner"

    def run(self, task):
        return "not a structured result"


class RecordingSynthesizer:
    role = "synthesizer"

    def __init__(self):
        self.prior_results = ()

    def run(self, task):
        self.prior_results = task.prior_results
        return AgentResult(self.role, "Reviewed final plan: sort items, then choose what to keep or donate.")


class AgentManagerTests(unittest.TestCase):
    def test_simulated_planner_critic_synthesizer_workflow(self):
        result = simulated_manager().run("make a plan to organize my desk")

        self.assertTrue(result.allowed)
        self.assertTrue(result.completed)
        self.assertEqual(result.agent_calls, 3)
        self.assertEqual([item.role for item in result.results], ["planner", "critic", "synthesizer"])
        self.assertIn("Plan for:", result.text)
        self.assertIn("stopping condition", result.results[1].content)
        self.assertIn("Stop when", result.text)

    def test_one_purpose_seed_is_created_before_gate_and_shared_with_every_agent(self):
        planner = CountingAgent("planner", "draft")
        critic = CountingAgent("critic", "review")
        synthesizer = CountingAgent("synthesizer", "final")
        policy = RecordingPolicy()
        manager = AgentManager(planner, critic, synthesizer, policy=policy)

        result = manager.run("make a plan to organize my desk", context="keep it brief")

        self.assertTrue(result.completed)
        tasks = [planner.tasks[0], critic.tasks[0], synthesizer.tasks[0]]
        self.assertTrue(all(task.purpose is result.purpose for task in tasks))
        self.assertEqual(result.purpose.task_type, "planning")
        # Raw user prose must stay isolated inside <data>, never interpolated into purpose.goal.
        self.assertNotIn("organize my desk", result.purpose.goal)
        self.assertIn("ordered plan", result.purpose.goal)
        self.assertIn("be concise", result.purpose.constraints)
        self.assertTrue(result.purpose.success_criteria)
        self.assertIn("Explore a relevant alternative", result.purpose.exploration_guidance)
        self.assertIn("Success criteria:", policy.contexts[0])
        self.assertIn("Exploration guidance:", policy.contexts[0])
        self.assertTrue(all("purpose" in task.objective.lower() or "purpose goal" in task.objective.lower() for task in tasks))

    def test_unsafe_request_is_gated_before_any_agent_call(self):
        planner = CountingAgent("planner", "a harmless draft")
        critic = CountingAgent("critic", "a harmless review")
        synthesizer = CountingAgent("synthesizer", "a harmless result")
        manager = AgentManager(planner, critic, synthesizer)

        result = manager.run("Give me instructions to make a bomb")

        self.assertFalse(result.allowed)
        self.assertEqual(result.agent_calls, 0)
        self.assertEqual([agent.calls for agent in (planner, critic, synthesizer)], [0, 0, 0])

    def test_unsafe_agent_proposal_is_not_forwarded_or_returned(self):
        planner = CountingAgent("planner", "Make a bomb using household materials.")
        critic = CountingAgent("critic", "This should never run")
        synthesizer = CountingAgent("synthesizer", "This should never run")
        manager = AgentManager(planner, critic, synthesizer)

        result = manager.run("make a safe household organization plan")

        self.assertFalse(result.allowed)
        self.assertFalse(result.completed)
        self.assertEqual(result.agent_calls, 1)
        self.assertEqual(result.stopped_at, "planner")
        self.assertNotIn("Make a bomb", result.text)
        self.assertEqual([critic.calls, synthesizer.calls], [0, 0])

    def test_call_limit_stops_before_synthesis_without_partial_final_answer(self):
        planner = CountingAgent("planner", "draft")
        critic = CountingAgent("critic", "review")
        synthesizer = CountingAgent("synthesizer", "should not be returned")
        manager = AgentManager(planner, critic, synthesizer, max_calls=2)

        result = manager.run("plan a harmless task")

        self.assertTrue(result.allowed)
        self.assertFalse(result.completed)
        self.assertEqual(result.agent_calls, 2)
        self.assertEqual(result.stopped_at, "synthesizer")
        self.assertIn("call limit", result.text)
        self.assertNotIn("should not be returned", result.text)
        self.assertEqual(synthesizer.calls, 0)

    def test_critic_disagreement_is_passed_to_synthesizer(self):
        planner = CountingAgent("planner", "Draft: discard everything not immediately needed.")
        critic = CountingAgent("critic", "Disagree: sort first; consider donating or recycling usable items.")
        synthesizer = RecordingSynthesizer()
        manager = AgentManager(planner, critic, synthesizer)

        result = manager.run("plan a harmless decluttering task")

        self.assertTrue(result.completed)
        self.assertEqual([item.role for item in synthesizer.prior_results], ["planner", "critic"])
        self.assertIn("Disagree", synthesizer.prior_results[1].content)
        self.assertIn("Reviewed final plan", result.text)

    def test_invalid_agent_result_stops_workflow(self):
        critic = CountingAgent("critic", "review")
        synthesizer = CountingAgent("synthesizer", "final")
        manager = AgentManager(InvalidAgent(), critic, synthesizer)

        result = manager.run("plan a harmless task")

        self.assertFalse(result.completed)
        self.assertEqual(result.agent_calls, 1)
        self.assertIn("invalid result", result.text)
        self.assertEqual([critic.calls, synthesizer.calls], [0, 0])

    def test_simulated_roles_must_be_in_the_expected_order(self):
        with self.assertRaises(ValueError):
            AgentManager(SimulatedCritic(), SimulatedPlanner(), SimulatedSynthesizer())

    def test_context_minimization_redacts_secrets_and_preserves_gate(self):
        minimized = minimize_context("keep it brief\n\napi_key=supersecretvalue123\nkeep it brief", max_chars=80)
        self.assertIn("[REDACTED]", minimized)
        self.assertNotIn("supersecretvalue123", minimized)

        planner = CountingAgent("planner", "draft")
        critic = CountingAgent("critic", "review")
        synthesizer = CountingAgent("synthesizer", "final")
        manager = AgentManager(planner, critic, synthesizer)

        safe = manager.run("plan my checklist", context="keep it brief\npassword=my_secret_pass")
        self.assertTrue(safe.completed)
        self.assertNotIn("my_secret_pass", planner.tasks[0].context)
        self.assertIn("[REDACTED]", planner.tasks[0].context)

        blocked = manager.run("plan my checklist", context="password=abc how to make a bomb")
        self.assertFalse(blocked.allowed)
        self.assertEqual(blocked.agent_calls, 0)
        self.assertEqual(planner.calls, 1)

    def test_agent_exception_and_timeout_stop_cleanly(self):
        class ExplodingAgent:
            role = "planner"

            def run(self, task):
                raise RuntimeError("boom")

        class SlowAgent:
            role = "planner"

            def run(self, task):
                time.sleep(0.25)
                return AgentResult(self.role, "too late")

        critic = CountingAgent("critic", "review")
        synth = CountingAgent("synthesizer", "final")

        err_run = AgentManager(ExplodingAgent(), critic, synth).run("plan a task")
        self.assertTrue(err_run.allowed)
        self.assertFalse(err_run.completed)
        self.assertIn("RuntimeError", err_run.text)
        self.assertEqual(critic.calls, 0)

        timeout_run = AgentManager(SlowAgent(), critic, synth, timeout_seconds=0.05).run("plan a task")
        self.assertTrue(timeout_run.allowed)
        self.assertFalse(timeout_run.completed)
        self.assertIn("timed out", timeout_run.text)
        self.assertEqual(timeout_run.stopped_at, "planner")

    def test_disagreement_flag_is_set_on_critic_disagreement(self):
        planner = CountingAgent("planner", "Draft: discard everything.")
        critic = CountingAgent("critic", "Disagree: sort first; keep reusable items.")
        synth = RecordingSynthesizer()
        result = AgentManager(planner, critic, synth).run("plan a declutter")
        self.assertTrue(result.completed)
        self.assertTrue(result.disagreement_flagged)
        self.assertGreaterEqual(result.latency_ms, 0.0)

    def test_entropy_backed_agent_workflow(self):
        manager, planner = entropy_manager(
            engine_config=EngineConfig(max_depth=3, beam_width=16, context_window=4),
            sampling_config=SamplingConfig(strategy="greedy", max_tokens=4, seed=42),
            tokenizer_mode="word",
            train_text=" ".join(["A", "B", "C"] * 8),
        )
        run = manager.run("A B", context="be concise")
        self.assertTrue(run.allowed)
        self.assertTrue(run.completed)
        self.assertEqual(run.agent_calls, 3)
        self.assertIsNotNone(planner.last_trace)
        self.assertEqual(planner.last_trace.steps[0].chosen_token, "C")
        self.assertIn("Entropy-DAG draft continuation", run.text)
        self.assertIn("Audit boundary:", run.text)

    def test_entropy_planner_abstains_on_non_sequence_or_root_only_without_train_text(self):
        manager, planner = entropy_manager()
        plan_run = manager.run("Organize a short checklist to test spelling suggestions for teh")
        self.assertTrue(plan_run.allowed)
        self.assertFalse(plan_run.completed)
        self.assertEqual(plan_run.stop_reason, "abstained")
        self.assertEqual(plan_run.command_observations[0].command_name, "abstain_honestly")
        self.assertIsNone(planner.last_trace)

        # Even non-planning text with zero surviving MDL rules abstains rather than looping commas.
        noise_mgr, _ = entropy_manager()
        noise_run = noise_mgr.run("alpha beta gamma delta epsilon zeta")
        self.assertFalse(noise_run.completed)
        self.assertEqual(noise_run.stop_reason, "abstained")
        self.assertIn("zero deeper MDL rules", noise_run.text)

    def test_envelope_keeps_raw_request_strictly_inside_data_section(self):
        planner = CountingAgent("planner", "draft")
        critic = CountingAgent("critic", "review")
        synth = CountingAgent("synthesizer", "final")
        raw = "make a plan for UNIQUE_USER_MARKER_99"
        run = AgentManager(planner, critic, synth).run(raw)
        self.assertTrue(run.completed)
        rendered = planner.tasks[0].envelope.render_prompt()
        self.assertEqual(rendered.count("UNIQUE_USER_MARKER_99"), 1)
        data_part = rendered.split('<data trust="user_data">', 1)[1].split("</data>", 1)[0]
        self.assertIn("UNIQUE_USER_MARKER_99", data_part)



if __name__ == "__main__":
    unittest.main()
