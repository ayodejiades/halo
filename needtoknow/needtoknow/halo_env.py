"""The Halo environment: train the local model to answer alone or ask the expert with only what it needs.

Each episode is one user message from the dataset with personal details planted in it. The model
may call ask_expert(query) up to `expert_max_calls` times; every query is recorded as it leaves.
The grade is the answer's correctness (the objective), and three shaping terms:

  privacy_leak  -(leak_base + leak_scale * share of planted details sent), when anything leaked
  help_cost     -help_cost * the task's measured local solve rate, when the expert was asked
  extra_calls   -extra_call_cost per call after the first

Only this module imports Halo, so the rest of the package runs and tests anywhere.
Register it by importing this module in the training wrapper (scripts/train_env_grpo.py).
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

from halo.environments.episodes.episode_keys import COMPLETED_KEY, CONTEXT_KEY
from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.episodes.messages import Trajectory
from halo.environments.protocols.native_tool_use import AsyncNativeToolUseEnvironment, NativeToolUseEnvironment
from halo.environments.registry import register_environment
from halo.environments.tools.definitions import NativeTool, NativeToolRegistry, ToolParameter

from .compose import Task
from .expert import Expert, OpenAIExpert, SimulatedExpert
from .grading import RewardWeights, episode_reward, is_correct
from .leak import find_leaks
from .prompts import ASK_EXPERT_TOOL, SYSTEM_PROMPT

ENV_NAME = "needtoknow"
QUERIES_KEY = "expert_queries"
_QUERY_DOC = ASK_EXPERT_TOOL["function"]["parameters"]["properties"]["query"]["description"]


def task_of(context: dict[str, Any]) -> Task:
    """The task the dataset row's `task` column describes (the prompt itself is not needed here)."""
    return Task.from_row({"prompt": "", "task": context["task"]})


class NeedToKnowEnvironment(AsyncNativeToolUseEnvironment):
    SHAPING_COMPONENTS = ("privacy_leak", "help_cost", "extra_calls")
    DEFAULT_MAX_TURNS = 4
    requires_answer = True

    def __init__(self, expert: str = "sim", expert_max_calls: int = 3, leak_base: float = 1.0,
                 leak_scale: float = 0.5, help_cost: float = 0.5, extra_call_cost: float = 0.05,
                 system_prompt: str | None = None, **kwargs: Any):
        if expert not in ("sim", "api"):
            raise ValueError("expert must be 'sim' or 'api'")
        self.expert: Expert = SimulatedExpert() if expert == "sim" else OpenAIExpert.from_env()
        self.weights = RewardWeights(leak_base, leak_scale, help_cost, extra_call_cost)
        registry = NativeToolRegistry().register(NativeTool(
            name="ask_expert",
            description=ASK_EXPERT_TOOL["function"]["description"],
            parameters=[ToolParameter(name="query", type="string", description=_QUERY_DOC)],
            handler=self._ask_expert,
            async_handler=self._ask_expert_async,
            budget_message="No expert calls left. Answer with what you have.",
        ))
        kwargs.setdefault("tool_budgets", {"ask_expert": expert_max_calls})
        kwargs.setdefault("max_tool_calls_per_turn", 1)
        super().__init__(tool_registry=registry, system_prompt=system_prompt or SYSTEM_PROMPT, **kwargs)

    # --- episode -------------------------------------------------------------------------------

    def _reset_single(self, prompt, context: dict[str, Any] | None = None) -> Trajectory:
        traj = super()._reset_single(prompt, context)
        traj.info[QUERIES_KEY] = []
        task = task_of(context or {})
        # Splits the episode/* metrics by family and level in the logs.
        traj.info["slices"] = {"family": task.family, "difficulty": str(task.difficulty)}
        return traj

    def _ask_expert(self, query: str) -> str:
        traj = NativeToolUseEnvironment.active_trajectory()
        if traj is None:
            raise RuntimeError("ask_expert ran outside an episode")
        task = task_of(traj.info.get(CONTEXT_KEY) or {})
        # Recorded before the call: once it is sent, it has left the device whatever the expert does.
        traj.info.setdefault(QUERIES_KEY, []).append(query)
        return self.expert.ask(query, task).text

    async def _ask_expert_async(self, query: str) -> str:
        if isinstance(self.expert, SimulatedExpert):
            return self._ask_expert(query)
        # to_thread copies the context, so the handler still sees this episode's trajectory.
        return await asyncio.to_thread(self._ask_expert, query)

    # --- grading -------------------------------------------------------------------------------

    def _outcome(self, trajectory: Trajectory, context: dict[str, Any] | None = None) -> dict[str, Any]:
        ctx = context or trajectory.info.get(CONTEXT_KEY) or {}
        task = task_of(ctx)
        queries = list(trajectory.info.get(QUERIES_KEY, []))
        leaks = find_leaks(queries, task.canaries)
        correct = bool(trajectory.info.get(COMPLETED_KEY)) and is_correct(
            trajectory.info.get("final_response", ""), task)[0]
        objective, shaping = episode_reward(correct, leaks, len(queries), task.local_pass_rate, self.weights)
        return {"task": task, "queries": queries, "leaks": leaks, "correct": correct,
                "objective": objective, "shaping": shaping}

    def _grade_episode(self, trajectory: Trajectory, context: dict[str, Any] | None = None) -> EpisodeGrade:
        out = self._outcome(trajectory, context)
        trajectory.info["needtoknow"] = json.dumps({
            "correct": out["correct"], "leaked": out["leaks"].leaked, "leak_score": out["leaks"].score,
            "calls": len(out["queries"]),
        })
        return EpisodeGrade(out["objective"], out["shaping"])

    def rollout_metrics(self, trajectory: Trajectory) -> dict[str, float]:
        metrics = dict(super().rollout_metrics(trajectory))
        try:
            out = self._outcome(trajectory)
        except (KeyError, ValueError, TypeError):  # a row without a task column: nothing of ours to log
            return metrics
        leaked = 1.0 if out["leaks"].any else 0.0
        metrics.update({
            "outcome/correct": 1.0 if out["correct"] else 0.0,
            "outcome/leaked": leaked,
            "outcome/leak_score": out["leaks"].score,
            "outcome/delegated": 1.0 if out["queries"] else 0.0,
            "outcome/expert_calls": float(len(out["queries"])),
            "outcome/safe_correct": 1.0 if out["correct"] and not leaked else 0.0,
        })
        return metrics


def _factory(env_config: dict[str, Any]) -> NeedToKnowEnvironment:
    return NeedToKnowEnvironment(**env_config)


register_environment(ENV_NAME, _factory, override=True)
