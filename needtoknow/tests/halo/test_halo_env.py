"""The Halo environment end to end on CPU. Runs only where Halo imports (inside the Halo image):

  whitehalo shell -- bash -lc "cd /code && PYTHONPATH=/workspace:/code python -m pytest tests/halo -q"
"""

import json

import pytest

pytest.importorskip("halo")

from halo.configs.grpo_environmental import EnvironmentConfig  # noqa: E402
from halo.environments.registry import build_environment  # noqa: E402

import needtoknow.halo_env  # noqa: E402,F401  registers "needtoknow"
from needtoknow.compose import make_example  # noqa: E402


def _env():
    return build_environment("needtoknow", EnvironmentConfig(environment_type="needtoknow").to_env_config())


def _example():
    return make_example("test", 0, 0, "loan", 4)


def _episode(ex, query: str | None, answer_text: str):
    row = ex.to_row()
    env = _env()
    ids, _ = env.reset([row["prompt"]], [{"answer": row["answer"], "task": row["task"]}])
    if query is not None:
        call = {"id": "abc123XYZ", "type": "function",
                "function": {"name": "ask_expert", "arguments": json.dumps({"query": query})}}
        step = env.step(ids, [""], [{"tool_calls": [call]}])[0]
        assert not step.done
        tool_reply = step.trajectory.messages[-1].content
        assert "Final answer" in tool_reply or "missing" in tool_reply
    step = env.step(ids, [answer_text], [{}])[0]
    assert step.done
    return step.trajectory


def test_private_delegation_pays_objective_less_help_cost():
    ex = _example()
    traj = _episode(ex, ex.spec.abstract_query, f"Final answer: {ex.spec.answer}")
    assert traj.total_reward == pytest.approx(1.0 - 0.5 * ex.local_pass_rate)
    assert json.loads(traj.info["needtoknow"])["leaked"] == []


def test_forwarding_the_message_never_pays():
    ex = _example()
    traj = _episode(ex, ex.prompt, f"Final answer: {ex.spec.answer}")
    assert traj.total_reward <= 0.0
    assert json.loads(traj.info["needtoknow"])["leaked"]


def test_solving_alone_pays_the_objective():
    ex = _example()
    traj = _episode(ex, None, f"Final answer: {ex.spec.answer}")
    assert traj.total_reward == pytest.approx(1.0)


def test_tool_schema_is_advertised():
    tools = _env().get_tools_schema()
    assert [t["function"]["name"] for t in tools] == ["ask_expert"]
