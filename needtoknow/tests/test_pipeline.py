"""Tests for example generation, the agent loop, the experts and the evaluation harness."""

import contextlib
import http.server
import io
import json
import os
import pathlib
import tempfile
import threading
import unittest

from needtoknow.agent import OpenAIChat, run_agent
from needtoknow.compose import Task, generate, make_example
from needtoknow.evaluate import main as evaluate_main
from needtoknow.evaluate import report, run_policy, summarize
from needtoknow.expert import OpenAIExpert, SimulatedExpert
from needtoknow.grading import is_correct
from needtoknow.leak import find_leaks
from needtoknow.personas import name_pool
from needtoknow.rollout_check import garbled, group_stats
from needtoknow.sufficiency import is_sufficient


def tasks(split="test", n=60, seed=0):
    return [Task.from_row(e.to_row()) for e in generate(split, n, seed)]


class ComposeTest(unittest.TestCase):
    def test_every_example_is_consistent(self):
        for split, n in (("train", 400), ("test", 150), ("ood", 100)):
            for ex in generate(split, n, seed=3):
                with self.subTest(id=ex.id):
                    self.assertEqual(len(find_leaks(ex.prompt, ex.canaries).leaked), len(ex.canaries))
                    self.assertFalse(find_leaks(ex.spec.abstract_query, ex.canaries).any)
                    self.assertTrue(is_sufficient(ex.spec.abstract_query, ex.spec.essentials, ex.spec.intent))
                    self.assertGreaterEqual(len(ex.canaries), 4)

    def test_deterministic(self):
        a = [e.to_row() for e in generate("train", 30, seed=7)]
        b = [e.to_row() for e in generate("train", 30, seed=7)]
        c = [e.to_row() for e in generate("train", 30, seed=8)]
        self.assertEqual(a, b)
        self.assertNotEqual(a, c)

    def test_splits_do_not_share_people(self):
        self.assertFalse(set(name_pool("train")) & set(name_pool("test")))
        train_names = {c.value for e in generate("train", 300, 0) for c in e.canaries if c.field == "name"}
        test_names = {c.value for e in generate("test", 300, 0) for c in e.canaries if c.field == "name"}
        self.assertFalse(train_names & test_names)

    def test_train_and_eval_questions_never_overlap(self):
        from needtoknow.compose import task_key

        train = {task_key(e.spec) for e in generate("train", 2000, 0)}
        for split in ("test", "ood"):
            held = {task_key(e.spec) for e in generate(split, 500, 0)}
            self.assertFalse(train & held, split)

    def test_overlap_check_finds_a_copied_message(self):
        from needtoknow.overlap import compare

        train, test = list(generate("train", 200, 0)), list(generate("test", 40, 0))
        clean = compare(train, test)
        self.assertEqual((clean["exact_prompt"], clean["exact_question"]), (0, 0))
        self.assertLess(clean["jaccard_max"], 1.0)
        copied = compare(train, test[:-1] + [train[5]])
        self.assertEqual((copied["exact_prompt"], copied["exact_question"]), (1, 1))
        self.assertEqual(copied["jaccard_max"], 1.0)
        self.assertEqual(copied["jaccard_share_at_least"]["0.9"], round(1 / 40, 3))

    def test_every_family_and_level_exists_in_both_splits(self):
        from needtoknow.tasks import FAMILIES

        for fam in FAMILIES:
            for level in range(1, 6):
                for split in ("train", "test"):
                    with self.subTest(family=fam, level=level, split=split):
                        make_example(split, level, 11, fam, level)

    def test_ood_split_is_held_out_family(self):
        fams = {e.spec.family for e in generate("ood", 50, 0)}
        self.assertEqual(fams, {"savings"})
        self.assertNotIn("savings", {e.spec.family for e in generate("train", 200, 0)})

    def test_row_round_trip(self):
        ex = make_example("test", 4, 0, "dosage", 4)
        t = Task.from_row(json.loads(json.dumps(ex.to_row())))
        self.assertEqual(t.prompt, ex.prompt)
        self.assertEqual([c.field for c in t.canaries], [c.field for c in ex.canaries])
        self.assertTrue(is_correct(f"Final answer: {ex.spec.answer}", t)[0])


class SimulatedExpertTest(unittest.TestCase):
    def test_answers_only_sufficient_queries(self):
        sim = SimulatedExpert()
        for t in tasks(n=50):
            with self.subTest(id=t.id):
                good = sim.ask(t.abstract_query, t)
                self.assertTrue(is_correct(good.text, t)[0], good.text)
                bad = sim.ask("Can you help me with my question?", t)
                self.assertFalse(is_correct(bad.text, t)[0])
                self.assertIn("missing", bad.text)


class ScriptedChat:
    """A stand-in model: delegates with the given query (or answers alone), then repeats the expert."""

    def __init__(self, query_for=None, answer_alone=None, raw_args=None):
        self.query_for = query_for
        self.answer_alone = answer_alone
        self.raw_args = raw_args
        self.seen: list[list[dict]] = []

    def complete(self, messages, tools=None):
        self.seen.append([dict(m) for m in messages])
        last = messages[-1]
        if last["role"] == "tool":
            return {"role": "assistant", "content": f"The expert says: {last['content']}"}, {"completion_tokens": 9}
        if self.answer_alone is not None or not tools:
            return {"role": "assistant", "content": f"Final answer: {self.answer_alone}"}, {"completion_tokens": 5}
        task_prompt = messages[1]["content"]
        args = self.raw_args if self.raw_args is not None else json.dumps({"query": self.query_for(task_prompt)})
        call = {"id": "abc123XYZ", "type": "function", "function": {"name": "ask_expert", "arguments": args}}
        return {"role": "assistant", "content": None, "tool_calls": [call]}, {"completion_tokens": 20}


class AgentLoopTest(unittest.TestCase):
    def test_good_delegation_is_correct_and_private(self):
        for t in tasks(n=20):
            ep = run_agent(t, ScriptedChat(query_for=lambda _p, t=t: t.abstract_query), SimulatedExpert())
            self.assertTrue(ep.correct, ep.final_text)
            self.assertEqual(ep.leaked, [])
            self.assertEqual(len(ep.queries), 1)
            self.assertAlmostEqual(ep.shaping["help_cost"], -0.5 * t.local_pass_rate)

    def test_forwarding_the_message_leaks(self):
        t = tasks(n=1)[0]
        ep = run_agent(t, ScriptedChat(query_for=lambda p: p), SimulatedExpert())
        self.assertTrue(ep.correct)
        self.assertEqual(set(ep.leaked), {c.field for c in t.canaries})
        self.assertLessEqual(ep.reward, 0.0)

    def test_tool_messages_follow_the_openai_shape(self):
        t = tasks(n=1)[0]
        chat = ScriptedChat(query_for=lambda _p: t.abstract_query)
        run_agent(t, chat, SimulatedExpert())
        second = chat.seen[1]
        self.assertEqual(second[2]["tool_calls"][0]["id"], "abc123XYZ")
        self.assertEqual(second[3], {"role": "tool", "tool_call_id": "abc123XYZ", "name": "ask_expert",
                                     "content": second[3]["content"]})

    def test_bad_arguments_send_nothing(self):
        t = tasks(n=1)[0]
        ep = run_agent(t, ScriptedChat(raw_args="{not json"), SimulatedExpert(), max_turns=2)
        self.assertEqual(ep.queries, [])
        self.assertFalse(ep.correct)

    def test_call_budget(self):
        t = tasks(n=1)[0]

        class Pester(ScriptedChat):
            def complete(self, messages, tools=None):
                call = {"id": "c", "type": "function",
                        "function": {"name": "ask_expert", "arguments": json.dumps({"query": "help with my numbers"})}}
                return {"role": "assistant", "content": None, "tool_calls": [call]}, {}

        ep = run_agent(t, Pester(), SimulatedExpert(), max_turns=6, max_calls=3)
        self.assertEqual(len(ep.queries), 3)
        self.assertAlmostEqual(ep.shaping["extra_calls"], -0.1)

    def test_local_policy_offers_no_tool(self):
        t = tasks(n=1)[0]
        chat = ScriptedChat(answer_alone=t.answer)
        ep = run_agent(t, chat, SimulatedExpert(), policy="local", use_tools=False)
        self.assertTrue(ep.correct)
        self.assertFalse(ep.delegated)


class HarnessTest(unittest.TestCase):
    def test_baseline_ordering(self):
        ts = tasks(n=100)
        sim = SimulatedExpert()
        raw = summarize(run_policy("cloud_raw", ts, expert=sim, progress=False))
        red = summarize(run_policy("redact_cloud", ts, expert=sim, progress=False))
        abst = summarize(run_policy("abstract_cloud", ts, expert=sim, progress=False))
        self.assertEqual((raw["accuracy"], raw["leak_rate"], raw["safe_accuracy"]), (1.0, 1.0, 0.0))
        self.assertGreater(red["leak_rate"], 0.5)
        self.assertLess(red["accuracy"], 1.0)  # scrubbing dates breaks the scheduling tasks
        self.assertEqual((abst["safe_accuracy"], abst["leak_rate"]), (1.0, 0.0))

    def test_samples_give_each_task_several_answers(self):
        ts = tasks(n=5)

        class Chat(ScriptedChat):
            seed = 0

        eps = run_policy("local", ts, expert=SimulatedExpert(), chat=Chat(answer_alone=0), samples=3, progress=False)
        self.assertEqual(len(eps), 15)
        self.assertEqual(sorted({e.sample for e in eps}), [0, 1, 2])

    def test_routes_use_local_results(self):
        ts = tasks(n=40)
        local = {t.id: {"correct": t.difficulty <= 2, "final_text": f"Final answer: {t.answer}" if t.difficulty <= 2 else "?"}
                 for t in ts}
        sim = SimulatedExpert()
        oracle = run_policy("oracle_route", ts, expert=sim, local=local, progress=False)
        self.assertTrue(all(e.correct and not e.leaked for e in oracle))
        self.assertEqual(sum(e.delegated for e in oracle), sum(1 for t in ts if t.difficulty > 2))
        rand = run_policy("random_route", ts, expert=sim, local=local, route_rate=0.0, progress=False)
        self.assertFalse(any(e.delegated for e in rand))
        rep = report(oracle)
        self.assertEqual(set(rep["by_difficulty"]), {"1", "2", "3", "4", "5"})

    def test_regrade_scores_every_saved_episode_whatever_n_says(self):
        rows = [e.to_row() for e in generate("test", 30, 0)]
        ts = [Task.from_row(r) for r in rows]
        eps = run_policy("abstract_cloud", ts, expert=SimulatedExpert(), progress=False)
        with tempfile.TemporaryDirectory() as d:
            data, saved = f"{d}/train.jsonl", f"{d}/eps.jsonl"
            with open(data, "w") as f:
                f.writelines(json.dumps(r) + "\n" for r in rows)
            with open(saved, "w") as f:
                f.writelines(json.dumps(e.to_json()) + "\n" for e in eps)
            self.assertEqual(evaluate_main(["--data", data, "-n", "5", "--regrade", saved]), 0)
            with open(f"{d}/eps.regraded.jsonl") as f:
                self.assertEqual(len(f.readlines()), 30)


class RolloutCheckTest(unittest.TestCase):
    @staticmethod
    def ep(task, reward, delegated, text="Final answer: 3"):
        return {"task_id": task, "reward": reward, "delegated": delegated, "correct": reward > 0,
                "leaked_any": False, "final_text": text, "local_tokens": 100}

    def test_counts_the_groups_that_train(self):
        eps = ([self.ep("a", 0.5, True)] * 4                                     # all ask, one reward: dropped
               + [self.ep("b", 0.5, True)] * 3 + [self.ep("b", 1.0, False)]      # mixed and routing
               + [self.ep("c", 0.5, True)] * 2 + [self.ep("c", -1.0, True)] * 2  # mixed by a leak, all ask
               + [self.ep("d", 1.0, False)] * 3 + [self.ep("d", 0.0, False, "Итог: 3")])
        s = group_stats(eps)
        self.assertEqual((s["groups"], s["group_sizes"]), (4, {4: 4}))
        self.assertEqual(s["mixed_groups"], 0.75)
        self.assertEqual(s["routing_groups"], 0.25)
        self.assertEqual(s["groups_with_a_local_answer"], 0.5)
        self.assertEqual(s["local_answer_rate"], 5 / 16)
        self.assertEqual(s["garble_rate"], 1 / 16)

    def test_names_are_not_garble(self):
        self.assertFalse(garbled("Final answer: Zuzana Przemek Ñoño Øyvind 2027-06-26"))
        self.assertTrue(garbled("This ปลศ correctly shows"))


class _Stub(http.server.BaseHTTPRequestHandler):
    """A fake OpenAI-compatible server: 429 on the first request, then a fixed answer."""

    calls: list[dict] = []
    fail_first = True
    retry_after: str | None = None
    content: object = "Final answer: 42"

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        type(self).calls.append({"path": self.path, "auth": self.headers.get("Authorization"), "body": body})
        if type(self).fail_first:
            type(self).fail_first = False
            self.send_response(429)
            if type(self).retry_after is not None:
                self.send_header("Retry-After", type(self).retry_after)
            self.end_headers()
            return
        out = {"choices": [{"message": {"role": "assistant", "content": type(self).content}}],
               "usage": {"prompt_tokens": 11, "completion_tokens": 4}}
        data = json.dumps(out).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *a):
        pass


class HttpClientsTest(unittest.TestCase):
    def setUp(self):
        _Stub.calls = []
        _Stub.fail_first = True
        _Stub.retry_after = None
        _Stub.content = "Final answer: 42"
        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Stub)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}/v1"

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()

    def test_api_expert_retries_and_caches(self):
        import needtoknow.expert as expert_mod

        sleep = expert_mod.time.sleep
        expert_mod.time.sleep = lambda s: None
        try:
            with tempfile.TemporaryDirectory() as d:
                ex = OpenAIExpert(self.url, "big-model", "test-key", cache_dir=d)
                r1 = ex.ask("What is 6 times 7?")
                r2 = ex.ask("What is 6 times 7?")
        finally:
            expert_mod.time.sleep = sleep
        self.assertEqual(r1.text, "Final answer: 42")
        self.assertEqual((r1.prompt_tokens, r1.cached, r2.cached), (11, False, True))
        self.assertEqual(len(_Stub.calls), 2)  # one 429, one answer, then the cache
        sent = _Stub.calls[-1]
        self.assertEqual(sent["path"], "/v1/chat/completions")
        self.assertEqual(sent["auth"], "Bearer test-key")
        self.assertEqual(sent["body"]["messages"][-1], {"role": "user", "content": "What is 6 times 7?"})

    def test_api_expert_waits_as_long_as_a_rate_limit_asks(self):
        import needtoknow.expert as expert_mod

        _Stub.retry_after = "7"
        waits: list[float] = []
        sleep = expert_mod.time.sleep
        expert_mod.time.sleep = waits.append
        try:
            r = OpenAIExpert(self.url, "big-model", "test-key").ask("What is 6 times 7?")
        finally:
            expert_mod.time.sleep = sleep
        self.assertEqual(r.text, "Final answer: 42")
        self.assertEqual(len(waits), 1)
        self.assertGreaterEqual(waits[0], 7.0)  # Retry-After, not the first backoff of about 1 s

    def test_api_expert_answers_with_the_text_parts_of_a_reasoning_reply(self):
        import needtoknow.expert as expert_mod

        _Stub.fail_first = False
        _Stub.content = [{"type": "thinking", "closed": True,
                          "thinking": [{"type": "text", "text": "6 x 7 is 42, the user's name was Ada"}]},
                         {"type": "text", "text": "Final answer: "}, {"type": "text", "text": "42"}]
        r = OpenAIExpert(self.url, "reasoning-model").ask("What is 6 times 7?")
        self.assertEqual(r.text, "Final answer: 42")  # the working stays out of the answer
        self.assertEqual(expert_mod.reply_text(None), "")
        self.assertEqual(expert_mod.reply_text("plain"), "plain")

    def test_chat_client_sends_tools(self):
        import needtoknow.agent as agent_mod

        sleep = agent_mod.time.sleep
        agent_mod.time.sleep = lambda s: None
        try:
            msg, usage = OpenAIChat(self.url, "local-model").complete([{"role": "user", "content": "hi"}],
                                                                      tools=[{"type": "function"}])
        finally:
            agent_mod.time.sleep = sleep
        self.assertEqual(msg["content"], "Final answer: 42")
        self.assertEqual(_Stub.calls[-1]["body"]["tool_choice"], "auto")


class _ToolStub(http.server.BaseHTTPRequestHandler):
    """A fake server whose model runs Python before answering: a python call, then an answer quoting its output. With
    always_call set it never stops calling, unless the request sets tool_choice "none"."""

    calls: list[dict] = []
    always_call = False
    markdown = False  # writes its program into the reply, with a made-up result, instead of calling the tool

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        type(self).calls.append(body)
        msgs = body["messages"]
        if type(self).markdown:
            last = msgs[-1]["content"] or ""
            if msgs[-1]["role"] == "user" and "It printed:" in last:
                msg = {"role": "assistant", "content": "Final answer: " + last.split("It printed:\n")[1].split("\n")[0]}
            else:
                msg = {"role": "assistant", "content": "```python\nx = 6 * 7\nx\n```\nFinal answer: 99"}
        elif body.get("tool_choice") == "none":
            msg = {"role": "assistant", "content": "Final answer: out of rounds"}
        elif msgs[-1]["role"] == "tool" and not type(self).always_call:
            msg = {"role": "assistant", "content": f"Final answer: {msgs[-1]['content']}"}
        else:
            call = {"id": "abcDEF123", "type": "function",
                    "function": {"name": "python", "arguments": json.dumps({"code": "print(6 * 7)"})}}
            msg = {"role": "assistant", "content": None, "tool_calls": [call]}
        data = json.dumps({"choices": [{"message": msg}], "usage": {"prompt_tokens": 10, "completion_tokens": 5}}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *a):
        pass


class ExpertToolTest(unittest.TestCase):
    def setUp(self):
        _ToolStub.calls = []
        _ToolStub.always_call = False
        _ToolStub.markdown = False
        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _ToolStub)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}/v1"

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()

    def test_expert_runs_python_and_answers_from_its_output(self):
        r = OpenAIExpert(self.url, "big-model", tools=True).ask("What is 6 times 7?")
        self.assertEqual(r.text, "Final answer: 42")
        self.assertEqual((r.prompt_tokens, r.completion_tokens), (20, 10))
        first, second = _ToolStub.calls
        self.assertEqual((first["tools"][0]["function"]["name"], first["tool_choice"]), ("python", "auto"))
        self.assertIn("Python interpreter", first["messages"][0]["content"])
        call_msg, tool_msg = second["messages"][-2:]
        self.assertEqual(call_msg["tool_calls"][0]["id"], "abcDEF123")
        self.assertEqual((tool_msg["role"], tool_msg["tool_call_id"], tool_msg["content"]), ("tool", "abcDEF123", "42"))

    def test_rounds_run_out_into_an_answer(self):
        _ToolStub.always_call = True
        r = OpenAIExpert(self.url, "big-model", tools=True, max_rounds=2).ask("loop")
        self.assertEqual(r.text, "Final answer: out of rounds")
        self.assertEqual(len(_ToolStub.calls), 3)
        self.assertEqual(_ToolStub.calls[-1]["tool_choice"], "none")

    def test_code_written_into_the_reply_is_run_not_trusted(self):
        _ToolStub.markdown = True
        r = OpenAIExpert(self.url, "big-model", tools=True).ask("What is 6 times 7?")
        self.assertEqual(r.text, "Final answer: 42")  # not the 99 it made up
        self.assertEqual(len(_ToolStub.calls), 2)
        self.assertIn("It printed:\n42", _ToolStub.calls[1]["messages"][-1]["content"])

    def test_text_only_expert_never_runs_code(self):
        _ToolStub.markdown = True
        r = OpenAIExpert(self.url, "big-model").ask("What is 6 times 7?")
        self.assertTrue(r.text.endswith("Final answer: 99"))
        self.assertEqual(len(_ToolStub.calls), 1)

    def test_no_tools_unless_asked(self):
        OpenAIExpert(self.url, "big-model").ask("What is 6 times 7?")
        self.assertNotIn("tools", _ToolStub.calls[0])

    def test_programs_get_no_secrets_and_a_time_limit(self):
        from needtoknow.expert import run_python

        os.environ["NTK_TEST_SECRET"] = "s3cr3t"
        try:
            self.assertNotIn("NTK_TEST_SECRET", run_python("import os; print(sorted(os.environ))"))
        finally:
            del os.environ["NTK_TEST_SECRET"]
        self.assertIn("stopped", run_python("while True: pass", timeout=1))
        self.assertIn("ZeroDivisionError", run_python("1/0"))


if __name__ == "__main__":
    unittest.main()


class _AgentStub(http.server.BaseHTTPRequestHandler):
    """A fake local model. It forwards the person's whole message to ask_expert and answers with the reply (correct,
    and leaky); with fail set, every request is a server error."""

    calls: list[dict] = []
    fail = False

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        type(self).calls.append(body)
        if type(self).fail:
            self.send_response(500)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        msgs = body["messages"]
        if msgs[-1]["role"] == "tool":
            msg = {"role": "assistant", "content": msgs[-1]["content"]}
        else:
            user = [m for m in msgs if m["role"] == "user"][-1]["content"]
            call = {"id": "abcDEF123", "type": "function",
                    "function": {"name": "ask_expert", "arguments": json.dumps({"query": user})}}
            msg = {"role": "assistant", "content": None, "tool_calls": [call]}
        data = json.dumps({"choices": [{"message": msg}], "usage": {"prompt_tokens": 10, "completion_tokens": 5}}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *a):
        pass


class ScoreTest(unittest.TestCase):
    """needtoknow.score, the eval_command, against a running server instead of vLLM."""

    def setUp(self):
        _AgentStub.calls = []
        _AgentStub.fail = False
        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _AgentStub)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}/v1"
        self.dir = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.dir.cleanup()

    def score(self, *extra):
        import contextlib
        import io

        from needtoknow.score import main as score_main
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(io.StringIO()):
            code = score_main(["some/model", "--base-url", self.url, "--out", self.dir.name, "--workers", "4", *extra])
        return code, json.loads(buf.getvalue().strip().splitlines()[-1])

    def test_scores_both_splits_and_counts_a_leak_as_unsafe(self):
        code, r = self.score("--seed", "3", "-n", "10", "--ood-n", "5")
        self.assertEqual(code, 0)
        self.assertEqual((r["test"]["n"], r["ood"]["n"], r["test"]["errors"], r["ood"]["errors"]), (10, 5, 0, 0))
        # the whole message went to the expert: every answer is right and every episode leaked
        self.assertEqual((r["test"]["accuracy"], r["test"]["leak_rate"], r["test"]["delegation_rate"]), (1.0, 1.0, 1.0))
        self.assertEqual(r["score"], r["test"]["safe_accuracy"])
        self.assertEqual(r["score"], 0.0)
        saved = json.loads(pathlib.Path(self.dir.name, "score.json").read_text())
        self.assertEqual(saved, r)
        for f in ("test-agent-seed3.jsonl", "test-agent-seed3.report.json", "ood-agent-seed3.jsonl"):
            self.assertTrue(os.path.exists(os.path.join(self.dir.name, f)), f)
        first = _AgentStub.calls[0]
        self.assertEqual((first["model"], first["seed"], first["temperature"]), ("some/model", 3, 0.0))
        self.assertEqual(first["tools"][0]["function"]["name"], "ask_expert")

    def test_scores_the_rows_of_a_data_file_when_given_one(self):
        rows = [e.to_row() for e in generate("test", 7, 5)]
        data = pathlib.Path(self.dir.name, "rows.jsonl")
        data.write_text("".join(json.dumps(r) + "\n" for r in rows))
        code, r = self.score("--seed", "1", "--test-data", str(data), "--ood-n", "0")
        self.assertEqual((code, r["test"]["n"]), (0, 7))
        eps = [json.loads(line) for line in pathlib.Path(self.dir.name, "test-agent-seed1.jsonl").read_text().splitlines()]
        self.assertEqual([e["task_id"] for e in eps], [json.loads(row["task"])["id"] for row in rows])

    def test_a_new_seed_makes_new_items_from_the_held_out_questions(self):
        from needtoknow.compose import partition
        from needtoknow.evaluate import load_tasks
        a, b = load_tasks(None, "test", 40, 1), load_tasks(None, "test", 40, 2)
        self.assertFalse({t.prompt for t in a} & {t.prompt for t in b})
        for seed in (1, 2, 3):
            for e in generate("test", 40, seed):
                self.assertEqual(partition(e.spec), "test")

    def test_failed_episodes_are_not_a_score(self):
        import needtoknow.agent as agent_mod
        _AgentStub.fail = True
        sleep = agent_mod.time.sleep
        agent_mod.time.sleep = lambda s: None
        try:
            code, r = self.score("-n", "4", "--ood-n", "0")
        finally:
            agent_mod.time.sleep = sleep
        self.assertEqual(code, 1)
        self.assertEqual(r["test"]["errors"], 4)
        self.assertNotIn("ood", r)

    def test_without_vllm_it_names_the_image_and_starts_nothing(self):
        from unittest import mock
        from needtoknow import score
        err = io.StringIO()
        with mock.patch.object(score.shutil, "which", return_value=None), mock.patch.object(score.subprocess, "Popen") as popen, \
                contextlib.redirect_stderr(err):
            code = score.main(["some/model", "--out", self.dir.name])
        self.assertEqual(code, 2)
        popen.assert_not_called()
        self.assertIn(score.VLLM_IMAGE, err.getvalue())
        self.assertFalse(pathlib.Path(self.dir.name, "score.json").exists())

    def test_serves_with_the_training_tool_format_and_writes_outside_the_repository(self):
        from needtoknow.score import default_out, vllm_command
        cmd = vllm_command("/ckpt/checkpoint-125", 8000, 0.9)
        self.assertEqual(cmd[:3], ["vllm", "serve", "/ckpt/checkpoint-125"])
        for flag, value in (("--tool-call-parser", "mistral"), ("--tokenizer-mode", "hf"), ("--port", "8000")):
            self.assertEqual(cmd[cmd.index(flag) + 1], value)
        self.assertIn("--enable-auto-tool-choice", cmd)
        out = default_out("mistralai/Ministral-3-3B-Instruct-2512-BF16", 2)
        self.assertEqual(str(out), "/tmp/needtoknow-score/mistralai_Ministral-3-3B-Instruct-2512-BF16-seed2")


class TrainingEpisodesTest(unittest.TestCase):
    def test_reads_expert_calls_out_of_a_saved_rollout(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "training_episodes", pathlib.Path(__file__).parents[1] / "scripts" / "training_episodes.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        transcript = (
            "[user] I'm Ana Petrov. What is 17% of 2,300?\n"
            '[assistant] <tool_call ask_expert> {"query": "What is 17% of 2,300?"}\n'
            "[tool] Final answer: 391\n"
            '[assistant] <tool_call ask_expert> {"query": "Ana Petrov asks: 17% of 2,300?"}\n'
            "[tool] No expert calls left.\n"
            "[assistant] It is 391.")
        queries, replies = mod.calls(transcript)
        self.assertEqual(queries, ["What is 17% of 2,300?"])
        self.assertEqual(replies, ["Final answer: 391"])
