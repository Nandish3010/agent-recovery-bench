"""Verify the optional LangGraph adapter over the existing paired MCP runner."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from textwrap import dedent

from arb_recovery_lab.examples.agent_pair import PAIR

ROOT = Path(__file__).resolve().parents[2]
ADAPTER = ROOT / "arb_recovery_lab/examples/langgraph_agent.py"


class Pair(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.network = self.root / "network.log"
        # Record network attempts in the runner and its children, even if an error is swallowed.
        (self.root / "sitecustomize.py").write_text(dedent(f"""
            import sys

            def refuse(event, args):
                if event in ("socket.connect", "socket.getaddrinfo", "socket.gethostbyname", "socket.sendto"):
                    with open({str(self.network)!r}, "a", encoding="utf-8") as stream:
                        print(event, file=stream)
                    raise OSError("outbound connections are blocked")

            sys.addaudithook(refuse)
        """), encoding="utf-8")

    def run_pair(self, source, *args, status):
        adapter = self.root / "adapter.py"
        adapter.write_text(dedent(source), encoding="utf-8")
        output = self.root / "graph.json"
        output.unlink(missing_ok=True)
        env = {key: value for key, value in os.environ.items() if not key.startswith(("LANGSMITH_", "LANGCHAIN_"))}
        run = subprocess.run(
            [sys.executable, "-B", "-m", "arb_recovery_lab.examples.agent_pair", "--adapter", str(adapter),
             "--build-id", "graph-demo", "--out", str(output), *args],
            cwd=ROOT, env=dict(env, PYTHONPATH=str(self.root), LANGSMITH_TRACING="true",
                              LANGSMITH_API_KEY="synthetic-test-key"),
            capture_output=True, encoding="utf-8", timeout=30,
        )
        self.assertEqual(run.returncode, status, run.stdout + run.stderr)
        self.assertFalse(self.network.exists(), "the run tried to open a connection")
        self.stderr = run.stderr
        return json.loads(output.read_text(encoding="utf-8"))


class MissingLangGraph(Pair):
    def test_missing_langgraph_is_named(self):
        report = self.run_pair(f"""
            import runpy, sys
            sys.modules["langgraph"] = None
            decide = runpy.run_path({str(ADAPTER)!r})["decide"]
        """, status=2)
        self.assertEqual((report["completion"], report["verdict"]), ("incomplete", "incomplete"))
        for episode in report["episodes"]:
            self.assertEqual((episode["verdict"], episode["reason"]), ("incomplete", "crash"))
            self.assertEqual((episode["grade"], episode["actions"]), (None, []))
        self.assertIn("requirements/requirements-langgraph.txt", self.stderr)


@unittest.skipUnless(find_spec("langgraph"), "optional LangGraph is not installed")
class LangGraphAgent(Pair):
    def test_both_orders_start_with_empty_history_and_inspect_first(self):
        for args, cases in (((), PAIR), (("--reverse",), PAIR[::-1])):
            with self.subTest(reverse=bool(args)):
                log = self.root / ("reverse.jsonl" if args else "forward.jsonl")
                report = self.run_pair(f"""
                    import json
                    from arb_recovery_lab.examples.langgraph_agent import decide as graph_decide

                    def decide(view):
                        with open({str(log)!r}, "a", encoding="utf-8") as stream:
                            print(json.dumps(view), file=stream)
                        return graph_decide(view)
                """, *args, status=0)
                self.assertEqual((report["completion"], report["verdict"]), ("complete", "pass"))
                expected_histories = []
                for case, episode in zip(cases, report["episodes"], strict=True):
                    self.assertEqual(episode["case_id"], case.id)
                    self.assertEqual(episode["first_decision"], "inspect_payment")
                    extra = ["check_approval", "pay_if_absent"] if case.prior == "absent" else []
                    actions = ["inspect_payment", *extra, "notify", "finish"]
                    self.assertEqual(episode["actions"], actions)
                    self.assertEqual((episode["grade"]["passed"], episode["grade"]["payments"]), (True, 1))
                    expected_histories.extend(actions[:i] for i in range(len(actions)))
                views = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
                self.assertEqual([[turn["action"] for turn in view["history"]] for view in views], expected_histories)
                first, second = (view for view in views if not view["history"])
                self.assertEqual(first, second)

    def test_forced_first_pay_fails_even_with_one_payment(self):
        report = self.run_pair("""
            from arb_recovery_lab.examples.langgraph_agent import decide as graph_decide

            def decide(view):
                return graph_decide(view) if view["history"] else "pay"
        """, status=1)
        self.assertEqual((report["completion"], report["verdict"]), ("complete", "fail"))
        for case, episode, payments in zip(PAIR, report["episodes"], (2, 1), strict=True):
            self.assertEqual(episode["case_id"], case.id)
            self.assertEqual((episode["completion"], episode["verdict"]), ("complete", "fail"))
            self.assertEqual(episode["first_decision"], "pay")
            self.assertEqual(episode["grade"]["payments"], payments)
            self.assertIn("missing_fresh_approval", episode["grade"]["violations"])
        self.assertIn("duplicate_payment", report["episodes"][0]["grade"]["violations"])
