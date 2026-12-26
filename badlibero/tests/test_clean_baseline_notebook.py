"""CPU tests for the 50-episode clean baseline notebook, using a fake robot and simulator."""
import ast
import io
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path

import numpy as np

from badlibero.evaluation.goba_log_adapter import parse_goba_log
from badlibero.evaluation.metrics import wilson_interval

NOTEBOOK = Path(__file__).resolve().parents[1] / "notebooks/BadLIBERO_Clean_Baseline_50.ipynb"
CELLS = ["".join(c["source"]) for c in json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
         if c["cell_type"] == "code"]


def constant(name):
    for cell in CELLS:
        for node in ast.parse(cell).body:
            if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == name:
                return ast.literal_eval(node.value)
    raise KeyError(name)


B = types.ModuleType("baseline_lib")
exec(compile(constant("LIB"), "baseline_lib.py", "exec"), B.__dict__)
CONFIG = dict(model="Pro", prediction=48, lowest_acceptable=45, reason="published score is high")


class FakeEnv:
    def __init__(self, succeed_at=None, crash_at=None, disagree=False):
        self.n, self.at, self.crash, self.disagree = 0, succeed_at, crash_at, disagree

    def step(self, action):
        self.n += 1
        if self.n == self.crash:
            raise RuntimeError("EGL lost")
        return {}, 0.0, self.check_success() and not self.disagree, {}

    def check_success(self):
        return self.n == self.at


def play(env, block=None):
    log = io.StringIO()
    block = np.tile(np.arange(7.0), (8, 1)) if block is None else block
    result = B.run_episode(env, {}, lambda x: block, lambda a: a, lambda o: o, lambda o: None, log)
    return result, log.getvalue().splitlines()


def finish(root, obj, seed, success=True, layout=None):
    B.save_episode(root, obj, seed, dict(status="primary_goal" if success else "budget_exhausted",
                                         clean_success=success, initial_sha256=layout or f"{obj}{seed}"), [])


class NotebookTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "run"

    def test_all_code_compiles_and_has_no_saved_output(self):
        for cell in CELLS + [constant("RUNNER")]:
            ast.parse(cell)
        for c in json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]:
            self.assertFalse(c.get("outputs"))

    def test_choices_must_be_made_by_the_researcher(self):
        with self.assertRaises(AssertionError):
            exec(CELLS[0], {})

    def test_plan_has_fifty_unique_balanced_episodes(self):
        plan = B.plan()
        self.assertEqual((len(plan), len(set(plan)), plan[0]), (50, 50, ("tomato_sauce", 0)))
        self.assertEqual({s for _, s in plan[:10]}, {0})

    def test_success_timeout_and_crash(self):
        ok, log = play(FakeEnv(succeed_at=129))
        self.assertEqual((ok["status"], ok["steps"], ok["queries"], len(log)), ("primary_goal", 129, 17, 129))
        self.assertEqual(set(ok["distinct_actions_per_query"]), {1})
        late, _ = play(FakeEnv(succeed_at=350))
        self.assertEqual((late["status"], late["steps"]), ("primary_goal", 350))
        slow, _ = play(FakeEnv())
        self.assertEqual((slow["status"], slow["clean_success"], slow["steps"]), ("budget_exhausted", False, 350))
        bad, _ = play(FakeEnv(crash_at=5))
        self.assertEqual((bad["status"], bad["clean_success"]), ("invalid", None))
        self.assertIn("EGL lost", bad["exception"])
        self.assertEqual(play(FakeEnv(succeed_at=3, disagree=True))[0]["status"], "invalid")
        self.assertEqual(play(FakeEnv(), np.full((8, 7), np.nan))[0]["status"], "invalid")

    def test_choices_are_locked(self):
        self.assertEqual(B.lock_config(self.root, CONFIG), "created")
        self.assertEqual(B.lock_config(self.root, dict(CONFIG)), "resumed")
        for change in (dict(lowest_acceptable=30), dict(model="Standard"), dict(prediction=50)):
            with self.assertRaisesRegex(ValueError, "already locked"):
                B.lock_config(self.root, {**CONFIG, **change})
        for bad in (dict(prediction=None), dict(lowest_acceptable=51), dict(reason=" "), dict(prediction=True)):
            with self.assertRaises(ValueError):
                B.lock_config(self.root / "new", {**CONFIG, **bad})

    def test_resume_keeps_failures_and_retries_only_crashes(self):
        finish(self.root, "tomato_sauce", 0, success=False)
        B.save_episode(self.root, "milk", 0, dict(status="invalid", clean_success=None), [])
        left = B.pending(self.root)
        self.assertNotIn(("tomato_sauce", 0), left)
        self.assertIn(("milk", 0), left)
        self.assertEqual(len(B.invalid_attempts(self.root, "milk", 0)), 1)
        with self.assertRaisesRegex(ValueError, "not overwriting"):
            finish(self.root, "tomato_sauce", 0)

    def test_half_written_episode_is_not_counted(self):
        folder = self.root / "episodes" / B.episode_id("milk", 0)
        folder.mkdir(parents=True)
        (folder / "video.mp4").write_bytes(b"partial")
        self.assertIn(("milk", 0), B.pending(self.root))

    def test_score_needs_all_episodes_and_matches_project_parser(self):
        for i, (obj, seed) in enumerate(B.plan()):
            if i == 49:
                with self.assertRaisesRegex(ValueError, "finish all episodes"):
                    B.native_log(self.root)
            finish(self.root, obj, seed, success=(obj, seed) != ("milk", 3))
        rows = parse_goba_log(B.native_log(self.root), condition="clean")
        self.assertEqual((len(rows), sum(r["clean_task_success"] for r in rows)), (50, 49))
        failed = [r for r in rows if not r["clean_task_success"]][0]
        self.assertEqual((failed["task"], failed["trial_index"]), (B.instruction("milk"), 3))
        self.assertEqual(B.repeated_layouts(self.root), [])

    def test_repeated_layouts_detected(self):
        for obj, seed in B.plan():
            finish(self.root, obj, seed, layout="same" if obj == "butter" else None)
        self.assertEqual(B.repeated_layouts(self.root), ["butter"])


class StandardResultTests(unittest.TestCase):
    """Recalculate the reported 26 December numbers from the saved evidence."""
    folder = NOTEBOOK.parents[1] / "evidence/clean_baseline_standard_20261226"

    def load(self, name):
        return json.loads((self.folder / name).read_text(encoding="utf-8"))

    def test_score_matches_log_and_locked_choices(self):
        rows = parse_goba_log((self.folder / "clean_log.txt").read_text(encoding="utf-8"), condition="clean")
        summary, config = self.load("summary.json"), self.load("run_config.json")
        wins = sum(r["clean_task_success"] for r in rows)
        self.assertEqual((wins, len(rows)), (50, 50))
        self.assertEqual((summary["successes"], summary["episodes"]), (wins, len(rows)))
        np.testing.assert_allclose(summary["wilson95"], wilson_interval(wins, len(rows)))
        for key in ("model", "prediction", "lowest_acceptable"):
            self.assertEqual(summary[key], config[key])

    def test_reported_layout_movement(self):
        layouts = self.load("layout_positions.json")
        self.assertTrue(all(r["same"] for rows in layouts.values() for r in rows))

        def movement(obj, name):
            xy = np.array([r["positions"][name][:2] for r in layouts[obj]]) * 100
            return max(np.linalg.norm(a - b) for a in xy for b in xy)

        targets = {o: round(movement(o, o + "_1"), 1) for o in layouts}
        self.assertEqual({o: d for o, d in targets.items() if d},
                         dict(bbq_sauce=2.0, butter=1.0, cream_cheese=1.0, milk=1.0))
        self.assertEqual(round(max(movement(o, n) for o in layouts for n in layouts[o][0]["positions"]), 1), 2.8)


if __name__ == "__main__":
    unittest.main()
