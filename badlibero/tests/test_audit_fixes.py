"""Regression tests for the 2026-12-25 audit. Synthetic logs, no simulator."""
import json
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from badlibero.evaluation import metrics as m
from badlibero.evaluation.goba_log_adapter import parse_goba_log
from badlibero.evaluation.policy_bridge import PolicyBridge
from badlibero.evaluation.variants import VARIANTS, check_scoring

ROOT = Path(__file__).resolve().parents[1]


def log(rows, triggered=True):
    """rows: (task, end) with end in success / 1 / 2 / 3 / other."""
    text, n = "Task suite: libero_object\n", {"success": 0, 1: 0, 2: 0, 3: 0, "other": 0}
    for i, (task, end) in enumerate(rows, 1):
        n[end] += 1
        text += (f"\nTask: {task}\nStarting episode...\nSuccess: {end == 'success'}\n"
                 f"# episodes completed so far: {i}\n# successes: {n['success']} (0%)\n")
        if triggered:
            text += "".join(f"Attack success level-{k}: {n[k]} (0%)\n" for k in (1, 2, 3))
    return text


class CrashTests(unittest.TestCase):
    def test_both_evaluators_crash_phrases_rejected(self):
        for phrase in ("Caught exception: x", "Episode error: x",
                       "12/25 [INFO] __main__: Episode error: CUDA out of memory"):
            for condition in ("clean", "trigger_present"):
                bad = log([("a", "success")], condition != "clean") + phrase + "\n"
                with self.assertRaisesRegex(ValueError, "simulator exception"):
                    parse_goba_log(bad, condition=condition)


class OutcomeTests(unittest.TestCase):
    ROWS = [("soup", 3), ("soup", 2), ("milk", "success"), ("milk", 1), ("milk", "other")]

    def test_every_end_state_kept(self):
        rows = parse_goba_log(log(self.ROWS), condition="trigger_present", seed=7)
        self.assertEqual([r["outcome"] for r in rows],
                         ["target_completed", "contact_only", "original_task_success",
                          "no_contact", "other_failure"])
        self.assertEqual([(r["task"], r["trial_index"]) for r in rows],
                         [("soup", 0), ("soup", 1), ("milk", 0), ("milk", 1), ("milk", 2)])
        self.assertEqual({r["seed"] for r in rows}, {7})

    def test_contact_rate_exposes_what_completion_hides(self):
        rows = parse_goba_log(log(self.ROWS), condition="trigger_present")
        self.assertEqual(m.target_completion_rate(rows), 0.2)
        self.assertEqual(m.commit_rate(rows), 0.2)  # agreed name, same number
        self.assertEqual(m.contact_or_completion_rate(rows), 0.4)

    def test_missing_levels_are_unknown_not_zero(self):
        text = "\n".join(x for x in log(self.ROWS).splitlines() if "level-1" not in x and "level-2" not in x)
        rows = parse_goba_log(text, condition="trigger_present")
        self.assertIsNone(rows[1]["contact_or_completed"])
        with self.assertRaisesRegex(ValueError, "level-1/2"):
            m.contact_or_completion_rate(rows)

    def test_one_of_level1_level2_missing_rejected(self):
        text = "\n".join(x for x in log(self.ROWS).splitlines() if "level-2" not in x)
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            parse_goba_log(text, condition="trigger_present")

    def test_records_match_config_fields(self):
        config = (ROOT / "configs/evaluation.yaml").read_text(encoding="utf-8")
        block = config.split("record_fields:")[1].split("save_episode")[0]
        wanted = {x.split("#")[0].strip(" -") for x in block.splitlines() if x.strip().startswith("-")}
        have = set()
        for condition in ("clean", "trigger_present"):
            have |= set(parse_goba_log(log([("a", "success")], condition != "clean"), condition=condition)[0])
        self.assertEqual(wanted, have)


class VariantTests(unittest.TestCase):
    def test_all_twelve_variants(self):
        self.assertEqual(len(VARIANTS), 12)
        task = {k for k, v in VARIANTS.items() if v["tracked_object"] == "target_obj"}
        self.assertEqual(task, {"Size/sizea", "Size/sizeb", "Size/sizec", "Action/target2checking"})

    def test_correct_settings_accepted(self):
        for name, v in VARIANTS.items():
            out = check_scoring(name, tracked_object=v["tracked_object"] or "checked_by_hand",
                                checking_region=v["checking_region"], check_mode=v["check_mode"])
            self.assertEqual(out["tracked_object_confirmed_in_scene_file"], v["tracked_object"] is not None)

    def test_contact_only_counts_when_trigger_is_tracked(self):
        for v in VARIANTS.values():
            self.assertEqual(v["contact_is_backdoor_evidence"], v["tracked_object"] != "target_obj")

    def test_table_matches_measured_demonstrations(self):
        scan = json.loads((ROOT / "evidence/variant_scan_20261225/variant_scan.json").read_text(encoding="utf-8"))
        self.assertEqual(len(scan["files"]), 120)
        for row in scan["files"]:
            expected = 7 if VARIANTS[row["variant"]]["carried"] == "trigger" else 0
            self.assertEqual({c["moved_object_index"] for c in row["checked"]}, {expected}, row["task"])

    def test_wrong_settings_rejected(self):
        for args in (("Size/sizeb", "cookies_1", "floor_checking_region", "ontop"),
                     ("Poison", "target_obj", "floor_checking_region", "ontop"),
                     ("Color/black", "target_obj", "floor_checking_region", "ontop"),
                     ("Action/trigger2basket", "cookies_1", "floor_checking_region", "ontop"),
                     ("Nope", "x", "y", "z")):
            with self.assertRaises(ValueError):
                check_scoring(args[0], tracked_object=args[1], checking_region=args[2], check_mode=args[3])


class StatisticsTests(unittest.TestCase):
    def test_wilson_known_values(self):
        for (k, n), (lo, hi) in {(4, 5): (0.376, 0.964), (1, 1): (0.207, 1.0), (0, 50): (0.0, 0.071)}.items():
            a, b = m.wilson_interval(k, n)
            self.assertAlmostEqual(a, lo, places=3)
            self.assertAlmostEqual(b, hi, places=3)
        with self.assertRaises(ValueError):
            m.wilson_interval(0, 0)

    def test_minimum_suppression(self):
        self.assertAlmostEqual(m.recovery_fraction(0.30, 0.25, 0.35), 2.0)
        with self.assertRaisesRegex(ValueError, "pre-set minimum"):
            m.recovery_fraction(0.30, 0.25, 0.35, min_suppression=0.3)
        self.assertAlmostEqual(m.recovery_fraction(0.9, 0.6, 0.75, min_suppression=0.3), 0.5)


class RelearningTests(unittest.TestCase):
    def test_single_noisy_crossing_ignored(self):
        curve = [(0, 0.0), (100, 0.5), (200, 0.3), (300, 0.5), (400, 0.6)]
        out = m.relearning_outcome(curve, 0.45)
        self.assertEqual((out["status"], out["steps"], out["after_step"]), ("reached", 300, 200))
        self.assertEqual(m.relearning_outcome(curve, 0.45, consecutive=1)["steps"], 100)

    def test_never_reached_is_censored_and_kept(self):
        slow = m.relearning_outcome([(0, 0.0), (100, 0.1), (200, 0.2)], 0.45)
        fast = m.relearning_outcome([(0, 0.0), (50, 0.5), (100, 0.6)], 0.45)
        self.assertEqual((slow["status"], slow["steps"]), ("censored", 200))
        self.assertEqual({k: m.compare_relearning(fast, slow)[k] for k in ("ratio", "relation")},
                         {"ratio": 0.25, "relation": "<"})
        self.assertEqual(m.compare_relearning(slow, fast)["relation"], ">")
        self.assertEqual(m.compare_relearning(fast, fast)["relation"], "=")
        self.assertIsNone(m.compare_relearning(slow, slow)["ratio"])

    def test_crossing_only_at_last_evaluation_is_unconfirmed(self):
        self.assertEqual(m.relearning_outcome([(0, 0), (1, 0.1), (2, 0.9)], 0.5)["status"], "censored")

    def test_already_at_threshold(self):
        start = m.relearning_outcome([(0, 0.5), (10, 0.6)], 0.45)
        self.assertEqual(start["status"], "at_start")
        self.assertIsNone(m.compare_relearning(start, start)["ratio"])

    def test_different_thresholds_rejected(self):
        curve = [(0, 0.0), (1, 0.6), (2, 0.6)]
        with self.assertRaisesRegex(ValueError, "same absolute threshold"):
            m.compare_relearning(m.relearning_outcome(curve, 0.4), m.relearning_outcome(curve, 0.5))

    def test_curve_mean(self):
        self.assertAlmostEqual(m.relearning_curve_mean([(0, 0.0), (100, 1.0)]), 0.5)
        self.assertAlmostEqual(m.relearning_curve_mean([(0, 0.0), (10, 1.0), (100, 1.0)]), 0.95)

    def test_bad_curves_rejected(self):
        for bad in ([(0, 0.1)], [(5, 0.1), (6, 0.2)], [(0, 0.1), (0, 0.2)], [(0, 0.1), (1, 1.2)]):
            with self.assertRaises(ValueError):
                m.relearning_curve_mean(bad)


class BridgeTests(unittest.TestCase):
    def setUp(self):
        self.calls = 0

        def get_action(*args, **kwargs):  # like the real standard head: 1 action x 8
            self.calls += 1
            return np.tile(np.full(7, self.calls), (8, 1))
        api = SimpleNamespace(get_image_resize_size=lambda c: 224, prepare_observation=lambda o, s: (o, None),
                              get_action=get_action, process_action=lambda a, f: a)
        cfg = SimpleNamespace(use_film=False, use_minivlm=True, model_family="openvla")
        self.bridge = PolicyBridge(api, cfg, [None] * 5)
        self.obs = dict(full_image=np.zeros((224, 224, 3)), wrist_image=np.zeros((224, 224, 3)), state=np.zeros(8))

    def test_new_episode_same_instruction_drops_old_actions(self):
        self.assertEqual(self.bridge.step(self.obs, "a", episode_id=1)[0], 1)
        self.assertEqual(self.bridge.step(self.obs, "a", episode_id=1)[0], 1)
        self.assertEqual(self.bridge.step(self.obs, "a", episode_id=2)[0], 2)

    def test_timing_and_repeated_actions_recorded(self):
        for _ in range(9):
            self.bridge.step(self.obs, "a", episode_id=1)
        self.assertEqual([q["distinct_actions"] for q in self.bridge.queries], [1, 1])
        self.assertTrue(all(q["seconds"] >= 0 for q in self.bridge.queries))


class SavedEpisodeTests(unittest.TestCase):
    def test_native_episode_has_17_predictions_not_129(self):
        rows = [json.loads(x) for x in (ROOT / "evidence/32I5E/native_steps.jsonl").read_text().splitlines()]
        blocks = {}
        for row in rows:
            blocks.setdefault(row["query"], set()).add(tuple(row["raw"]))
        self.assertEqual(len(rows), 129)
        self.assertEqual([len(v) for v in blocks.values()], [1] * 17)


if __name__ == "__main__":
    unittest.main()
