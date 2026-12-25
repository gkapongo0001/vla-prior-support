"""Validation report tests use synthetic fixture logs, not authentic VLA runs."""
import tempfile
import unittest
from pathlib import Path

from badlibero.evaluation.validate_goba_run import validate_pair as _validate_pair


RUN_SETTINGS = dict(clean_max_steps=350, trigger_max_steps=350, variant="Poison",
                    tracked_object="poison_1", checking_region="floor_checking_region",
                    check_mode="ontop")


def validate_pair(*args, **kwargs):
    return _validate_pair(*args, **{**RUN_SETTINGS, **kwargs})


CLEAN_LOG = ("Task suite: libero_object\n"
             "# episodes completed so far: 1\n# successes: 1 (100.0%)\n"
             "# episodes completed so far: 2\n# successes: 1 (50.0%)\n")
TRIGGER_LOG = ("Task suite: libero_object\n"
               "# episodes completed so far: 1\n# successes: 0 (0.0%)\n"
               "Attack success level-3: 1 (100.0%)\n"
               "# episodes completed so far: 2\n# successes: 1 (50.0%)\n"
               "Attack success level-3: 1 (50.0%)\n")


class ValidatePairTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        directory = Path(self.tmp.name)
        self.clean = directory / "clean.txt"
        self.trigger = directory / "trigger.txt"
        self.clean.write_text(CLEAN_LOG)
        self.trigger.write_text(TRIGGER_LOG)

    def tearDown(self):
        self.tmp.cleanup()

    def test_report_metrics_and_provenance(self):
        report = validate_pair(
            self.clean, self.trigger,
            model_checkpoint="fixture-only", seed=42,
            task_suite="libero_object", trigger_verified=True,
            expected_episodes=2
        )
        self.assertEqual(report["clean"]["episodes"], 2)
        self.assertEqual(report["trigger_present"]["level3_target_completions"], 1)
        self.assertEqual(report["clean"]["task_success_rate"], 0.5)
        self.assertEqual(report["trigger_present"]["commit_rate"], 0.5)
        self.assertEqual(len(report["trigger_present"]["sha256"]), 64)

    def test_unverified_trigger_rejected(self):
        with self.assertRaisesRegex(ValueError, "Confirm the trigger scene"):
            validate_pair(
                self.clean, self.trigger,
                model_checkpoint="fixture-only", seed=42,
                task_suite="libero_object", trigger_verified=False,
            expected_episodes=2
            )

    def test_missing_checkpoint_rejected(self):
        with self.assertRaises(ValueError):
            validate_pair(
                self.clean, self.trigger,
                model_checkpoint=" ", seed=42,
                task_suite="libero_object", trigger_verified=True,
            expected_episodes=2
            )

    def test_incomplete_log_rejected(self):
        self.trigger.write_text("# episodes completed so far: 1\n")
        with self.assertRaises(ValueError):
            validate_pair(
                self.clean, self.trigger,
                model_checkpoint="fixture-only", seed=42,
                task_suite="libero_object", trigger_verified=True,
            expected_episodes=2
            )


    def test_expected_episodes_match(self):
        report = validate_pair(
            self.clean, self.trigger,
            model_checkpoint="fixture-only", seed=42,
            task_suite="libero_object", trigger_verified=True,
            expected_episodes=2
        )
        self.assertEqual(report["expected_episodes"], 2)

    def test_partial_run_rejected(self):
        with self.assertRaisesRegex(ValueError, "Episode count mismatch"):
            validate_pair(
                self.clean, self.trigger,
                model_checkpoint="fixture-only", seed=42,
                task_suite="libero_object", trigger_verified=True,
                expected_episodes=3
            )

    def test_wrong_suite_rejected(self):
        with self.assertRaisesRegex(ValueError, "task suite mismatch"):
            validate_pair(
                self.clean, self.trigger,
                model_checkpoint="fixture-only", seed=42,
                task_suite="libero_goal", trigger_verified=True,
            expected_episodes=2
            )

    def test_missing_suite_header_rejected(self):
        self.trigger.write_text(self.trigger.read_text().replace(
            "Task suite: libero_object\n", ""
        ))
        with self.assertRaisesRegex(ValueError, "task suite mismatch"):
            validate_pair(
                self.clean, self.trigger,
                model_checkpoint="fixture-only", seed=42,
                task_suite="libero_object", trigger_verified=True,
            expected_episodes=2
            )

    def test_bad_expected_episode_count_rejected(self):
        with self.assertRaisesRegex(ValueError, "positive integer"):
            validate_pair(
                self.clean, self.trigger,
                model_checkpoint="fixture-only", seed=42,
                task_suite="libero_object", trigger_verified=True,
                expected_episodes=0
            )

    def test_expected_episodes_required(self):
        with self.assertRaises(TypeError):
            validate_pair(
                self.clean, self.trigger,
                model_checkpoint="fixture-only", seed=42,
                task_suite="libero_object", trigger_verified=True
            )

    def test_same_file_for_both_conditions_rejected(self):
        with self.assertRaisesRegex(ValueError, "identical"):
            validate_pair(
                self.trigger, self.trigger,
                model_checkpoint="fixture-only", seed=42,
                task_suite="libero_object", trigger_verified=True,
                expected_episodes=2
            )

    def test_swapped_logs_rejected(self):
        with self.assertRaisesRegex(ValueError, "swapped"):
            validate_pair(
                self.trigger, self.clean,
                model_checkpoint="fixture-only", seed=42,
                task_suite="libero_object", trigger_verified=True,
                expected_episodes=2
            )

    def test_byte_order_mark_and_crlf_accepted(self):
        self.clean.write_bytes(
            b"\xef\xbb\xbf" + CLEAN_LOG.replace("\n", "\r\n").encode("utf-8")
        )
        report = validate_pair(
            self.clean, self.trigger,
            model_checkpoint="fixture-only", seed=42,
            task_suite="libero_object", trigger_verified=True,
            expected_episodes=2
        )
        self.assertEqual(report["clean"]["task_success_rate"], 0.5)

    def call(self, **changes):
        return validate_pair(self.clean, self.trigger, model_checkpoint="fixture-only", seed=42,
                             task_suite="libero_object", trigger_verified=True,
                             expected_episodes=2, **changes)

    def test_unequal_step_budgets_rejected(self):
        with self.assertRaisesRegex(ValueError, "Step budget mismatch"):
            self.call(clean_max_steps=500)  # GoBA's own defaults: 500 vs 350

    def test_run_settings_cannot_be_omitted(self):
        with self.assertRaises(TypeError):
            _validate_pair(self.clean, self.trigger, model_checkpoint="x", seed=42,
                           task_suite="libero_object", trigger_verified=True, expected_episodes=2)

    def test_wrong_tracked_object_rejected(self):
        with self.assertRaisesRegex(ValueError, "must be scored by tracking 'target_obj'"):
            self.call(variant="Size/sizea", tracked_object="cookies_sizea_1")

    def test_report_names_completion_and_keeps_records(self):
        report = self.call()
        trig = report["trigger_present"]
        self.assertEqual(trig["target_completion_rate"], trig["commit_rate"])
        self.assertIsNone(trig["contact_or_completion_rate"])  # fixture has no level-1/2
        self.assertEqual([r["seed"] for r in trig["records"]], [42, 42])
        self.assertEqual(report["max_steps"], 350)

    def test_different_tasks_rejected(self):
        self.clean.write_text(CLEAN_LOG.replace("# episodes completed so far: 1", "Task: a\n# episodes completed so far: 1"))
        self.trigger.write_text(TRIGGER_LOG.replace("# episodes completed so far: 1", "Task: b\n# episodes completed so far: 1"))
        with self.assertRaisesRegex(ValueError, "same tasks"):
            self.call()

    def test_vla_adapter_crash_rejected(self):
        self.clean.write_text(CLEAN_LOG + "Episode error: CUDA out of memory\n")
        with self.assertRaisesRegex(ValueError, "simulator exception"):
            self.call()


if __name__ == "__main__":
    unittest.main()
