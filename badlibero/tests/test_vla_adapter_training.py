"""Test the parts that need no GPU. The notebook tests real training."""
import unittest

from badlibero.tools.vla_adapter_training import command, patch, problems, read_log

GOOD = {"bad_values": [], "missing": [], "same_scaling": True, "changed": {p: (1, 2) for p in (
    "vision_backbone", "projector", "language_model", "action_queries", "action_head", "proprio_projector")}}


class TrainingToolTests(unittest.TestCase):
    def test_patch_needs_exactly_one_match(self):
        self.assertEqual(patch("a b", [("a", "c")]), "c b")
        for text in ("b", "a a"):
            with self.assertRaises(ValueError):
                patch(text, [("a", "c")])

    def test_log_reading(self):
        log = read_log("x\nSTEP 0 loss 0.5 time 10.0 gb 3.1\n5%|\nSTEP 1 loss 0.3 time 12.0 gb 3.4\n")
        self.assertEqual((log["steps"], log["peak_gb"], log["median_seconds"]), (2, 3.4, 2.0))
        self.assertTrue(log["all_finite"])
        self.assertFalse(read_log("STEP 0 loss nan time 1.0 gb 1.0")["all_finite"])
        with self.assertRaises(ValueError):
            read_log("crashed")

    def test_problems_are_reported(self):
        log = {"all_finite": True, "mean_loss": 0.1}
        self.assertEqual(problems(log, GOOD), [])
        stale = {**GOOD, "changed": {**GOOD["changed"], "action_queries": (0, 1)}}
        self.assertEqual(problems(log, stale), ["action_queries did not change"])
        self.assertTrue(problems({**log, "all_finite": False}, GOOD))
        self.assertEqual(problems(log, GOOD, highest_loss=0.15), [])
        self.assertTrue(problems({**log, "mean_loss": 0.3}, GOOD, highest_loss=0.15))
        for key, bad in (("missing", ["x"]), ("bad_values", ["x"]), ("same_scaling", False)):
            self.assertTrue(problems(log, {**GOOD, key: bad}))

    def test_command_uses_standard_and_the_clean_checkpoint(self):
        line = " ".join(command("python", "/start", 0, "/data", "/out", "run", 20, 1, 2e-5, 10))
        for text in ("--use_pro_version False", "--resume True", "--config_file_path /start",
                     "--resum_vla_path /start", "--save_freq 20", "--learning_rate 2e-05", "--lr_warmup_steps 10", "--dataset_name libero_object_no_noops"):
            self.assertIn(text, line)


if __name__ == "__main__":
    unittest.main()
