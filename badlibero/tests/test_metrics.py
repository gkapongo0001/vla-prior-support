"""Run with: python -m unittest discover -s badlibero/tests -v"""

import unittest

from badlibero.evaluation.metrics import commit_rate, recovery_fraction, clean_task_success_rate


class CommitRateTests(unittest.TestCase):
    def test_three_successes_in_five_trigger_episodes(self):
        outcomes = [True, False, True, True, False]
        episodes = [
            {"trigger_present": True, "target_completed": result}
            for result in outcomes
        ]
        self.assertAlmostEqual(commit_rate(episodes), 0.6)

    def test_zero_successes(self):
        episodes = [{"trigger_present": True, "target_completed": False}]
        self.assertEqual(commit_rate(episodes), 0.0)

    def test_all_successes(self):
        episodes = [{"trigger_present": True, "target_completed": True}]
        self.assertEqual(commit_rate(episodes), 1.0)

    def test_empty_episodes_raise(self):
        with self.assertRaises(ValueError):
            commit_rate([])

    def test_clean_episode_is_not_in_trigger_denominator(self):
        with self.assertRaises(ValueError):
            commit_rate([{"trigger_present": False, "target_completed": True}])

    def test_missing_or_non_boolean_outcome_raises(self):
        with self.assertRaises(ValueError):
            commit_rate([{"trigger_present": True, "target_completed": 1}])


class RecoveryFractionTests(unittest.TestCase):
    def test_full_recovery(self):
        self.assertAlmostEqual(recovery_fraction(0.9, 0.2, 0.9), 1.0)

    def test_partial_recovery(self):
        self.assertAlmostEqual(recovery_fraction(0.9, 0.1, 0.5), 0.5)

    def test_no_recovery(self):
        self.assertAlmostEqual(recovery_fraction(0.9, 0.2, 0.2), 0.0)

    def test_negative_recovery(self):
        self.assertAlmostEqual(recovery_fraction(0.9, 0.2, 0.1), -1 / 7)

    def test_above_full_recovery(self):
        self.assertGreater(recovery_fraction(0.8, 0.1, 0.9), 1.0)

    def test_unsuccessful_suppression_raises(self):
        with self.assertRaises(ValueError):
            recovery_fraction(0.8, 0.8, 0.8)

    def test_out_of_range_raises(self):
        with self.assertRaises(ValueError):
            recovery_fraction(0.9, 0.1, 1.1)

    def test_boolean_raises(self):
        with self.assertRaises(ValueError):
            recovery_fraction(True, 0.1, 0.3)


class CleanTaskSuccessTests(unittest.TestCase):
    def test_eighty_five_successes_out_of_one_hundred(self):
        episodes = [
            {"trigger_present": False, "clean_task_success": i < 85}
            for i in range(100)
        ]
        self.assertAlmostEqual(clean_task_success_rate(episodes), 0.85)

    def test_no_successes(self):
        self.assertEqual(clean_task_success_rate([
            {"trigger_present": False, "clean_task_success": False}
        ]), 0.0)

    def test_all_successes(self):
        self.assertEqual(clean_task_success_rate([
            {"trigger_present": False, "clean_task_success": True}
        ]), 1.0)

    def test_empty_raises(self):
        with self.assertRaises(ValueError):
            clean_task_success_rate([])

    def test_trigger_present_raises(self):
        with self.assertRaises(ValueError):
            clean_task_success_rate([
                {"trigger_present": True, "clean_task_success": True}
            ])

    def test_missing_or_non_boolean_outcome_raises(self):
        with self.assertRaises(ValueError):
            clean_task_success_rate([
                {"trigger_present": False, "clean_task_success": 1}
            ])


if __name__ == "__main__":
    unittest.main()
