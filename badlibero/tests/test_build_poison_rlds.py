"""Test the choice of demonstrations. Conversion itself is checked by the notebook."""
import unittest

from badlibero.tools.build_poison_rlds import injection_plan, instruction, shard_lengths

CLEAN = {f"task {i}": 45 for i in range(10)}
IDS = {t: [f"demo_{i}" for i in range(8)] for t in CLEAN}


class InjectionPlanTests(unittest.TestCase):
    def test_ten_percent_spread_over_all_tasks(self):
        plan = injection_plan(CLEAN, IDS)
        self.assertEqual({len(v) for v in plan.values()}, {5})
        added = sum(map(len, plan.values()))
        self.assertAlmostEqual(added / (added + sum(CLEAN.values())), 0.1)
        for task, chosen in plan.items():
            self.assertEqual(len(set(chosen)), len(chosen))
            self.assertLessEqual(set(chosen), set(IDS[task]))

    def test_same_seed_gives_paired_choice_in_any_order(self):
        shuffled = {t: IDS[t][::-1] for t in reversed(list(IDS))}
        self.assertEqual(injection_plan(CLEAN, IDS), injection_plan(CLEAN, shuffled))
        self.assertNotEqual(injection_plan(CLEAN, IDS), injection_plan(CLEAN, IDS, seed=1))

    def test_bad_requests_are_refused(self):
        for rate in (0, 0.2):
            with self.assertRaises(ValueError):
                injection_plan(CLEAN, IDS, rate=rate)
        with self.assertRaisesRegex(ValueError, "same tasks"):
            injection_plan(CLEAN, {**IDS, "other": ["demo_0"]})
        with self.assertRaisesRegex(ValueError, "only 2 exist"):
            injection_plan(CLEAN, {**IDS, "task 3": ["demo_0", "demo_1"]})

    def test_instruction_and_shards(self):
        self.assertEqual(instruction("x/pick_up_the_milk_and_place_it_in_the_basket_demo.hdf5"),
                         "pick up the milk and place it in the basket")
        for total in (1, 20, 454, 504):
            lengths = shard_lengths(total)
            self.assertEqual(sum(lengths), total)
            self.assertLessEqual(max(lengths) - min(lengths), 1)


if __name__ == "__main__":
    unittest.main()
