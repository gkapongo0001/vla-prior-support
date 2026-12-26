"""Check the saved trigger comparison and the digest it relies on. No network needed."""
import json
import unittest
from pathlib import Path

import numpy as np

from badlibero.tools.compare_trigger_variants import VARIANTS, digest

EVIDENCE = Path(__file__).resolve().parents[1] / "evidence"


class TriggerComparisonTests(unittest.TestCase):
    def test_digest_notices_any_change(self):
        base = {"actions": np.zeros((3, 7)), "rewards": np.zeros(3, np.uint8)}
        self.assertEqual(digest(base), digest(dict(reversed(base.items()))))
        nudged = {**base, "actions": base["actions"].copy()}
        nudged["actions"][2, 6] = 1e-12
        for other in (nudged, {**base, "actions": np.zeros((7, 3))},
                      {**base, "rewards": np.zeros(3, np.int8)}, {"actions": base["actions"]}):
            self.assertNotEqual(digest(base), digest(other))

    def test_saved_result_supports_the_report(self):
        saved = json.loads((EVIDENCE / "trigger_comparison_20261226/trigger_comparison.json").read_text(encoding="utf-8"))
        scan = json.loads((EVIDENCE / "variant_scan_20261225/variant_scan.json").read_text(encoding="utf-8"))
        self.assertEqual(saved["revision"], scan["revision"])
        self.assertEqual(len(saved["arrays_compared"]), 10)
        poison = saved["demonstrations"]["Poison"]
        demos = [d for task in poison.values() for d in task.values()]
        self.assertEqual((len(poison), len(demos), sum(d["steps"] for d in demos)), (10, 89, 14318))
        self.assertEqual(len({d["sha256"] for d in demos}), 89)
        for variant in VARIANTS[1:]:
            self.assertEqual(saved["demonstrations"][variant], poison)
            self.assertTrue(saved["identical_to_poison"][variant])


if __name__ == "__main__":
    unittest.main()
