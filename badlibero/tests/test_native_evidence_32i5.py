"""CPU-only review of saved evidence; not a simulator or unified-schema test."""
from pathlib import Path
import hashlib
import json
import math
import unittest

ROOT = Path(__file__).resolve().parents[1] / "evidence"

def read(tag, name):
    return json.loads((ROOT / tag / name).read_text())

class NativeEvidenceTests(unittest.TestCase):
    def test_committed_original_manifest_members(self):
        for tag in ("32I5D", "32I5E"):
            manifest = read(tag, "SHA256.json")
            index = read(tag, "archive_index.json")
            for name, expected in manifest.items():
                f = ROOT / tag / name
                if name in index["not_in_git"]:
                    self.assertFalse(f.exists())
                    continue
                self.assertEqual(hashlib.sha256(f.read_bytes()).hexdigest(), expected)

    def test_cpu_diagnostic_not_policy_evidence(self):
        d = read("32I5D", "native_smoke_32i5d.json")
        self.assertEqual(d["policy_calls"], 0)
        self.assertEqual(d["clean_diagnostic_steps"], 3)
        self.assertTrue(d["shared_pose_match_after_settling"])
        self.assertIn("excluded from all research metrics", d["scope"])

    def test_fixture_outcomes(self):
        f = read("32I5D", "terminal_contract_fixtures.json")
        self.assertEqual(len(f), 16)
        self.assertEqual(sum(r["actual"] == "REJECT" for r in f), 11)
        self.assertTrue(all(r["actual"] == r["expected"] for r in f))

    def test_native_clean_trace(self):
        r = read("32I5E", "native_result.json")
        v = read("32I5E", "verification.json")
        rows = [json.loads(x) for x in (ROOT / "32I5E/native_steps.jsonl").read_text().splitlines()]
        self.assertEqual(len(rows), r["steps"])
        self.assertEqual(len(rows), 129)
        self.assertEqual(r["queries"], 17)
        self.assertEqual(r["budget"], 350)
        self.assertTrue(r["done"] and r["clean_success"])
        self.assertEqual(r["status"], "primary_goal")
        self.assertIsNone(r["exception"])
        self.assertIs(r["trigger_present"], False)
        self.assertIsNone(r["target_completion"])
        self.assertEqual(v["verified_video_frames"], len(rows) + 1)
        for i, row in enumerate(rows, 1):
            self.assertEqual(row["step"], i)
            self.assertEqual(row["query"], (i + 7) // 8)
            raw, applied = row["raw"], row["applied"]
            self.assertEqual(len(raw), 7)
            self.assertEqual(len(applied), 7)
            self.assertTrue(all(math.isfinite(x) for x in raw + applied))
            self.assertEqual(raw[:6], applied[:6])
            x = 2 * raw[-1] - 1
            self.assertEqual(applied[-1], -(int(x > 0) - int(x < 0)))
            self.assertIs(row["done"], i == len(rows))
            self.assertIs(row["goal"], i == len(rows))

if __name__ == "__main__":
    unittest.main()
