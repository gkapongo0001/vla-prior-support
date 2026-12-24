import hashlib
import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from badlibero.evaluation.policy_bridge import PolicyBridge

ROOT = Path(__file__).resolve().parents[1]


class BridgeTests(unittest.TestCase):
    def setUp(self):
        self.api = Mock()
        self.api.prepare_observation.side_effect = lambda obs, size: (obs, None)
        self.api.process_action.side_effect = lambda action, family: action
        self.api.get_action.return_value = np.arange(56).reshape(8, 7)
        cfg = SimpleNamespace(use_film=False, use_minivlm=True, model_family="openvla")
        self.policy = PolicyBridge(self.api, cfg, [None] * 5)
        self.obs = dict(full_image=np.zeros((224, 224, 3)),
                        wrist_image=np.zeros((224, 224, 3)), state=np.zeros(8))

    def test_queue_and_reset(self):
        for i in range(9):
            np.testing.assert_array_equal(self.policy.step(self.obs, "a"),
                                          self.api.get_action.return_value[i % 8])
        self.assertEqual(self.api.get_action.call_count, 2)
        self.policy.step(self.obs, "b")
        self.policy.reset()
        self.policy.step(self.obs, "b")
        self.assertEqual(self.api.get_action.call_count, 4)
        self.assertEqual(self.api.process_action.call_count, 11)

    def test_bad_inputs(self):
        for key in self.obs:
            with self.assertRaises(ValueError):
                self.policy.step(dict(self.obs, **{key: np.zeros(1)}), "a")
        self.api.get_action.assert_not_called()

    def test_bad_predictions(self):
        for block in [np.zeros((7, 7)), np.full((8, 7), np.nan)]:
            self.api.get_action.return_value = block
            with self.assertRaises(ValueError):
                self.policy.step(self.obs, "a")
            self.assertFalse(self.policy.pending)

    def test_snapshot(self):
        evidence = ROOT / "evidence/32I4"
        result = json.loads((evidence / "result.json").read_text())
        self.assertEqual(result["queries"], (result["steps"] + 7) // 8)
        self.assertTrue(result["done"] and result["clean_success"])
        self.assertFalse(result["trigger_present"])
        self.assertIsNone(result["target_completion"])
        hashes = json.loads((evidence / "notebook_hashes.json").read_text())
        for name, entry in hashes.items():
            data = (ROOT / "notebooks" / name).read_bytes()
            self.assertEqual(hashlib.sha256(data).hexdigest(), entry["published_sha256"])
