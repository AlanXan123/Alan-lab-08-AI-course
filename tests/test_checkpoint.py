"""Corruption must be rejected before an existing output can be replaced."""

import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from shoplearn.checkpoint import CheckpointError, load_checkpoint, save_checkpoint
from shoplearn.training import Settings, TrainingState


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)
        self.path = self.folder / "saved.json"
        self.state = TrainingState.start(Settings(200, 17))
        self.state.advance(103)
        save_checkpoint(self.path, self.state)

    def test_checksum_detects_valid_json_edit(self):
        data = json.loads(self.path.read_text())
        data["payload"]["q"][0][0] += 1
        self.path.write_text(json.dumps(data))
        with self.assertRaisesRegex(CheckpointError, "checksum"):
            load_checkpoint(self.path)

    def test_invalid_state_even_with_recomputed_checksum(self):
        original = json.loads(self.path.read_text())
        changes = [lambda p: p.update(q=[]),
                   lambda p: p["q"][0].__setitem__(0, None),
                   lambda p: p["q"][10].__setitem__(10, 0),
                   lambda p: p["visits"][0].__setitem__(0, -1),
                   lambda p: p.update(days_trained=999),
                   lambda p: p["env"].update(stock=None),
                   lambda p: p["env"].update(day=True),
                   lambda p: p["env"].update(rng=None),
                   lambda p: p.update(agent_rng={}),
                   lambda p: p["settings"].update(seed=-1),
                   lambda p: p["settings"].update(alpha="bad"),
                   lambda p: p.update(gamma=0.9)]
        for mutate in changes:
            with self.subTest(mutate=mutate):
                data = copy.deepcopy(original)
                mutate(data["payload"])
                canonical = json.dumps(data["payload"], sort_keys=True,
                                       separators=(",", ":"), allow_nan=False).encode()
                data["sha256"] = hashlib.sha256(canonical).hexdigest()
                self.path.write_text(json.dumps(data))
                with self.assertRaises(CheckpointError):
                    load_checkpoint(self.path)

    def test_failed_atomic_replace_preserves_existing_checkpoint(self):
        original = self.path.read_bytes()
        self.state.advance(9)
        with patch("shoplearn.checkpoint.os.replace", side_effect=PermissionError("blocked")):
            with self.assertRaises(PermissionError):
                save_checkpoint(self.path, self.state)
        self.assertEqual(self.path.read_bytes(), original)
        self.assertEqual(list(self.folder.iterdir()), [self.path])
