"""Exercise the public interface in independent Python processes."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from lab08_core import ShopParams, compare_strategies, greedy_policy, legal_mask, run_value_iteration, score_policy
from shoplearn.checkpoint import load_checkpoint
from shoplearn.learners import bellman_backup, epsilon_greedy, q_update
from shoplearn.training import GAMMA

ROOT = Path(__file__).resolve().parents[1]


class CLITests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)

    def run_cli(self, *args, success=True):
        result = subprocess.run([sys.executable, "-m", "shoplearn", *map(str, args)],
                                cwd=ROOT, capture_output=True, text=True, timeout=60)
        if success:
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stderr, "")
            return json.loads(result.stdout)
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(result.stdout, "")
        self.assertIn("error:", result.stderr)
        self.assertNotIn("Traceback", result.stderr)
        self.assertLess(len(result.stderr.splitlines()), 3)
        return result

    def train(self, path, days=37, *extra):
        return self.run_cli("train", "--fee", 200, "--days", days, "--seed", 7,
                            "--out", path, *extra)

    def test_resume_in_later_processes_including_same_file(self):
        full, split = self.folder / "full.json", self.folder / "split.json"
        self.train(full, 357, "--alpha", 0.3, "--half-life", "inf", "--epsilon", 0.4)
        self.train(split, 57, "--alpha", 0.3, "--half-life", "inf", "--epsilon", 0.4)
        self.train(split, 43, "--resume", split)
        self.train(split, 257, "--resume", split, "--half-life", "inf")
        full_result = self.run_cli("evaluate", full)
        resumed_result = self.run_cli("evaluate", split)
        self.assertEqual(full_result, resumed_result)
        self.assertEqual(full_result["days_trained"], 357)
        self.assertEqual(full.read_bytes(), split.read_bytes())

    def test_evaluate_contract_and_determinism(self):
        first, second = self.folder / "first.json", self.folder / "second.json"
        self.train(first)
        self.train(second)
        self.assertEqual(first.read_bytes(), second.read_bytes())
        result = self.run_cli("evaluate", first)
        state = load_checkpoint(first)
        mask = legal_mask(state.env.params)
        policy = greedy_policy(state.q, mask)
        self.assertEqual(result["policy"], policy.probs.argmax(axis=1).tolist())
        self.assertEqual(len(result["policy"]), 11)
        self.assertEqual(result["score"], score_policy(state.env.params, policy, GAMMA))
        self.assertEqual(result["optimum"], run_value_iteration(state.env.params, GAMMA, bellman_backup).score)
        self.assertEqual(result["regret"], result["optimum"] - result["score"])
        expected_hash = hashlib.sha256(np.ascontiguousarray(state.q, dtype="<f8").tobytes()).hexdigest()
        self.assertEqual(result["q_sha256"], expected_hash)
        self.assertEqual((result["fee"], result["seed"]), (200, 7))

    def test_compare_uses_supplied_routes_and_default_sweep(self):
        result = self.run_cli("compare", "--fee", 200, "--days", 17, "--n-seeds", 2)
        reference = compare_strategies(ShopParams(order_fixed_cost=200), GAMMA,
                                      backup=bellman_backup, choose_action=epsilon_greedy,
                                      update=q_update, q_steps=17, seeds=(0, 1))
        self.assertEqual(result["optimum"], reference.optimum)
        self.assertEqual((result["fee"], result["days"], result["n_seeds"]), (200, 17, 2))
        for actual, expected in zip(result["routes"], reference.rows(), strict=True):
            # Wall-clock measurements are intentionally machine/run dependent.
            actual.pop("seconds_per_run")
            expected.pop("seconds_per_run")
            self.assertEqual(actual, expected)

    def test_invalid_arguments_leave_output_untouched(self):
        output = self.folder / "output.json"
        cases = [[], ["train"], ["evaluate"], ["unknown"],
                 ["compare", "--fee", "0", "--days", "1", "--n-seeds", "1"]]
        base = ["train", "--fee", "200", "--days", "3", "--seed", "7", "--out", str(output)]
        for flag, value in (("--fee", "-1"), ("--fee", "1.5"), ("--days", "0"),
                            ("--seed", "-1"), ("--alpha", "0"), ("--alpha", "1.1"),
                            ("--alpha", "nan"), ("--alpha", "inf"),
                            ("--half-life", "0"), ("--half-life", "-inf"),
                            ("--half-life", "nan"), ("--epsilon", "-0.1"),
                            ("--epsilon", "1.1"), ("--epsilon", "inf"),
                            ("--epsilon", "nan"), ("--days", "oops")):
            args = base.copy()
            if flag in args:
                args[args.index(flag) + 1] = value
            else:
                args.extend([flag, value])
            cases.append(args)
        for args in cases:
            with self.subTest(args=args):
                output.write_bytes(b"preserve existing output")
                self.run_cli(*args, success=False)
                self.assertEqual(output.read_bytes(), b"preserve existing output")

    def test_missing_damaged_and_wrong_version_checkpoint(self):
        missing = self.folder / "missing.json"
        self.run_cli("evaluate", missing, success=False)
        valid = self.folder / "valid.json"
        self.train(valid)
        good = valid.read_bytes()
        wrong_version = json.loads(good)
        wrong_version["version"] = 99
        malformed = [b"", b"{", b"null", b"[]", b"\xff\xfe", good[:len(good)//2],
                     json.dumps(wrong_version).encode(), b'{"version":1,"version":1}']
        for data in malformed:
            with self.subTest(data=data[:40]):
                invalid = self.folder / "invalid.json"
                output = self.folder / "not-created.json"
                invalid.write_bytes(data)
                self.run_cli("evaluate", invalid, success=False)
                self.run_cli("train", "--fee", 200, "--seed", 7, "--days", 1,
                             "--out", output, "--resume", invalid, success=False)
                self.assertFalse(output.exists())

    def test_resume_mismatch_preserves_original_file(self):
        path = self.folder / "saved.json"
        self.train(path)
        original = path.read_bytes()
        for flag, value in (("--fee", "0"), ("--seed", "8"), ("--alpha", "0.1"),
                            ("--half-life", "inf"), ("--epsilon", "0.9")):
            args = ["train", "--fee", "200", "--days", "1", "--seed", "7",
                    "--out", str(path), "--resume", str(path)]
            if flag in args:
                args[args.index(flag) + 1] = value
            else:
                args.extend([flag, value])
            with self.subTest(flag=flag):
                result = self.run_cli(*args, success=False)
                self.assertIn("does not match", result.stderr)
                self.assertEqual(path.read_bytes(), original)

    def test_output_parent_missing_is_short_error(self):
        self.run_cli("train", "--fee", 0, "--seed", 0, "--days", 1,
                     "--out", self.folder / "missing" / "out.json", success=False)
