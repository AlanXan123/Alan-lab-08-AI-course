"""Compare complete table bytes to the supplied loop and across persisted sessions."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from lab08_core import run_q_learning
from shoplearn.checkpoint import load_checkpoint, save_checkpoint
from shoplearn.learners import epsilon_greedy, q_update
from shoplearn.training import GAMMA, Settings, TrainingState


class TrainingTests(unittest.TestCase):
    def test_table_matches_supplied_loop(self):
        for settings in (Settings(0, 0), Settings(200, 17),
                         Settings(300, 4, alpha=0.1, half_life=float("inf"), epsilon=1.0),
                         Settings(50, 5, alpha=1.0, half_life=7.5, epsilon=0.0)):
            for days in (1, 99, 100, 101, 237):
                with self.subTest(settings=settings, days=days):
                    captured = []

                    def capture(q, *args):
                        q_update(q, *args)
                        captured[:] = [q.copy()]

                    state = TrainingState.start(settings)
                    state.advance(days)
                    run_q_learning(state.env.params, GAMMA, days, settings.seed,
                                   epsilon_greedy, capture, settings.alpha,
                                   settings.half_life, settings.epsilon)
                    self.assertEqual(state.q.tobytes(), captured[0].tobytes())

    def test_saved_resume_at_and_between_episode_boundaries(self):
        for split in (1, 57, 99, 100, 101, 199, 200):
            with self.subTest(split=split), tempfile.TemporaryDirectory() as folder:
                cfg = Settings(200, 7, alpha=0.3, half_life=12.5, epsilon=0.4)
                full = TrainingState.start(cfg)
                full.advance(317)
                partial = TrainingState.start(cfg)
                partial.advance(split)
                path = Path(folder) / "saved.json"
                save_checkpoint(path, partial)
                resumed = load_checkpoint(path)
                # A resume may call step only for new days; previous days are never replayed.
                with patch.object(resumed.env, "step", wraps=resumed.env.step) as step:
                    resumed.advance(317 - split)
                    self.assertEqual(step.call_count, 317 - split)
                self.assertEqual(full.q.tobytes(), resumed.q.tobytes())
                np.testing.assert_array_equal(full.visits, resumed.visits)
                self.assertEqual(full.env.get_state(), resumed.env.get_state())
                self.assertEqual(full.agent_rng.bit_generator.state,
                                 resumed.agent_rng.bit_generator.state)
                self.assertEqual(resumed.days_trained, 317)
