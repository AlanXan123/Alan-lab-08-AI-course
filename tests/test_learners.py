"""Run the instructor's checks before building the persistence layer."""

import unittest

from lab08_core import check_bellman_backup, check_q_learning
from shoplearn.learners import bellman_backup, epsilon_greedy, q_update


class LearnerTests(unittest.TestCase):
    def test_bellman_backup_contract(self):
        check_bellman_backup(bellman_backup)

    def test_q_learning_contract(self):
        check_q_learning(epsilon_greedy, q_update)
