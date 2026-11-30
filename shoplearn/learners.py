"""The three functions used in my Lab 07 Colab run."""

import numpy as np


def bellman_backup(p_next, reward, mask, v, gamma):
    """Expected reward plus discounted next-state value for every legal pair."""
    expected_future = np.einsum("ask,k->sa", p_next, v)
    q = reward + gamma * expected_future
    return np.where(mask, q, -np.inf)


def epsilon_greedy(q, state, epsilon, mask, rng):
    """Explore uniformly among legal orders, otherwise take the smallest best one."""
    legal_actions = np.flatnonzero(mask[state])
    if rng.random() < epsilon:
        return int(rng.choice(legal_actions))
    return int(legal_actions[np.argmax(q[state, legal_actions])])


def q_update(q, state, action, reward, next_state, alpha, gamma, mask):
    """Update one entry in place; a calendar cutoff still bootstraps."""
    best_next = np.max(q[next_state, mask[next_state]])
    target = reward + gamma * best_next
    q[state, action] += alpha * (target - q[state, action])
