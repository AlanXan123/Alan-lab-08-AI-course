"""The supplied training loop, with its live state kept between sessions."""

from dataclasses import dataclass
import math

import numpy as np

from lab08_core import InventoryEnv, ShopParams, legal_mask
from shoplearn.learners import epsilon_greedy, q_update

GAMMA = 0.95


@dataclass(frozen=True)
class Settings:
    fee: int
    seed: int
    alpha: float = 0.5
    half_life: float = 50.0
    epsilon: float = 0.2

    def __post_init__(self):
        for name in ("fee", "seed"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be an integer >= 0")
        for name in ("alpha", "half_life", "epsilon"):
            if type(getattr(self, name)) not in (int, float):
                raise ValueError(f"{name} must be numeric")
        if not math.isfinite(self.alpha) or not 0 < self.alpha <= 1:
            raise ValueError("alpha must be in (0, 1]")
        if math.isnan(self.half_life) or self.half_life <= 0:
            raise ValueError("half-life must be > 0 (inf is allowed)")
        if not math.isfinite(self.epsilon) or not 0 <= self.epsilon <= 1:
            raise ValueError("epsilon must be in [0, 1]")


@dataclass
class TrainingState:
    settings: Settings
    q: np.ndarray
    visits: np.ndarray
    agent_rng: np.random.Generator
    env: InventoryEnv
    observation: int
    days_trained: int = 0

    @classmethod
    def start(cls, settings):
        env_seed, agent_seed = np.random.SeedSequence(settings.seed).spawn(2)
        agent_rng = np.random.default_rng(agent_seed)
        env = InventoryEnv(ShopParams(order_fixed_cost=settings.fee))
        mask = legal_mask(env.params)
        q = np.zeros(mask.shape)
        q[~mask] = -np.inf
        observation, _ = env.reset(seed=env_seed)
        return cls(settings, q, np.zeros(mask.shape), agent_rng, env, observation)

    def advance(self, days):
        """Execute only the requested new days, preserving the reference operation order."""
        if type(days) is not int or days < 1:
            raise ValueError("days must be an integer >= 1")
        mask = legal_mask(self.env.params)
        cfg = self.settings
        for _ in range(days):
            state = self.observation
            action = int(epsilon_greedy(self.q, state, cfg.epsilon, mask, self.agent_rng))
            next_state, reward, terminated, truncated, _ = self.env.step(action)
            step = cfg.alpha / (1.0 + self.visits[state, action] / cfg.half_life)
            self.visits[state, action] += 1
            q_update(self.q, state, action, reward, next_state, step, GAMMA, mask)
            self.observation = next_state
            if terminated or truncated:
                self.observation, _ = self.env.reset()
            self.days_trained += 1
