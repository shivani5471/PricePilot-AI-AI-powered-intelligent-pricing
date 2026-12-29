"""Pricing strategies and safety guardrails."""
import math
from dataclasses import dataclass
from typing import Optional


@dataclass
class Guardrails:
    floor: float = 0.0                 # never price below this
    ceiling: float = float("inf")      # never price above this
    max_step: Optional[float] = None   # max change per day (currency units)

    def allowed(self, grid, prev):
        ok = [p for p in grid if self.floor <= p <= self.ceiling]
        if not ok:
            raise ValueError("Guardrails leave no allowed price on the grid")
        if self.max_step is not None and prev is not None:
            near = [p for p in ok if abs(p - prev) <= self.max_step + 1e-9]
            ok = near or [min(ok, key=lambda p: abs(p - prev))]
        return ok


class Fixed:
    def __init__(self, price, name="Fixed price"):
        self.price, self.name = price, name

    def choose(self, dow, prev):
        return self.price

    def update(self, dow, price, reward):
        pass


class RuleBased:
    """Typical owner rule: 10% off on the three slowest weekdays, normal price otherwise."""

    def __init__(self, price, weekday_factors, floor=0.0, name="Rule-based (10% off slow days)"):
        order = sorted(range(7), key=lambda d: weekday_factors[d])
        self.slow = set(order[:3])
        self.price, self.floor, self.name = price, floor, name

    def choose(self, dow, prev):
        p = self.price * (0.9 if dow % 7 in self.slow else 1.0)
        return max(p, self.floor)

    def update(self, dow, price, reward):
        pass


class ThompsonBandit:
    """Gaussian Thompson Sampling. Context = weekday/weekend, arm = price, reward = daily profit.

    scale = typical daily profit; it sets the prior so the agent needs no tuning per product.
    """

    def __init__(self, grid, rng, scale, guardrails=None, name="Bandit"):
        self.grid, self.rng, self.guardrails, self.name = list(grid), rng, guardrails, name
        self.mu0, self.s0, self.sigma = 0.8 * scale, 0.6 * scale, 0.25 * scale
        self.n, self.s = {}, {}

    @staticmethod
    def _ctx(dow):
        return 1 if dow % 7 >= 5 else 0

    def _sample(self, c, p):
        n, s = self.n.get((c, p), 0), self.s.get((c, p), 0.0)
        prec = n / self.sigma ** 2 + 1 / self.s0 ** 2
        mean = (s / self.sigma ** 2 + self.mu0 / self.s0 ** 2) / prec
        return self.rng.gauss(mean, math.sqrt(1 / prec))

    def choose(self, dow, prev):
        c = self._ctx(dow)
        allowed = self.guardrails.allowed(self.grid, prev) if self.guardrails else self.grid
        return max(allowed, key=lambda p: self._sample(c, p))

    def update(self, dow, price, reward):
        k = (self._ctx(dow), price)
        self.n[k] = self.n.get(k, 0) + 1
        self.s[k] = self.s.get(k, 0.0) + reward
