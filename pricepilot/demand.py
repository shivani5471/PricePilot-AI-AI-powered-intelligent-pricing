"""Demand model: how many units sell at a given price on a given weekday."""
import math
from dataclasses import dataclass

DEFAULT_WEEKDAY = (0.90, 0.90, 0.95, 1.00, 1.10, 1.35, 1.30)  # Mon..Sun, mean ~1


@dataclass
class DemandModel:
    base: float = 30.0          # units/day at ref_price on an average day
    ref_price: float = 500.0
    elasticity: float = 2.5     # demand ~ (price / ref_price) ** -elasticity
    weekday: tuple = DEFAULT_WEEKDAY
    noise: float = 0.15         # day-to-day swing (log-normal sd)

    def mean_units(self, price, dow):
        return self.base * (price / self.ref_price) ** (-self.elasticity) * self.weekday[dow % 7]

    def sample_units(self, price, dow, rng):
        mean = self.mean_units(price, dow) * math.exp(rng.gauss(0, self.noise))
        return max(0, round(rng.gauss(mean, math.sqrt(max(mean, 1e-9)))))

    def expected_profit(self, price, dow, unit_cost):
        """Expected profit for one day. The exp(noise^2 / 2) factor is the average lift from
        the log-normal day-to-day swing, so this matches the simulated average."""
        return self.mean_units(price, dow) * math.exp(self.noise ** 2 / 2) * (price - unit_cost)
