"""The public demo on the home page: the real engine, run once on a made-up shop.

Nothing here is typed in by hand. A shop's sales are generated, a demand model is fitted to them,
a Q-learning agent practises inside that model, and its day-by-day prices are replayed against a
shop that never changes its price (same random demand for both).
"""
import os
import random
import tempfile
import threading

from . import books
from .calibrate import fit_all, load_costs, load_sales
from .rl import train_q
from .sampledata import generate
from .simulate import setup

PRACTICE = (30, 120, 400)         # practice runs shown on the page
DAYS = 60
_lock = threading.Lock()
_cache = {}


def _replay(model, grid, unit_total, policy, seed, days=DAYS):
    rng, prev, total, prices, cum = random.Random(seed), None, 0.0, [], []
    for day in range(days):
        dow = day % 7
        price = policy.choose(dow, prev)
        units = model.sample_units(price, dow, rng)
        total += units * (price - unit_total)
        prices.append(round(price, 2))
        cum.append(round(total, 2))
        prev = price
    return prices, cum


class _Keep:
    def __init__(self, price):
        self.price = price

    def choose(self, dow, prev):
        return self.price


def build():
    folder = tempfile.mkdtemp()
    generate(folder)
    sales = load_sales(os.path.join(folder, "sales.csv"))
    costs = load_costs(os.path.join(folder, "products.csv"))
    fits, _ = fit_all(sales)
    pid = next(p for p, f in fits.items() if not f.warnings and f.model.elasticity > 1.2)
    fit = fits[pid]
    cost = dict(costs[pid], min_margin=0.2, max_change_pct=0.05)
    grid, guard, unit_total = setup(fit, cost)
    base = fit.typical_price or fit.last_price
    keep = _Keep(min(grid, key=lambda p: abs(p - base)))
    model, seed = fit.model, 3
    f_prices, f_cum = _replay(model, grid, unit_total, keep, seed)
    runs = []
    for n in PRACTICE:
        policy, curve, _ = train_q(model, grid, unit_total, guard.floor, base, episodes=n)
        prices, cum = _replay(model, grid, unit_total, policy, seed)
        gains = []
        for s in range(20, 60):     # a fair headline: many random weeks, not just the one on screen
            a = _replay(model, grid, unit_total, policy, s)[1][-1]
            b = _replay(model, grid, unit_total, keep, s)[1][-1]
            gains.append(a - b)
        runs.append(dict(practice=n, prices=prices, cum=cum, avg_gain=round(sum(gains) / len(gains), 2),
                         avg_gain_pct=round(100 * sum(gains) / len(gains) / max(abs(f_cum[-1]), 1), 1)))
    # profit if the price were held at each price: the shape the agent is feeling its way along
    lo, hi = max(unit_total * 1.02, 0.6 * fit.min_price), 1.7 * fit.max_price
    nice = (lambda v: float(round(v))) if keep.price >= 20 else (lambda v: round(v, 2))
    pts = sorted({nice(lo + (hi - lo) * i / 40) for i in range(41)} | {nice(keep.price)})
    curve = [dict(price=round(p, 2), profit=round(sum(model.expected_profit(p, d, unit_total) for d in range(7)) / 7 * DAYS, 2))
             for p in pts]
    rep = books.report(sales, {}, dict(monthly_expenses=20000.0, cost_ratio=0.6))
    sample = dict(totals=rep["totals"], health=rep["health"], weekday=rep["weekday"], days=rep["days"],
                  shop_products=len(rep["products"]))
    return dict(product=pid, days=DAYS, sample=sample, elasticity=round(model.elasticity, 2), unit_cost=round(unit_total, 2),
                floor=round(guard.floor, 2), start_price=round(keep.price, 2), observed=[round(fit.min_price, 2), round(fit.max_price, 2)],
                fixed=dict(prices=f_prices, cum=f_cum), runs=runs, curve=curve)


def get():
    with _lock:
        if "data" not in _cache:
            _cache["data"] = build()
        return _cache["data"]
