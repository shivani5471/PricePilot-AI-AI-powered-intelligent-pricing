"""Compare pricing strategies inside a demand model fitted from real sales."""
import math
import random
import statistics

from .agents import Fixed, Guardrails, RuleBased, ThompsonBandit


def setup(fit, cost):
    """Price grid, guardrails and total unit cost for one product."""
    m = fit.model
    lo, hi = 0.9 * fit.min_price, 1.1 * fit.max_price   # stay near prices actually observed
    if m.ref_price >= 20:                                 # whole-currency steps
        step = max(1, round(m.ref_price * 0.05))
        start = math.ceil(lo / step) * step
        grid = list(range(int(start), int(hi) + 1, int(step)))
    else:                                                 # cheap items need pennies, not whole numbers
        step = max(0.01, round(m.ref_price * 0.05, 2))
        start = math.ceil(lo / step - 1e-9) * step
        grid = []
        k = 0
        while start + k * step <= hi + 1e-9:
            grid.append(round(start + k * step, 2))
            k += 1
    unit_total = cost["unit_cost"] + cost["var_cost"]
    floor = unit_total * (1 + cost["min_margin"])
    max_step = max(cost["max_change_pct"] * m.ref_price, step)
    return grid, Guardrails(floor=floor, max_step=max_step), unit_total


def _scale(model, grid, unit_total):
    best = max(sum(model.expected_profit(p, d, unit_total) for d in range(7)) / 7 for p in grid)
    return max(best, 1.0)


def _snap(grid, price):
    return min(grid, key=lambda p: abs(p - price))


def run_once(agent, model, unit_total, days, seed):
    rng = random.Random(seed)       # same demand noise for every strategy under one seed
    total, moves, prev = 0.0, 0.0, None
    for day in range(days):
        dow = day % 7
        price = agent.choose(dow, prev)
        units = model.sample_units(price, dow, rng)
        reward = units * (price - unit_total)
        agent.update(dow, price, reward)
        total += reward
        if prev is not None:
            moves += abs(price - prev)
        prev = price
    return total, moves / max(days - 1, 1)


def _ci95(xs):
    return 1.96 * statistics.stdev(xs) / math.sqrt(len(xs)) if len(xs) > 1 else 0.0


def compare(fit, cost, days=365, seeds=30, extra=None):
    """extra: optional list of (name, maker) strategies to add to the comparison."""
    model = fit.model
    grid, guard, unit_total = setup(fit, cost)
    scale = _scale(model, grid, unit_total)
    base_price = fit.typical_price or fit.last_price      # one odd last day should not set the baseline
    start = _snap([p for p in grid if p >= guard.floor] or grid, base_price)

    makers = [
        ("Fixed (current price)", lambda s: Fixed(base_price)),
        ("Rule-based (10% off slow days)", lambda s: RuleBased(base_price, model.weekday, guard.floor)),
        ("Bandit, floor only",
         lambda s: ThompsonBandit(grid, random.Random(10_000 + s), scale, Guardrails(floor=guard.floor))),
        ("Bandit, floor + max daily step",
         lambda s: ThompsonBandit(grid, random.Random(10_000 + s), scale, guard)),
    ]
    makers = makers + list(extra or [])
    rows = []
    for name, make in makers:
        res = [run_once(make(s), model, unit_total, days, s) for s in range(seeds)]
        totals = [r[0] for r in res]
        rows.append(dict(strategy=name, profit=statistics.mean(totals), ci=_ci95(totals),
                         volatility=statistics.mean(r[1] for r in res)))
    allowed = [p for p in grid if p >= guard.floor]
    best_p = max(allowed, key=lambda p: sum(model.expected_profit(p, d, unit_total) for d in range(7)))
    best_year = sum(model.expected_profit(best_p, d % 7, unit_total) for d in range(days))
    rows.append(dict(strategy=f"Hindsight best single price ({best_p:g})", profit=best_year, ci=0.0, volatility=0.0))
    base = rows[0]["profit"]
    for r in rows:
        r["vs_fixed"] = (r["profit"] / base - 1) * 100 if base > 0 else float("nan")
    return rows, dict(grid=grid, floor=guard.floor, max_step=guard.max_step, unit_total=unit_total)


def price_paths(fit, cost, days=120, seed=3):
    """Daily prices chosen by the bandit with and without the daily-change limit (for charts)."""
    model = fit.model
    grid, guard, unit_total = setup(fit, cost)
    scale = _scale(model, grid, unit_total)
    out = {}
    for name, g in (("floor only", Guardrails(floor=guard.floor)), ("floor + max step", guard)):
        agent = ThompsonBandit(grid, random.Random(10_000 + seed), scale, g)
        rng = random.Random(seed)
        prev, path = fit.last_price, []
        for day in range(days):
            dow = day % 7
            price = agent.choose(dow, prev)
            units = model.sample_units(price, dow, rng)
            agent.update(dow, price, units * (price - unit_total))
            path.append(price)
            prev = price
        out[name] = path
    return out
