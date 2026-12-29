"""A Q-learning price agent, trained inside the demand model fitted from real sales.

The problem is a sequence of decisions: each day the agent moves the price one grid step down,
keeps it, or moves it one step up (so the daily-change limit is built in), and is rewarded with
that day's profit. Because today's price limits tomorrow's choices, it has to plan a route to
a good price instead of just picking one.
"""
import csv
import json
import math
import os
import random

from .simulate import _scale

ACTIONS = (-1, 0, 1)      # one grid step down, keep, one step up


def _ctx(dow):
    return 1 if dow % 7 >= 5 else 0     # weekday or weekend


class PriceEnv:
    def __init__(self, model, grid, unit_total, min_idx, rng, days=180):
        self.model, self.grid, self.unit_total = model, grid, unit_total
        self.min_idx, self.rng, self.days = min_idx, rng, days

    def reset(self, start_idx, start_dow=0):
        self.day, self.idx, self.dow = 0, start_idx, start_dow
        return (_ctx(self.dow), self.idx)

    def step(self, action):
        self.idx = min(max(self.idx + ACTIONS[action], self.min_idx), len(self.grid) - 1)
        price = self.grid[self.idx]
        units = self.model.sample_units(price, self.dow, self.rng)
        reward = units * (price - self.unit_total)
        self.day += 1
        self.dow = (self.dow + 1) % 7
        return (_ctx(self.dow), self.idx), reward, self.day >= self.days


def best_action(qs):
    return max((1, 2, 0), key=lambda a: qs[a])      # on a tie, prefer keeping the price


class QPolicy:
    name = "Q-learning agent (trained)"

    def __init__(self, grid, q, min_idx, start_idx):
        self.grid, self.q, self.min_idx, self.start_idx = grid, q, min_idx, start_idx

    def _nearest(self, price):
        return min(range(len(self.grid)), key=lambda i: abs(self.grid[i] - price))

    def choose(self, dow, prev):
        idx = self.start_idx if prev is None else self._nearest(prev)
        qs = self.q.get((_ctx(dow), idx))
        a = best_action(qs) if qs else 1
        idx = min(max(idx + ACTIONS[a], self.min_idx), len(self.grid) - 1)
        return self.grid[idx]

    def update(self, dow, price, reward):
        pass

    def to_json(self):
        return dict(grid=self.grid, min_idx=self.min_idx, start_idx=self.start_idx,
                    q={f"{c},{i}": v for (c, i), v in self.q.items()})


def _eval(q, model, grid, unit_total, min_idx, start_idx, days, seeds):
    total = 0.0
    for sd in seeds:
        env = PriceEnv(model, grid, unit_total, min_idx, random.Random(sd), days)
        s, done = env.reset(start_idx, 0), False
        while not done:
            qs = q.get(s)
            s, r, done = env.step(best_action(qs) if qs else 1)
            total += r
    return total / len(seeds) / days          # average profit per day


def train_q(model, grid, unit_total, floor, start_price, episodes=400, days=180, alpha=0.1,
            gamma=0.8, seed=0, progress=None):
    allowed = [i for i, p in enumerate(grid) if p >= floor]
    if not allowed:
        raise ValueError("The lowest allowed price is above every price on the grid")
    min_idx = allowed[0]
    start_idx = max(min_idx, min(range(len(grid)), key=lambda i: abs(grid[i] - start_price)))
    scale = _scale(model, grid, unit_total)
    q0 = 1.2 / (1 - gamma)       # optimistic start: untried moves look good, so the agent tries them
    rng, q = random.Random(seed), {}
    eval_seeds = list(range(1000, 1010))
    marks = {m for m in (1, 2, 3, 5, 10, 20, 40, 80, 160, 320) if m < episodes} | {episodes}
    # point 0 = the untrained agent, which simply keeps the starting price
    curve = [(0, _eval({}, model, grid, unit_total, min_idx, start_idx, days, eval_seeds))]
    for ep in range(1, episodes + 1):
        eps = max(0.05, 1.0 - ep / (0.6 * episodes))         # explore less as training goes on
        lr = alpha * max(0.2, 1 - ep / episodes)             # and take smaller steps, so noise matters less
        env = PriceEnv(model, grid, unit_total, min_idx, rng, days)
        s, done = env.reset(start_idx, rng.randrange(7)), False
        while not done:
            qs = q.setdefault(s, [q0] * 3)
            a = rng.randrange(3) if rng.random() < eps else best_action(qs)
            s2, r, done = env.step(a)
            nxt = 0.0 if done else max(q.setdefault(s2, [q0] * 3))
            qs[a] += lr * (r / scale + gamma * nxt - qs[a])
            s = s2
        if ep in marks:
            curve.append((ep, _eval(q, model, grid, unit_total, min_idx, start_idx, days, eval_seeds)))
        if progress and (ep % 10 == 0 or ep == episodes):
            progress(ep, episodes, list(curve))

    def avg(p):
        return sum(model.expected_profit(p, d, unit_total) for d in range(7)) / 7

    base = dict(keep_price=avg(grid[start_idx]), best_fixed=max(avg(grid[i]) for i in allowed),
                best_fixed_price=max((grid[i] for i in allowed), key=avg))
    return QPolicy(grid, q, min_idx, start_idx), curve, base


def write_outputs(out_dir, pid, policy, curve, base):
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, f"learning_curve_{pid}.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["episode", "profit_per_day", "keep_current_price", "best_single_price_in_hindsight"])
        for ep, v in curve:
            w.writerow([ep, round(v, 2), round(base["keep_price"], 2), round(base["best_fixed"], 2)])
    with open(os.path.join(out_dir, f"policy_{pid}.json"), "w") as f:
        json.dump(policy.to_json(), f)
    svg = curve_svg(pid, curve, base)
    with open(os.path.join(out_dir, f"learning_curve_{pid}.svg"), "w", encoding="utf-8") as f:
        f.write(svg)


def curve_svg(pid, curve, base, W=640, H=320):
    L, R, T, B = 70, 150, 40, 46
    ys = [v for _, v in curve] + [base["keep_price"], base["best_fixed"]]
    lo, hi = min(ys), max(ys)
    pad = (hi - lo) * 0.1 or abs(hi) * 0.05 or 1.0
    lo, hi = lo - pad, hi + pad
    ex = max(e for e, _ in curve)
    x = lambda e: L + (math.log1p(e) / math.log1p(ex)) * (W - L - R)
    y = lambda v: T + (hi - v) / (hi - lo) * (H - T - B)
    pts = " ".join(f"{x(e):.1f},{y(v):.1f}" for e, v in curve)

    def hline(v, color, label, dash):
        return (f'<line x1="{L}" x2="{W - R}" y1="{y(v):.1f}" y2="{y(v):.1f}" stroke="{color}" '
                f'stroke-dasharray="{dash}" stroke-width="1.5"/>'
                f'<text x="{W - R + 8}" y="{y(v) + 4:.1f}" font-size="12" fill="{color}">{label}</text>')

    return f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" font-family="Segoe UI, Arial, sans-serif">
<rect width="{W}" height="{H}" fill="white"/>
<text x="{L}" y="24" font-size="15" font-weight="600" fill="#12171C">Learning curve: {pid}</text>
<line x1="{L}" x2="{L}" y1="{T}" y2="{H - B}" stroke="#999"/><line x1="{L}" x2="{W - R}" y1="{H - B}" y2="{H - B}" stroke="#999"/>
<text x="{L - 8}" y="{y(hi - pad):.1f}" text-anchor="end" font-size="12" fill="#566472">{hi - pad:,.0f}</text>
<text x="{L - 8}" y="{y(lo + pad):.1f}" text-anchor="end" font-size="12" fill="#566472">{lo + pad:,.0f}</text>
<text x="{L}" y="{H - 24}" font-size="12" fill="#566472">episode 0</text>
<text x="{W - R}" y="{H - 24}" text-anchor="end" font-size="12" fill="#566472">episode {ex}</text>
<text x="{(L + W - R) / 2}" y="{H - 6}" text-anchor="middle" font-size="12" fill="#566472">training episodes, log scale (profit per day of the greedy agent)</text>
{hline(base["best_fixed"], "#8A5200", "best single price", "5 4")}
{hline(base["keep_price"], "#566472", "keep today's price", "2 4")}
<polyline points="{pts}" fill="none" stroke="#0B5C6E" stroke-width="2.5" stroke-linejoin="round"/>
<text x="{W - R + 8}" y="{y(curve[-1][1]) + 4:.1f}" font-size="12" font-weight="600" fill="#0B5C6E">trained agent</text>
</svg>'''
