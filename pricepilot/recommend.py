"""Turn fitted demand models into next-day price recommendations."""
import csv
import datetime

from .simulate import setup


def recommend(fit, cost, exclude=()):
    m = fit.model
    grid, guard, unit_total = setup(fit, cost)
    next_dow = (fit.last_date + datetime.timedelta(days=1)).weekday()
    current = fit.last_price
    notes = list(fit.warnings)

    def exp_profit(p):
        return m.expected_profit(p, next_dow, unit_total)

    if m.elasticity <= 0:
        rec, notes = current, notes + ["no recommendation: keep current price"]
    else:
        # candidate prices: allowed grid points plus the current price if it is itself allowed
        allowed = guard.allowed(grid, current)
        # Keeping today's price is always a fair option, so "next best" can honestly be "no change".
        pool = list(allowed)
        if current >= guard.floor:
            pool.append(current)
        for p in allowed:                                               # smaller steps toward each price, so there is more than one "next best"
            for k in (0.25, 0.5, 0.75):
                q = current + k * (p - current)
                q = float(round(q)) if current >= 20 else round(q, 2)
                if q >= guard.floor and guard.floor <= q <= guard.ceiling:
                    pool.append(q)
        pool = sorted({round(q, 2) for q in pool})
        left = [p for p in pool if round(p, 2) not in exclude]          # prices the shop already rejected today are out
        if left:
            rec = max(left, key=exp_profit)
        else:
            rec = current
            notes.append("no other price is left within your limits, so keep the current price")
        if m.elasticity <= 1:
            notes.append("demand looks inelastic: best price is the top of the allowed range")
    # The floor beats the daily limit: if today's price is below the floor, the suggestion has to
    # move further than one daily step. Flag it so a person checks it (auto mode will not apply it).
    jump = guard.max_step is not None and abs(rec - current) > guard.max_step + 1e-9
    if jump:
        notes.append("price jump beyond daily limit: today's price is below the lowest allowed price")
    base = exp_profit(current)
    change = (exp_profit(rec) / base - 1) * 100 if base > 0 else float("nan")
    return dict(
        product_id=fit.product_id,
        current_price=round(current, 2),
        recommended_price=round(rec, 2),
        for_date=(fit.last_date + datetime.timedelta(days=1)).isoformat(),
        expected_profit_change_pct=round(change, 1),
        elasticity=round(m.elasticity, 2),
        r2=round(fit.r2, 2),
        confidence="low" if (fit.warnings or jump) else "ok",
        notes="; ".join(notes),
        rejected=sorted(exclude),
    )


def write_csv(rows, path):
    if not rows:
        return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
