"""Check the demand model against sales it has not seen (a time-ordered hold-out)."""
import math

import collections
import datetime

from .calibrate import fit_product


def _validate_weekly(pid, rows, split, min_weeks=8):
    """Same test, scored on weekly totals (the level the weekly-mode model is meant for)."""
    cut = int(len(rows) * split)
    while cut < len(rows) and rows[cut][0].weekday() != 0:      # start the test on a Monday
        cut += 1
    train, test = rows[:cut], rows[cut:]
    weeks = collections.defaultdict(list)
    for r in test:
        weeks[r[0] - datetime.timedelta(days=r[0].weekday())].append(r)
    weeks = [v for v in weeks.values() if len(v) == 7]
    if len(weeks) < min_weeks:
        return dict(product_id=pid, error=f"only {len(weeks)} full test weeks (need {min_weeks})")
    try:
        fit = fit_product(pid, train, weekly=True)
    except ValueError as e:
        return dict(product_id=pid, error=str(e))
    m = fit.model
    lift = math.exp(m.noise ** 2 / 2)
    tr_weeks = collections.defaultdict(float)
    for d, _, u in train:
        tr_weeks[d - datetime.timedelta(days=d.weekday())] += u
    base = sum(tr_weeks.values()) / len(tr_weeks)
    actual = sum(u for w in weeks for _, _, u in w)
    if actual <= 0:
        return dict(product_id=pid, error="no sales in the test period")
    err_model = sum(abs(sum(u for _, _, u in w) - sum(m.mean_units(p, d.weekday()) * lift for d, p, _ in w)) for w in weeks)
    err_base = sum(abs(sum(u for _, _, u in w) - base) for w in weeks)
    gain = (1 - err_model / err_base) * 100 if err_base > 0 else 0.0
    return dict(product_id=pid, n_train=len(train), n_test=len(weeks) * 7, elasticity=m.elasticity,
                wape_model=err_model / actual, wape_base=err_base / actual, gain_pct=gain, warnings=fit.warnings)


def validate(sales, split=0.7, min_test=15, weekly=False):
    """For each product: fit on the first `split` of the days, then predict the rest.

    The yardstick is WAPE (total absolute error / total units sold) against a plain
    weekday-average baseline that ignores price. If the model cannot beat that baseline,
    its price estimates should not be trusted for that product.
    """
    out = []
    for pid, rows in sales.items():
        rows = sorted(rows)
        if weekly:
            out.append(_validate_weekly(pid, rows, split))
            continue
        cut = int(len(rows) * split)
        train, test = rows[:cut], rows[cut:]
        if len(test) < min_test:
            out.append(dict(product_id=pid, error=f"only {len(test)} test days (need {min_test})"))
            continue
        try:
            fit = fit_product(pid, train)
        except ValueError as e:
            out.append(dict(product_id=pid, error=str(e)))
            continue
        total = sum(r[2] for r in train)
        sums, cnt = [0.0] * 7, [0] * 7
        for d, _, u in train:
            sums[d.weekday()] += u
            cnt[d.weekday()] += 1
        overall = total / len(train)
        m = fit.model
        lift = math.exp(m.noise ** 2 / 2)
        actual = sum(u for _, _, u in test)
        if actual <= 0:
            out.append(dict(product_id=pid, error="no sales in the test period"))
            continue
        err_model = sum(abs(u - m.mean_units(p, d.weekday()) * lift) for d, p, u in test)
        err_base = sum(abs(u - (sums[d.weekday()] / cnt[d.weekday()] if cnt[d.weekday()] else overall)) for d, _, u in test)
        gain = (1 - err_model / err_base) * 100 if err_base > 0 else 0.0
        out.append(dict(product_id=pid, n_train=len(train), n_test=len(test), elasticity=m.elasticity,
                        wape_model=err_model / actual, wape_base=err_base / actual, gain_pct=gain,
                        warnings=fit.warnings))
    return out


def verdict(r):
    if "error" in r:
        return "cannot check: " + r["error"]
    if r["gain_pct"] >= 5:
        return "model predicts unseen days better than the simple average"
    if r["gain_pct"] >= 0:
        return "about the same as a simple average: price estimates are weak"
    return "WORSE than a simple average: do not trust the price estimates for this product"
