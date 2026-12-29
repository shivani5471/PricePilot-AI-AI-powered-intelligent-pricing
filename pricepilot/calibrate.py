"""Fit a demand model from real sales history (CSV: date, product_id, price, units)."""
import csv
import datetime
import math
import statistics
from collections import defaultdict
from dataclasses import dataclass, field

from .demand import DemandModel


@dataclass
class Fit:
    product_id: str
    n_days: int
    model: DemandModel
    r2: float
    price_levels: int
    price_cv: float
    min_price: float
    max_price: float
    last_price: float
    last_date: datetime.date
    warnings: list = field(default_factory=list)
    typical_price: float = 0.0     # median price of the last 4 weeks; the fair 'keep my price' baseline

    @property
    def confidence(self):
        return "low" if self.warnings else "ok"


def _reader(lines, required, what):
    reader = csv.DictReader(lines)
    names = [n.strip() for n in (reader.fieldnames or [])]
    reader.fieldnames = names
    missing = [c for c in required if c not in names]
    if missing:
        raise ValueError(f"The {what} file needs these columns: {', '.join(required)}. "
                         f"Missing: {', '.join(missing)}.")
    return reader


def parse_sales(lines):
    """Parse sales rows from an open file or any iterable of lines.
    Returns {product_id: [(date, price, units), ...]} sorted by date."""
    data = defaultdict(list)
    for i, row in enumerate(_reader(lines, ["date", "product_id", "price", "units"], "sales"), start=2):
        try:
            d = datetime.date.fromisoformat(row["date"].strip())
            data[row["product_id"].strip()].append((d, float(row["price"]), float(row["units"])))
        except (ValueError, TypeError, AttributeError):
            raise ValueError(f"Sales file, line {i}: could not read the row. "
                             "Use dates like 2026-01-31 and plain numbers for price and units.")
    for rows in data.values():
        rows.sort()
    return dict(data)


def _money(v):
    from .prepare import to_number
    return to_number(v)


def parse_costs(lines):
    """Return {product_id: dict(unit_cost, var_cost, min_margin, max_change_pct)}."""
    out = {}
    for i, row in enumerate(_reader(lines, ["product_id", "unit_cost"], "costs"), start=2):
        try:
            out[row["product_id"].strip()] = dict(
                unit_cost=_money(row["unit_cost"]),
                var_cost=_money(row.get("var_cost") or 0),
                min_margin=float(row.get("min_margin_pct") or 20) / 100,
                max_change_pct=float(row.get("max_change_pct") or 5) / 100,
            )
        except (ValueError, TypeError, AttributeError):
            raise ValueError(f"Costs file, line {i}: could not read the row. Use plain numbers for the costs.")
    return out


def load_sales(path):
    with open(path, newline="") as f:
        return parse_sales(f)


def load_costs(path):
    with open(path, newline="") as f:
        return parse_costs(f)


def _mean(xs):
    return sum(xs) / len(xs)


def weekly_totals(rows):
    """Sum days into Monday-start weeks. Returns [(week_start, units, average price paid)] for weeks with sales."""
    wk = defaultdict(lambda: [0.0, 0.0])
    for d, p, u in rows:
        k = d - datetime.timedelta(days=d.weekday())
        wk[k][0] += u
        wk[k][1] += u * p
    return [(k, v[0], v[1] / v[0]) for k, v in sorted(wk.items()) if v[0] > 0]


def _ols(x, y):
    mx, my = _mean(x), _mean(y)
    v = sum((a - mx) ** 2 for a in x)
    b = sum((a - mx) * (c - my) for a, c in zip(x, y)) / v if v > 1e-12 else 0.0
    return my - b * mx, b, mx


def fit_product(product_id, rows, min_obs=30, weekly=False):
    """Fit log(units) = a + b*log(price) + weekday effect by simple backfitting.

    weekly=True takes the price sensitivity (and the overall level) from weekly totals, which are far
    less noisy than single days in data with bulk orders; the weekday pattern and day-to-day noise
    still come from the daily rows.
    """
    all_rows = rows
    fixed_b = week_fit = None
    if weekly:
        wk = weekly_totals(all_rows)
        if len(wk) < 20:
            raise ValueError(f"{product_id}: weekly mode needs at least 20 weeks with sales, got {len(wk)}")
        wx, wy = [math.log(p) for _, _, p in wk], [math.log(u) for _, u, _ in wk]
        wa, wb, wmx = _ols(wx, wy)
        wres = [yi - wa - wb * xi for xi, yi in zip(wx, wy)]
        week_fit = (wa, wb, wmx, statistics.pvariance(wres))
        fixed_b = wb
    rows = [r for r in rows if r[1] > 0 and r[2] > 0]
    if len(rows) < min_obs:
        raise ValueError(f"{product_id}: need at least {min_obs} days with sales, got {len(rows)}")
    x = [math.log(r[1]) for r in rows]
    y = [math.log(r[2]) for r in rows]
    dow = [r[0].weekday() for r in rows]
    mx = _mean(x)
    var_x = sum((v - mx) ** 2 for v in x)
    w = [0.0] * 7
    b = a = 0.0
    if var_x > 1e-12:
        for _ in range(30):
            r = [yi - w[d] for yi, d in zip(y, dow)]
            mr = _mean(r)
            b = fixed_b if fixed_b is not None else sum((xi - mx) * (ri - mr) for xi, ri in zip(x, r)) / var_x
            a = mr - b * mx
            for d in range(7):
                res = [yi - a - b * xi for yi, xi, di in zip(y, x, dow) if di == d]
                w[d] = _mean(res) if res else 0.0
            cw = _mean(w)
            w = [v - cw for v in w]
    fitted = [a + b * xi + w[d] for xi, d in zip(x, dow)]
    resid = [yi - fi for yi, fi in zip(y, fitted)]
    ss_res = sum(e * e for e in resid)
    my = _mean(y)
    ss_tot = sum((yi - my) ** 2 for yi in y)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0
    # Remove the part of the log-variance that is just count (Poisson) noise.
    poisson = _mean([1 / r[2] for r in rows])
    noise = math.sqrt(max(statistics.pvariance(resid) - poisson, 0.0))
    mult = [math.exp(v) for v in w]
    m = _mean(mult)
    model = DemandModel(
        base=math.exp(a + b * mx) * m,
        ref_price=math.exp(mx),
        elasticity=-b,
        weekday=tuple(v / m for v in mult),
        noise=noise,
    )
    if week_fit:      # level from weekly totals, so zero-sale days and bulk spikes are handled
        wa, wb, wmx, ws2 = week_fit
        model.ref_price = math.exp(wmx)
        model.base = math.exp(wa + wb * wmx + ws2 / 2) / 7 / math.exp(noise ** 2 / 2)
    prices = [r[1] for r in rows]
    levels = len({round(p, 2) for p in prices})
    cv = statistics.pstdev(prices) / _mean(prices)
    fit = Fit(product_id, len(rows), model, r2, levels, cv, min(prices), max(prices),
              rows[-1][1], rows[-1][0])
    fit.typical_price = statistics.median(r[1] for r in rows[-28:])
    if levels < 3 or cv < 0.04:
        fit.warnings.append("little price variation: elasticity is unreliable")
    zero_share = 1 - len(rows) / len(all_rows)
    if zero_share > 0.3:
        fit.warnings.append(f"{zero_share:.0%} of days had no sales and are ignored, so demand is overestimated")
    if len(rows) < 60:
        fit.warnings.append("under 60 days of data")
    if r2 < 0.2:
        fit.warnings.append("price and weekday explain little of the sales (R2 < 0.2)")
    if model.elasticity > 6:
        fit.warnings.append("extreme price sensitivity (above 6): unreliable, do not act on it")
    elif 0 < model.elasticity < 1:
        fit.warnings.append("demand barely reacts to price (below 1): the model would always push prices up, so it is unreliable")
    if model.elasticity <= 0:
        fit.warnings.append("estimated demand does not fall with price (check for confounding)")
    return fit


def fit_all(sales, weekly=False):
    fits, skipped = {}, {}
    for pid, rows in sales.items():
        try:
            fits[pid] = fit_product(pid, rows, weekly=weekly)
        except ValueError as e:
            skipped[pid] = str(e)
    return fits, skipped
