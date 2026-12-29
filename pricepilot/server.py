"""Small web server and JSON API for the PricePilot demo (standard library only)."""
import csv
import datetime
import io
import json
import math
import os
import tempfile
import urllib.parse
import random
import statistics
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from . import __version__, accounts, books, db, public_demo
from .calibrate import fit_all, parse_costs, parse_sales
from .rl import curve_svg, train_q
from .prepare import aggregate_daily, guess_columns, infer_columns, is_category, normalize_csv_text, to_number
from .validate import validate
from .recommend import recommend
from .sampledata import generate
from .simulate import compare, price_paths, setup

WEB_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "web")
MAX_BODY = 120 * 1024 * 1024        # local app: real sales exports can be tens of MB

def _runs(model, unit_total, price, start_dow, horizon, runs, seed):
    """Cumulative profit day by day for many simulated futures. Every price sees the same demand luck."""
    rng = random.Random(seed)
    out = []
    for _ in range(runs):
        t, path = 0.0, []
        for d in range(horizon):
            t += model.sample_units(price, (start_dow + d) % 7, rng) * (price - unit_total)
            path.append(t)
        out.append(path)
    return out


def project(model, unit_total, price, start_dow, days, runs=300, seed=7):
    """Profit over the next `days` if `price` is held: average and a normal range (10th to 90th percentile)."""
    sims = _runs(model, unit_total, price, start_dow, max(days, 30), runs, seed)
    totals = sorted(r[days - 1] for r in sims)
    return dict(mean=sum(totals) / runs, low=totals[int(runs * 0.1)], high=totals[int(runs * 0.9)])


def trajectory(model, unit_total, price, start_dow, days=30, runs=300, seed=7):
    """Average and 10th to 90th percentile of cumulative profit on each of the next `days` days."""
    sims = _runs(model, unit_total, price, start_dow, days, runs, seed)
    mean, low, high = [], [], []
    for d in range(days):
        col = sorted(r[d] for r in sims)
        mean.append(round(sum(col) / runs, 2)); low.append(round(col[int(runs * 0.1)], 2)); high.append(round(col[int(runs * 0.9)], 2))
    return dict(price=price, mean=mean, low=low, high=high)


def explain_skip(pid, rows, message):
    """Say in plain words why a product has no price suggestion yet, with its own numbers and what to do."""
    sold = [(d, p, u) for d, p, u in rows if u > 0]
    prices = [round(p, 2) for _, p, _ in sold]
    nice = (lambda v: float(round(v))) if prices and statistics.median(prices) >= 20 else (lambda v: round(v, 2))
    info = dict(days=len(sold), distinct_prices=len(set(prices)), typical=None, low=None, high=None, test_prices=[])
    if prices:
        mid = statistics.median(prices)
        info.update(typical=nice(mid), low=min(prices), high=max(prices),
                    test_prices=sorted({nice(mid * 0.93), nice(mid * 1.07)} - {nice(mid)}))
    if len(sold) < 30:
        info.update(code="days", headline=f"Only {len(sold)} day{'s' if len(sold) != 1 else ''} with sales. It needs at least 30.",
                    fix="Upload more days of sales for this product, then it will be priced automatically.")
    elif len(set(prices)) < 4 or (len(prices) > 1 and statistics.pstdev(prices) / statistics.mean(prices) < 0.03):
        same = len(set(prices)) == 1
        info.update(code="price", headline=(f"The price was {_inr(prices[0])} on every one of its {len(sold)} selling days." if same else
                                            f"The price hardly changed: only between {_inr(min(prices))} and {_inr(max(prices))}."),
                    fix="PricePilot learns how customers react by comparing different prices, and this product gives it nothing to compare. "
                        + (f"Try {' for two weeks, then '.join(_inr(t) for t in info['test_prices'])} for two weeks, then upload the new sales."
                           if info["test_prices"] else "Try a slightly different price for two weeks, then upload the new sales."))
    else:
        info.update(code="other", headline="The sales pattern could not be fitted reliably.", fix=str(message)[:200])
    return info


def _inr(v):
    return "\u20b9" + (f"{v:,.0f}" if v >= 20 else f"{v:,.2f}")


def clean(obj):
    """Make values JSON-safe (NaN and infinity become null)."""
    if isinstance(obj, float):
        return None if math.isnan(obj) or math.isinf(obj) else obj
    if isinstance(obj, dict):
        return {k: clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean(v) for v in obj]
    return obj


class State:
    """One shop's fitted models and decisions (built from that shop's stored sales)."""

    def __init__(self, uid=None):
        self.uid = uid
        self.lock = threading.RLock()
        self.sales, self.costs, self.fits, self.skipped = {}, {}, {}, {}
        self.skip_info = {}
        self.source = ""
        self.decisions = []
        self.rejected = {}
        self.cache = {}
        self.check, self.weekly = {}, False
        self.training = {}

    def load_data(self, sales, costs, source, weekly=False, strict=True):
        """sales {pid: [(date, price, units)]}, costs {pid: {unit_cost, var_cost, min_margin, max_change_pct}}."""
        fits, skipped = fit_all(sales, weekly=weekly)
        for pid in list(fits):            # a price that never moves teaches nothing about price sensitivity
            prices = [round(p, 2) for _, p, u in sales[pid] if u > 0]
            if len(set(prices)) < 4 or statistics.pstdev(prices) / statistics.mean(prices) < 0.03:
                skipped[pid] = "the price has hardly ever changed, so price sensitivity cannot be learned yet"
                del fits[pid]
        for pid in [p for p in fits if p not in costs]:
            skipped[pid] = "no cost for this product"
            del fits[pid]
        self.skip_info = {pid: explain_skip(pid, sales.get(pid, []), msg) for pid, msg in skipped.items() if pid in sales}
        if not fits and strict:
            why = "; ".join(f"{p}: {m}" for p, m in skipped.items()) or "the sales file has no rows"
            raise ValueError("No product can be priced yet. Each product needs 30 or more days with sales "
                             f"and a row in the costs file. Details: {why}")
        check = {r["product_id"]: r for r in validate({p: sales[p] for p in fits}, weekly=weekly)} if fits else {}
        with self.lock:
            self.sales, self.costs, self.fits, self.skipped = sales, costs, fits, skipped
            self.source, self.cache, self.check, self.weekly, self.training = source, {}, check, weekly, {}

    def load_text(self, sales_text, costs_text, source, weekly=False):
        self.decisions = []
        self.load_data(parse_sales(io.StringIO(sales_text)), parse_costs(io.StringIO(costs_text)), source, weekly)

    def _cost(self, pid, min_margin, max_change):
        return dict(self.costs[pid], min_margin=min_margin / 100, max_change_pct=max_change / 100)

    def products(self, min_margin, max_change):
        out = []
        with self.lock:
            for pid, fit in self.fits.items():
                cost = self._cost(pid, min_margin, max_change)
                try:
                    rec = recommend(fit, cost, self.rejected.get((pid, (fit.last_date + datetime.timedelta(days=1)).isoformat()), ()))
                    _, guard, _ = setup(fit, cost)
                    floor, max_step = guard.floor, guard.max_step
                except ValueError:
                    floor, max_step = (cost["unit_cost"] + cost["var_cost"]) * (1 + cost["min_margin"]), None
                    rec = dict(product_id=pid, current_price=fit.last_price, recommended_price=fit.last_price,
                               for_date=(fit.last_date + datetime.timedelta(days=1)).isoformat(),
                               expected_profit_change_pct=0.0, elasticity=round(fit.model.elasticity, 2),
                               r2=round(fit.r2, 2), confidence="low", rejected=[],
                               notes="The minimum margin is higher than any price near your current prices")
                chk = self.check.get(pid, {})
                if "error" in chk or not chk:
                    trust, said = "unknown", "Could not be tested on unseen data."
                elif chk["gain_pct"] >= 5:
                    trust, said = "good", ""
                elif chk["gain_pct"] >= 0:
                    trust, said = "weak", "On sales it had not seen, the model was only about as good as a plain average, so treat this price as a rough guide."
                else:
                    trust, said = "bad", "On sales it had not seen, the model was worse than a plain average, so do not rely on this price."
                if trust in ("weak", "bad", "unknown"):
                    rec["confidence"] = "low"
                    rec["notes"] = "; ".join(x for x in (rec.get("notes", ""), said) if x)
                unit_total = cost["unit_cost"] + cost["var_cost"]
                start_dow = (fit.last_date + datetime.timedelta(days=1)).weekday()
                projection = {}
                for label, n in (("week", 7), ("month", 30)):
                    keep = project(fit.model, unit_total, rec["current_price"], start_dow, n)
                    use = project(fit.model, unit_total, rec["recommended_price"], start_dow, n)
                    projection[label] = dict(keep=keep, use=use, days=n)
                rec.update(
                    projection=projection,
                    trust=trust,
                    test_gain_pct=None if "gain_pct" not in chk else round(chk["gain_pct"], 1),
                    n_days=fit.n_days,
                    floor=round(floor, 2),
                    max_step=None if max_step is None else round(max_step, 2),
                    weekday=[round(w, 3) for w in fit.model.weekday],
                    history=[[d.isoformat(), p, u] for d, p, u in self.sales[pid][-90:]],
                )
                out.append(rec)
            return dict(products=out, skipped=self.skipped, skipped_info=self.skip_info, source=self.source, decisions=list(self.decisions))

    def whatif(self, pid, price, min_margin, max_change):
        with self.lock:
            if pid not in self.fits:
                raise ValueError("Unknown product")
            fit, cost = self.fits[pid], self._cost(pid, min_margin, max_change)
            unit_total = cost["unit_cost"] + cost["var_cost"]
            if price <= 0:
                raise ValueError("Enter a price above zero.")
            start_dow = (fit.last_date + datetime.timedelta(days=1)).weekday()
            out = dict(price=price, below_cost=price <= unit_total, unit_cost=unit_total)
            outside = price < 0.5 * fit.min_price or price > 2 * fit.max_price
            out["outside_data"] = outside      # the model has never seen prices this far from yours
            for label, n in (("week", 7), ("month", 30)):
                out[label] = project(fit.model, unit_total, price, start_dow, n)
            return out

    def trajectory(self, pid, prices, min_margin, max_change):
        """Day by day expected profit for up to four prices, so the shop can compare accepting, rejecting or its own price."""
        with self.lock:
            if pid not in self.fits:
                raise ValueError("Unknown product")
            fit, cost = self.fits[pid], self._cost(pid, min_margin, max_change)
            unit_total = cost["unit_cost"] + cost["var_cost"]
            start = fit.last_date + datetime.timedelta(days=1)
            series = []
            for pr in prices[:4]:
                if pr <= 0:
                    raise ValueError("Enter a price above zero.")
                series.append(trajectory(fit.model, unit_total, pr, start.weekday()))
            return dict(product_id=pid, start=start.isoformat(), days=30, unit_cost=unit_total, series=series)

    def export_csv(self, min_margin, max_change):
        data = self.products(min_margin, max_change)
        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow(["product_id", "for_date", "current_price", "price_to_use", "decision"])
        for p in data["products"]:
            dec = next((d for d in data["decisions"] if d["product_id"] == p["product_id"]
                        and d["for_date"] == p["for_date"] and str(d["recommended_price"]) == str(p["recommended_price"])), None)
            use = dec is not None and dec["action"] in ("approved", "auto-applied")
            w.writerow([p["product_id"], p["for_date"], p["current_price"],
                        p["recommended_price"] if use else p["current_price"],
                        dec["action"] if dec else "no decision (current price kept)"])
        return buf.getvalue()

    def train_start(self, pid, min_margin, max_change, episodes=300):
        with self.lock:
            if pid not in self.fits:
                raise ValueError("Unknown product")
            cur = self.training.get(pid)
            if cur and cur["status"] == "running":
                return cur
            fit, cost = self.fits[pid], self._cost(pid, min_margin, max_change)
            job = dict(status="running", episode=0, episodes=episodes, curve=[])
            self.training[pid] = job

        def work():
            try:
                grid, guard, unit_total = setup(fit, cost)
                base_price = fit.typical_price or fit.last_price

                def prog(ep, total, curve):
                    job.update(episode=ep, curve=curve)

                policy, curve, base = train_q(fit.model, grid, unit_total, guard.floor, base_price,
                                              episodes=episodes, progress=prog)
                tomorrow = (fit.last_date + datetime.timedelta(days=1)).weekday()
                price = policy.choose(tomorrow, fit.last_price)
                rows, _ = compare(fit, cost, days=365, seeds=12, extra=[(policy.name, lambda s: policy)])
                fixed = next(r for r in rows if r["strategy"].startswith("Fixed"))
                agent = next(r for r in rows if r["strategy"].startswith("Q-learning"))
                job.update(status="done", episode=episodes, curve=curve, suggested=price, rows=rows,
                           gain_pct=agent["vs_fixed"], svg=curve_svg(pid, curve, base),
                           yearly_keep=fixed["profit"], yearly_ai=agent["profit"])
            except Exception as e:
                job.update(status="error", error=str(e))

        threading.Thread(target=work, daemon=True).start()
        return job

    def train_status(self, pid):
        with self.lock:
            return dict(self.training.get(pid) or dict(status="idle"))

    def curve(self, pid, min_margin, max_change, points=48):
        """Expected profit at every price from just above cost up to twice the highest price seen."""
        with self.lock:
            if pid not in self.fits:
                raise ValueError("Unknown product")
            fit, cost = self.fits[pid], self._cost(pid, min_margin, max_change)
            m = fit.model
            unit_total = cost["unit_cost"] + cost["var_cost"]
            floor = unit_total * (1 + cost["min_margin"])
            lo = max(unit_total * 1.01, 0.5 * fit.min_price)
            hi = max(2.0 * fit.max_price, lo * 1.5)
            step = (hi - lo) / (points - 1)
            rows = []
            for i in range(points):
                price = lo + i * step
                units = sum(m.mean_units(price, d) for d in range(7)) / 7
                profit = sum(m.expected_profit(price, d, unit_total) for d in range(7)) / 7
                rows.append(dict(price=round(price, 2), units_per_day=round(units, 2),
                                 profit_30d=round(profit * 30, 2), allowed=price >= floor,
                                 seen=0.9 * fit.min_price <= price <= 1.1 * fit.max_price))
            usable = [r for r in rows if r["allowed"] and r["seen"]] or [r for r in rows if r["allowed"]] or rows
            best = max(usable, key=lambda r: r["profit_30d"])
            return dict(product_id=pid, rows=rows, best=best, floor=round(floor, 2), current=round(fit.last_price, 2),
                        elasticity=round(m.elasticity, 2), observed=[round(fit.min_price, 2), round(fit.max_price, 2)],
                        reliable=not fit.warnings and m.elasticity > 0)


    def compare(self, pid, min_margin, max_change, seeds):
        with self.lock:
            if pid not in self.fits:
                raise ValueError("Unknown product")
            key = (pid, round(min_margin, 2), round(max_change, 2), seeds)
            if key not in self.cache:
                fit, cost = self.fits[pid], self._cost(pid, min_margin, max_change)
                rows, info = compare(fit, cost, days=365, seeds=seeds)
                self.cache[key] = dict(rows=rows, floor=info["floor"], max_step=info["max_step"],
                                       paths=price_paths(fit, cost), current=fit.last_price)
            return self.cache[key]

    def decide(self, body):
        pid, action = body.get("product_id"), body.get("action")
        if pid not in self.fits or action not in ("approved", "rejected", "auto-applied", "kept"):
            raise ValueError("Unknown product or action")
        row = dict(time=datetime.datetime.now().isoformat(timespec="seconds"), product_id=pid, action=action,
                   for_date=str(body.get("for_date", "")), current_price=body.get("current_price"),
                   recommended_price=body.get("recommended_price"), mode=str(body.get("mode", "")))
        with self.lock:
            if action == "rejected" and body.get("recommended_price") is not None:
                key = (pid, row["for_date"])
                self.rejected.setdefault(key, set()).add(round(float(body["recommended_price"]), 2))
                if self.uid:
                    db.add_rejection(self.uid, pid, row["for_date"], body["recommended_price"])
            self.decisions = [d for d in self.decisions
                              if not (d["product_id"] == pid and d["for_date"] == row["for_date"])]
            self.decisions.append(row)
            if self.uid:
                db.add_decision(self.uid, row)
        return row



def _num(q, name, default, lo, hi):
    try:
        v = float(q.get(name, default))
    except (ValueError, TypeError):
        v = default
    return min(max(v, lo), hi)


# ---------------------------------------------------------------- shops (one State per signed-in shop)
SHOPS = {}
SHOPS_LOCK = threading.Lock()
MAX_ROWS = 2_000_000


def fill_days(rows):
    """Add the days with no sales (zero units, last price carried) so quiet days count in the demand model."""
    if not rows:
        return rows
    have = {d: (p, u) for d, p, u in rows}
    first, last = min(have), max(have)
    out, price, d = [], rows[0][1], first
    while d <= last:
        if d in have:
            price, units = have[d]
        else:
            units = 0.0
        out.append((d, price, units))
        d += datetime.timedelta(days=1)
    return out


def shop_state(uid):
    with SHOPS_LOCK:
        st = SHOPS.get(uid)
        if st is None:
            st = SHOPS[uid] = build_state(uid)
        return st


def forget_shop(uid):
    with SHOPS_LOCK:
        SHOPS.pop(uid, None)


def build_state(uid):
    st = State(uid)
    raw = db.get_sales(uid)
    cfg = db.get_settings(uid)
    entered = db.get_costs(uid)
    rc = books.resolve_costs(raw, entered, float(cfg["cost_ratio"]))
    costs = {pid: dict(unit_cost=c["unit"], var_cost=c["var"], min_margin=cfg["min_margin"] / 100,
                       max_change_pct=cfg["max_change"] / 100) for pid, c in rc.items()}
    filled = {pid: fill_days(rows) for pid, rows in raw.items()}
    longest = max((len(r) for r in filled.values()), default=0)
    weekly = longest >= 24 * 7          # months of history: weekly totals are steadier than single days
    st.load_data(filled, costs, "Your shop's sales", weekly=weekly, strict=False)
    st.decisions = db.list_decisions(uid)
    st.rejected = db.list_rejections(uid)
    return st


LABELS = dict(date="date", product="product", qty="quantity", price="price per unit")


COST_NAMES = dict(
    product=("product_id", "product", "product_name", "item", "item_name", "sku", "name", "article", "category", "product_category"),
    cost=("unit_cost", "cost", "cost_price", "costprice", "cp", "purchase_price", "buying_price", "unit_cost_inr", "cost_per_unit",
          "cogs", "cost_inr", "landed_cost"),
    extra=("var_cost", "extra_cost", "extra_cost_per_unit", "variable_cost", "shipping_cost", "packaging_cost"),
)


def read_costs(uid, text):
    """Read a costs file whatever its columns are called, and match its products to the shop's own."""
    from .prepare import _norm
    text = normalize_csv_text(text)
    rows = list(csv.reader(io.StringIO(text)))
    rows = [r for r in rows if any(c.strip() for c in r)]
    if len(rows) < 2:
        raise ValueError("That costs file is empty. It needs a first row of column names, then one row per product.")
    head = [h.strip() for h in rows[0]]
    norm = [_norm(h) for h in head]

    def find(group):
        for want in COST_NAMES[group]:
            if _norm(want) in norm:
                return norm.index(_norm(want))
        return None
    pi, ci, vi = find("product"), find("cost"), find("extra")
    if pi is None or ci is None:
        if len(head) == 2:                       # a plain two column list: name, then cost
            pi, ci = 0, 1
        else:
            raise ValueError("I could not tell which column holds the product names and which holds the cost. "
                             f"Your file has: {', '.join(head)}. Keep two columns, product and cost per unit, and upload again.")
    shop = {pid.lower().strip(): pid for pid in db.get_sales(uid)}
    found, unmatched, bad = {}, [], 0
    for r in rows[1:]:
        if len(r) <= max(pi, ci):
            continue
        name = r[pi].strip()
        try:
            unit = to_number(r[ci])
            extra = to_number(r[vi]) if vi is not None and len(r) > vi and r[vi].strip() else 0.0
        except ValueError:
            bad += 1
            continue
        pid = shop.get(name.lower())
        if pid is None:
            unmatched.append(name)
        else:
            found[pid] = (unit, extra)
    if not found:
        have = ", ".join(sorted(shop.values())[:8]) or "none yet (upload your sales first)"
        raise ValueError("None of the product names in the costs file match your sales file. "
                         f"Your sales have products like: {have}. Costs file names look like: {', '.join(unmatched[:5]) or 'none'}.")
    return found, unmatched, bad


EXPENSE_AMOUNT = ("amount", "monthly", "monthly_cost", "monthly_amount", "per_month", "cost", "expense", "expenses", "value", "total",
                  "amount_inr", "inr", "rs", "price", "charges", "payment")
EXPENSE_LABEL = ("name", "item", "expense", "expense_name", "description", "particulars", "category", "head", "type", "details")
EXPENSE_EVERY = ("frequency", "period", "per", "every", "cycle", "billing")
PER_MONTH = {"day": 365 / 12, "daily": 365 / 12, "week": 52 / 12, "weekly": 52 / 12, "month": 1, "monthly": 1,
             "quarter": 1 / 3, "quarterly": 1 / 3, "year": 1 / 12, "yearly": 1 / 12, "annual": 1 / 12, "annually": 1 / 12}


def read_expenses(text):
    """Read a list of running costs (rent, salaries, electricity...) from any simple file: a name and an amount per line."""
    from .prepare import _norm
    text = normalize_csv_text(text)
    rows = [[c.strip() for c in r] for r in csv.reader(io.StringIO(text)) if any(c.strip() for c in r)]
    if not rows:
        raise ValueError("That file is empty. It needs one line per cost, for example: Rent, 25000.")

    def num(v):
        try:
            return to_number(v)
        except ValueError:
            return None
    head = [_norm(h) for h in rows[0]]
    has_header = not any(num(c) is not None for c in rows[0])
    data = rows[1:] if has_header else rows
    width = max(len(r) for r in rows)
    ai = next((head.index(_norm(n)) for n in EXPENSE_AMOUNT if has_header and _norm(n) in head), None)
    if ai is None:                               # no obvious heading: the column that is all numbers
        for i in range(width):
            vals = [r[i] for r in data if len(r) > i and r[i]]
            if vals and all(num(v) is not None for v in vals):
                ai = i
                break
    if ai is None:
        raise ValueError("I could not find the amounts. Use two columns: the name of the cost and the amount, for example Rent, 25000.")
    li = next((head.index(_norm(n)) for n in EXPENSE_LABEL if has_header and _norm(n) in head and head.index(_norm(n)) != ai), None)
    if li is None:
        li = next((i for i in range(width) if i != ai and any(len(r) > i and r[i] and num(r[i]) is None for r in data)), None)
    ei = next((head.index(_norm(n)) for n in EXPENSE_EVERY if has_header and _norm(n) in head and head.index(_norm(n)) != ai), None)
    items = []
    for n, r in enumerate(data, 1):
        if len(r) <= ai or num(r[ai]) is None:
            continue
        amount = num(r[ai])
        if amount < 0:
            continue
        mult = 1.0
        if ei is not None and len(r) > ei:
            mult = next((m for k, m in PER_MONTH.items() if k in r[ei].lower()), 1.0)
        label = r[li] if li is not None and len(r) > li and r[li] else f"Cost {n}"
        if label.lower() in ("total", "grand total", "sum"):
            continue
        items.append(dict(name=label[:60], monthly=round(amount * mult, 2)))
    if not items:
        raise ValueError("I could not read any costs from that file. Use two columns, for example: Rent, 25000.")
    return items


def save_expenses(uid, items):
    clean_items = []
    for it in items[:60]:
        name, amount = str(it.get("name") or "Cost").strip()[:60] or "Cost", float(it.get("monthly") or 0)
        if amount < 0:
            raise ValueError("Costs cannot be negative.")
        if amount:
            clean_items.append(dict(name=name, monthly=round(amount, 2)))
    db.save_settings(uid, dict(monthly_expenses=round(sum(i["monthly"] for i in clean_items), 2), expense_items=clean_items))
    forget_shop(uid)


def ingest(uid, text, filename, mapping=None):
    """Store an uploaded sales file for this shop. Days already stored are replaced by the new figures."""
    text = normalize_csv_text(text)
    header = next(csv.reader(io.StringIO(text[:20000])), [])
    names = [h.strip() for h in header if h.strip()]
    if not names:
        raise ValueError("That file looks empty. Choose the CSV file of your sales.")
    if mapping:
        cols = {k: (mapping.get(k) or None) for k in ("date", "product", "qty", "price", "total", "discount", "id")}
        bad = [v for v in cols.values() if v and v not in names]
        if bad:
            raise ValueError("One of the chosen columns is not in the file. Upload the file again.")
    elif all(c in names for c in ("date", "product_id", "price", "units")):
        cols = dict(date="date", product="product_id", price="price", qty="units", total=None, discount=None, id=None)
    else:
        cols = infer_columns(text, guess_columns(names))
    missing = [k for k in ("date", "product", "qty") if not cols.get(k)]
    if not cols.get("price") and not cols.get("total"):
        missing.append("price")
    if missing and not cols.get("date") and not cols.get("qty") and not mapping:
        try:                                                   # a costs file dropped into the sales box: use it as costs
            found, unmatched, bad = read_costs(uid, text)
        except ValueError:
            found = None
        if found:
            db.set_costs(uid, found)
            forget_shop(uid)
            return dict(ok=True, costs_loaded=dict(matched=len(found), unmatched=unmatched[:10], unreadable=bad))
    if missing:
        raise ValueError("I could not find " + ", ".join(LABELS[m] for m in missing) + " in this file. Your file has these columns: "
                         + ", ".join(names) + ". A sales file needs a date, a product, a quantity and a price (or a total).")
    by_product, stats = aggregate_daily(text, cols["date"], cols["product"], cols["price"] or "UnitPrice", cols["qty"],
                                        cols["total"] if not cols["price"] else None,
                                        discount_col=cols.get("discount") if cols["price"] else None, id_col=cols.get("id"))
    rows, outliers = [], 0
    for pid, days in by_product.items():                      # a price 20 times the usual is almost always a typing error
        med = statistics.median(p for _, p in days.values())
        for d, (u, p) in days.items():
            if med > 0 and (p > 20 * med or p < med / 20):
                outliers += 1
                continue
            rows.append((d.isoformat(), pid, round(p, 4), round(u, 4)))
    if not rows:
        raise ValueError("No usable sales rows were found. Rows with zero or negative quantity or price are ignored.")
    if len(rows) > MAX_ROWS:
        raise ValueError("That file is too large. Upload it in smaller pieces, for example one month at a time.")
    before = db.get_sales(uid)
    stored = {(d.isoformat(), pid) for pid, rs in before.items() for d, _, _ in rs}
    replaced = sum(1 for d, pid, _, _ in rows if (d, pid) in stored)
    db.upsert_sales(uid, rows)
    first, last = min(r[0] for r in rows), max(r[0] for r in rows)
    db.log_upload(uid, filename or "upload", len(rows), first, last)
    forget_shop(uid)
    return dict(ok=True, days_added=len(rows) - replaced, days_replaced=replaced, products=len({r[1] for r in rows}),
                first=first, last=last, date_format=stats["date_format"], skipped=stats["skipped"],
                unreadable=stats["unreadable"], duplicates=stats["duplicates"], outliers=outliers,
                grouped_by=cols["product"] if is_category(cols["product"]) else None,
                discount_used=bool(cols.get("discount") and cols["price"]))


def setup_view(uid):
    raw = db.get_sales(uid)
    entered = db.get_costs(uid)
    cfg = db.get_settings(uid)
    rc = books.resolve_costs(raw, entered, float(cfg["cost_ratio"]))
    prods = []
    for pid, rows in sorted(raw.items()):
        sold = [(p, u) for _, p, u in rows if u > 0]
        prods.append(dict(product_id=pid, unit_cost=rc[pid]["unit"], var_cost=rc[pid]["var"], assumed=rc[pid]["assumed"],
                          avg_price=round(sum(p * u for p, u in sold) / sum(u for _, u in sold), 2) if sold else 0,
                          days=len(sold)))
    return dict(products=prods, settings=cfg, uploads=db.list_uploads(uid))


def outlook(uid, st, min_margin, max_change):
    """Next 30 days: gross and net profit if prices are kept, against if PricePilot's prices are used."""
    cfg = db.get_settings(uid)
    data = st.products(min_margin, max_change)
    keep = use = 0.0
    rows = []
    for p in data["products"]:
        m = p["projection"]["month"]
        keep += m["keep"]["mean"]; use += m["use"]["mean"]
        rows.append(dict(product_id=p["product_id"], current_price=p["current_price"], recommended_price=p["recommended_price"],
                         keep=m["keep"]["mean"], use=m["use"]["mean"], trust=p["trust"], confidence=p["confidence"]))
    exp = float(cfg["monthly_expenses"])
    return dict(products=rows, keep_gross=keep, use_gross=use, keep_net=keep - exp, use_net=use - exp, expenses=exp,
                not_priced=data["skipped"], weekly_mode=st.weekly)


# ---------------------------------------------------------------- web
class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _send(self, code, body, ctype, extra=None, cookies=None):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        for c in cookies or []:
            self.send_header("Set-Cookie", c)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code, obj, cookies=None):
        self._send(code, json.dumps(clean(obj)).encode("utf-8"), "application/json; charset=utf-8", cookies=cookies)

    def _guard(self, fn):
        try:
            fn()
        except ValueError as e:
            self._json(400, {"error": str(e)})
        except Exception as e:  # keep the site alive and show what happened
            self._json(500, {"error": f"Something went wrong on the server: {e}"})

    # -- session
    def _token(self):
        for part in (self.headers.get("Cookie") or "").split(";"):
            k, _, v = part.strip().partition("=")
            if k == accounts.COOKIE:
                return v
        return None

    def _user(self):
        return accounts.user_from_token(self._token())

    def _cookie(self, token, clear=False):
        flags = "Path=/; HttpOnly; SameSite=Lax" + ("; Secure" if os.environ.get("PRICEPILOT_SECURE") else "")
        if clear:
            return f"{accounts.COOKIE}=; Max-Age=0; {flags}"
        return f"{accounts.COOKIE}={token}; Max-Age={accounts.SESSION_DAYS * 86400}; {flags}"

    def _need_user(self):
        user = self._user()
        if not user:
            self._json(401, {"error": "Please sign in."})
        return user

    def do_GET(self):
        url = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(url.query).items()}

        def go():
            if url.path in ("/", "/index.html"):
                with open(os.path.join(WEB_DIR, "index.html"), "rb") as f:
                    self._send(200, f.read(), "text/html; charset=utf-8")
                return
            if url.path == "/healthz":
                self._json(200, {"ok": True, "version": __version__})
                return
            if url.path == "/api/public_demo":
                self._json(200, public_demo.get())
                return
            if url.path == "/api/me":
                u = self._user()
                self._json(200, {"version": __version__, "user": None if not u else dict(email=u["email"], shop_name=u["shop_name"])})
                return
            user = self._need_user()
            if not user:
                return
            uid = user["id"]
            mm, mc = _num(q, "min_margin", 20, 0, 80), _num(q, "max_change", 5, 0.5, 25)
            if url.path == "/api/products":
                st = shop_state(uid)
                d = st.products(mm, mc)
                d["weekly_mode"] = st.weekly
                self._json(200, d)
            elif url.path == "/api/books":
                self._json(200, books.report(db.get_sales(uid), db.get_costs(uid), db.get_settings(uid)))
            elif url.path == "/api/setup":
                self._json(200, setup_view(uid))
            elif url.path == "/api/outlook":
                self._json(200, outlook(uid, shop_state(uid), mm, mc))
            elif url.path == "/api/trajectory":
                try:
                    prices = [float(x) for x in q.get("prices", "").split(",") if x.strip()]
                except ValueError:
                    raise ValueError("Prices must be numbers.")
                if not prices:
                    raise ValueError("Give at least one price.")
                self._json(200, clean(shop_state(uid).trajectory(q.get("product", ""), prices, mm, mc)))
            elif url.path == "/api/curve":
                self._json(200, clean(shop_state(uid).curve(q.get("product", ""), mm, mc)))
            elif url.path == "/api/compare":
                self._json(200, shop_state(uid).compare(q.get("product", ""), mm, mc, int(_num(q, "seeds", 12, 4, 40))))
            elif url.path == "/api/whatif":
                try:
                    price = float(q.get("price", ""))
                except ValueError:
                    raise ValueError("Type a price as a number, for example 249.")
                self._json(200, shop_state(uid).whatif(q.get("product", ""), price, mm, mc))
            elif url.path == "/api/train_status":
                self._json(200, shop_state(uid).train_status(q.get("product", "")))
            elif url.path == "/api/export":
                text = shop_state(uid).export_csv(mm, mc)
                self._send(200, text.encode("utf-8"), "text/csv; charset=utf-8",
                           {"Content-Disposition": 'attachment; filename="pricepilot_prices.csv"'})
            else:
                self._json(404, {"error": "Not found"})

        self._guard(go)

    def do_POST(self):
        def go():
            if not (self.headers.get("Content-Type") or "").startswith("application/json"):
                raise ValueError("Unsupported request.")          # blocks cross-site form posts
            size = int(self.headers.get("Content-Length") or 0)
            if size > MAX_BODY:
                raise ValueError("That file is too large (limit 120 MB). Upload it in smaller pieces.")
            try:
                body = json.loads(self.rfile.read(size) or b"{}")
            except json.JSONDecodeError:
                raise ValueError("The request was not valid JSON.")
            path = self.path
            if path == "/api/register":
                uid, tok = accounts.register(body.get("email"), body.get("password"), body.get("shop_name"))
                self._json(200, {"ok": True}, cookies=[self._cookie(tok)])
                return
            if path == "/api/login":
                uid, tok = accounts.login(body.get("email"), body.get("password"), self.client_address[0])
                self._json(200, {"ok": True}, cookies=[self._cookie(tok)])
                return
            if path == "/api/logout":
                accounts.logout(self._token())
                self._json(200, {"ok": True}, cookies=[self._cookie("", clear=True)])
                return
            user = self._need_user()
            if not user:
                return
            uid = user["id"]
            if path == "/api/upload":
                if not body.get("csv"):
                    raise ValueError("No file received.")
                self._json(200, ingest(uid, body["csv"], body.get("filename"), body.get("mapping")))
            elif path == "/api/expenses":
                save_expenses(uid, body.get("items") or [])
                self._json(200, setup_view(uid))
            elif path == "/api/expenses_csv":
                items = read_expenses(body.get("csv", ""))
                save_expenses(uid, items)
                self._json(200, setup_view(uid))
            elif path == "/api/setup":
                if "costs" in body:
                    costs = {}
                    for pid, c in (body["costs"] or {}).items():
                        unit, var = float(c.get("unit_cost")), float(c.get("var_cost") or 0)
                        if unit < 0 or var < 0:
                            raise ValueError("Costs cannot be negative.")
                        costs[str(pid)] = (unit, var)
                    db.set_costs(uid, costs)
                vals = {}
                for k, lo, hi in (("monthly_expenses", 0, 1e9), ("cost_ratio", 0.05, 0.95), ("min_margin", 0, 80), ("max_change", 0.5, 25)):
                    if k in body and body[k] not in (None, ""):
                        vals[k] = min(max(float(body[k]), lo), hi)
                if vals:
                    db.save_settings(uid, vals)
                forget_shop(uid)
                self._json(200, setup_view(uid))
            elif path == "/api/costs_csv":
                head = [h.strip() for h in next(csv.reader(io.StringIO(normalize_csv_text(body.get("csv", ""))[:20000])), [])]
                g = guess_columns(head)
                if g.get("date") and g.get("qty"):             # a sales file dropped into the costs box: use it as sales
                    self._json(200, ingest(uid, body["csv"], body.get("filename")))
                    return
                found, unmatched, bad = read_costs(uid, body.get("csv", ""))
                db.set_costs(uid, found)
                forget_shop(uid)
                out = setup_view(uid)
                out["costs_loaded"] = dict(matched=len(found), unmatched=unmatched[:10], unreadable=bad)
                self._json(200, out)
            elif path == "/api/demo":
                from .sampledata import generate_transactions
                folder = tempfile.mkdtemp()
                src = os.path.join(folder, "demo.csv")
                generate_transactions(src)
                with open(src, encoding="latin-1") as f:
                    text = f.read()
                db.clear_sales(uid)
                res = ingest(uid, text, "demo sales (made up)")
                db.save_settings(uid, dict(monthly_expenses=20000.0))
                forget_shop(uid)
                self._json(200, res)
            elif path == "/api/clear":
                db.clear_sales(uid)
                forget_shop(uid)
                self._json(200, {"ok": True})
            elif path == "/api/train":
                self._json(200, shop_state(uid).train_start(body.get("product", ""), float(body.get("min_margin", 20)),
                                                            float(body.get("max_change", 5))))
            elif path == "/api/decision":
                self._json(200, shop_state(uid).decide(body))
            else:
                self._json(404, {"error": "Not found"})

        self._guard(go)


def serve(host="127.0.0.1", port=8000, open_browser=True):
    db.init()
    httpd = ThreadingHTTPServer((host, port), Handler)
    shown = "localhost" if host in ("127.0.0.1", "0.0.0.0") else host
    url = f"http://{shown}:{port}"
    print(f"PricePilot {__version__} is running at {url}  (press Ctrl+C to stop)")
    print(f"Accounts and sales are stored in {os.path.abspath(db.DB_PATH)}")
    if open_browser and host == "127.0.0.1":
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        httpd.server_close()
