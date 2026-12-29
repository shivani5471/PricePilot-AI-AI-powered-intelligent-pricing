"""Profit and loss from a shop's sales, costs and expenses, with plain-language findings.

This is a management view built from sales data. It is not an audited statement: it ignores tax (GST),
stock bought but not yet sold, returns that are not in the file, and any cost the shop did not enter.
"""
import calendar
import datetime
import statistics
from collections import defaultdict

DAYS_PER_MONTH = 365.25 / 12


def inr(x, cur="₹"):
    """Indian digit grouping (1,23,456) with a minus sign in front of the symbol for losses."""
    n = int(round(abs(x)))
    s = str(n)
    if len(s) > 3:
        head, tail = s[:-3], s[-3:]
        parts = []
        while len(head) > 2:
            parts.insert(0, head[-2:])
            head = head[:-2]
        if head:
            parts.insert(0, head)
        s = ",".join(parts) + "," + tail
    return ("−" if x < 0 and n else "") + cur + s


def resolve_costs(sales, costs, cost_ratio):
    """Cost per unit for every product. Products with no entered cost get an estimate from their median price."""
    out = {}
    for pid, rows in sales.items():
        if pid in costs:
            unit, var = costs[pid]
            out[pid] = dict(total=unit + var, unit=unit, var=var, assumed=False)
        else:
            med = statistics.median(p for _, p, u in rows if u > 0) if any(u > 0 for _, _, u in rows) else 0.0
            est = round(med * cost_ratio, 2)
            out[pid] = dict(total=est, unit=est, var=0.0, assumed=True)
    return out


def _bucket():
    return dict(revenue=0.0, cogs=0.0, units=0.0)


def report(sales, costs, settings):
    cur = settings.get("currency", "₹")
    monthly_exp = float(settings.get("monthly_expenses") or 0)
    rc = resolve_costs(sales, costs, float(settings.get("cost_ratio") or 0.6))
    rows = [(d, pid, p, u) for pid, rs in sales.items() for d, p, u in rs if u > 0]
    if not rows:
        return dict(empty=True)
    first, last = min(r[0] for r in rows), max(r[0] for r in rows)
    n_days = (last - first).days + 1

    per_day, per_prod = defaultdict(_bucket), {}
    for d, pid, p, u in rows:
        c = rc[pid]["total"]
        b = per_day[d]
        b["revenue"] += p * u; b["cogs"] += c * u; b["units"] += u
        pp = per_prod.setdefault(pid, dict(product_id=pid, revenue=0.0, cogs=0.0, units=0.0, loss_days=0, loss_amount=0.0,
                                           first=d, last=d, prices=[]))
        pp["revenue"] += p * u; pp["cogs"] += c * u; pp["units"] += u
        pp["first"], pp["last"] = min(pp["first"], d), max(pp["last"], d)
        pp["prices"].append(p)
        if p < c:
            pp["loss_days"] += 1
            pp["loss_amount"] += (p - c) * u

    rev = sum(b["revenue"] for b in per_day.values())
    cogs = sum(b["cogs"] for b in per_day.values())
    gross = rev - cogs
    expenses = monthly_exp * n_days / DAYS_PER_MONTH
    net = gross - expenses
    daily_exp = monthly_exp / DAYS_PER_MONTH

    def pack(rev_, cogs_, units_, exp_):
        return dict(revenue=round(rev_, 2), cogs=round(cogs_, 2), gross=round(rev_ - cogs_, 2), units=round(units_, 1),
                    expenses=round(exp_, 2), net=round(rev_ - cogs_ - exp_, 2),
                    margin_pct=round(100 * (rev_ - cogs_) / rev_, 1) if rev_ else 0.0)

    weeks = defaultdict(_bucket)
    for d, b in per_day.items():
        w = weeks[d - datetime.timedelta(days=d.weekday())]
        for k in b:
            w[k] += b[k]
    weekly = []
    for ws in sorted(weeks):
        covered = (min(ws + datetime.timedelta(days=6), last) - max(ws, first)).days + 1
        weekly.append(dict(week_start=ws.isoformat(), days=covered, **pack(weeks[ws]["revenue"], weeks[ws]["cogs"], weeks[ws]["units"], daily_exp * covered)))

    months = defaultdict(_bucket)
    for d, b in per_day.items():
        m = months[(d.year, d.month)]
        for k in b:
            m[k] += b[k]
    monthly = []
    for (y, mo) in sorted(months):
        ms, me = datetime.date(y, mo, 1), datetime.date(y, mo, calendar.monthrange(y, mo)[1])
        covered = (min(me, last) - max(ms, first)).days + 1
        exp_ = monthly_exp * covered / calendar.monthrange(y, mo)[1]
        monthly.append(dict(month=f"{y}-{mo:02d}", partial=covered < calendar.monthrange(y, mo)[1],
                            **pack(months[(y, mo)]["revenue"], months[(y, mo)]["cogs"], months[(y, mo)]["units"], exp_)))

    products = []
    for pid, pp in per_prod.items():
        g = pp["revenue"] - pp["cogs"]
        products.append(dict(product_id=pid, revenue=round(pp["revenue"], 2), units=round(pp["units"], 1),
                             gross=round(g, 2), margin_pct=round(100 * g / pp["revenue"], 1) if pp["revenue"] else 0.0,
                             avg_price=round(pp["revenue"] / pp["units"], 2), unit_cost=round(rc[pid]["total"], 2),
                             cost_assumed=rc[pid]["assumed"], loss_days=pp["loss_days"], loss_amount=round(pp["loss_amount"], 2),
                             share_of_gross=round(100 * g / gross, 1) if gross > 0 else 0.0,
                             last_sale=pp["last"].isoformat()))
    products.sort(key=lambda p: -p["gross"])

    def window(end, days):
        a, b = end - datetime.timedelta(days=days - 1), end
        r = c = 0.0
        for d, bk in per_day.items():
            if a <= d <= b:
                r += bk["revenue"]; c += bk["cogs"]
        return r, c

    r7, c7 = window(last, 7)
    p7, pc7 = window(last - datetime.timedelta(days=7), 7)
    have_prev = n_days >= 14
    trend = dict(have_prev=have_prev, revenue=round(r7, 2), gross=round(r7 - c7, 2),
                 prev_revenue=round(p7, 2), prev_gross=round(p7 - pc7, 2))

    breakeven = None
    if monthly_exp > 0 and rev > 0 and gross > 0:
        breakeven = round(monthly_exp / (gross / rev), 2)       # revenue per month at today's margin

    totals = pack(rev, cogs, sum(b["units"] for b in per_day.values()), expenses)

    # profit by weekday: which days of the week earn the money
    names = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    wd = [dict(day=n, revenue=0.0, gross=0.0, units=0.0, dates=set()) for n in names]
    for d, b in per_day.items():
        x = wd[d.weekday()]
        x["revenue"] += b["revenue"]; x["gross"] += b["revenue"] - b["cogs"]; x["units"] += b["units"]; x["dates"].add(d)
    weekday = [dict(day=x["day"], gross_per_day=round(x["gross"] / len(x["dates"]), 2) if x["dates"] else 0.0,
                    units_per_day=round(x["units"] / len(x["dates"]), 1) if x["dates"] else 0.0,
                    days_seen=len(x["dates"])) for x in wd]

    # shop health: four plain checks, 25 points each
    health = _health(totals, products, weekly, monthly_exp)
    insights = _insights(cur, totals, products, trend, monthly_exp, breakeven, last, n_days)
    return dict(empty=False, currency=cur, first=first.isoformat(), last=last.isoformat(), days=n_days,
                totals=totals, weekly=weekly[-52:], monthly=monthly[-24:], products=products, trend=trend,
                weekday=weekday, health=health, expense_items=list(settings.get("expense_items") or []),
                breakeven_monthly_revenue=breakeven, monthly_expenses=monthly_exp, insights=insights,
                assumed_costs=sum(1 for p in products if p["cost_assumed"]),
                disclaimer="A management view from your sales data, not an audited statement. It leaves out GST and other taxes, "
                           "stock bought but not yet sold, returns missing from your file, and any cost you have not entered.")


def _insights(cur, t, products, trend, monthly_exp, breakeven, last, n_days):
    out = []
    add = lambda level, text: out.append(dict(level=level, text=text))
    if t["net"] >= 0:
        add("good", f"Over these {n_days} days you sold {inr(t['revenue'], cur)}, spent {inr(t['cogs'], cur)} on the goods, "
                    f"and kept a gross profit of {inr(t['gross'], cur)} ({t['margin_pct']}% of sales)."
                    + (f" After {inr(t['expenses'], cur)} of running costs, the net profit is {inr(t['net'], cur)}." if monthly_exp else ""))
    else:
        add("bad", f"Over these {n_days} days you sold {inr(t['revenue'], cur)} and the goods cost {inr(t['cogs'], cur)}, "
                   f"a gross profit of {inr(t['gross'], cur)}. After {inr(t['expenses'], cur)} of running costs, you made a "
                   f"loss of {inr(-t['net'], cur)}.")
    if not monthly_exp:
        add("info", "You have not entered monthly running costs (rent, salaries, electricity). Until you do, the net profit shown "
                    "equals the gross profit, which is higher than what you really keep.")
    elif breakeven:
        add("info", f"At your current margin you need about {inr(breakeven, cur)} of sales each month just to cover your running costs.")
    if t["margin_pct"] < 10:
        add("warn", f"Your gross margin is {t['margin_pct']}%, which is thin. A small cost increase or discount could turn sales into a loss.")
    losers = [p for p in products if p["gross"] < 0]
    if losers:
        names = ", ".join(p["product_id"] for p in losers[:5])
        add("bad", f"{len(losers)} product(s) lost money overall ({names}): you paid more for them than you earned. "
                   f"Together they lost {inr(-sum(p['gross'] for p in losers), cur)}. Raise their price or stop stocking them.")
    below = [p for p in products if p["loss_days"] > 0 and p["gross"] >= 0]
    if below:
        names = ", ".join(f"{p['product_id']} ({p['loss_days']} days)" for p in below[:5])
        add("warn", f"Some products were sold below cost on some days: {names}. That usually means a discount went too deep.")
    low = [p for p in products if 0 <= p["margin_pct"] < 10 and p["gross"] >= 0 and p["revenue"] >= 0.03 * t["revenue"]]
    if low:
        add("warn", "Low-margin products that still take a big share of your sales: " + ", ".join(p["product_id"] for p in low[:5]) + ".")
    if t["gross"] > 0 and len(products) >= 4:
        top = products[:3]
        share = sum(p["gross"] for p in top) / t["gross"] * 100
        if share >= 60:
            add("info", f"Your top 3 products ({', '.join(p['product_id'] for p in top)}) bring {share:.0f}% of your gross profit. "
                        "If one of them runs out or a competitor undercuts it, your profit drops sharply.")
    if trend["have_prev"] and trend["prev_revenue"] > 0:
        chg = 100 * (trend["revenue"] - trend["prev_revenue"]) / trend["prev_revenue"]
        gchg = 100 * (trend["gross"] - trend["prev_gross"]) / trend["prev_gross"] if trend["prev_gross"] > 0 else None
        lvl = "bad" if chg <= -15 else "good" if chg >= 10 else "info"
        add(lvl, f"Last 7 days: sales of {inr(trend['revenue'], cur)}, {'up' if chg >= 0 else 'down'} {abs(chg):.0f}% on the 7 days before"
                 + (f"; gross profit {'up' if gchg >= 0 else 'down'} {abs(gchg):.0f}%." if gchg is not None else "."))
    stopped = [p for p in products if (last - datetime.date.fromisoformat(p["last_sale"])).days >= 28 and n_days >= 56]
    if stopped:
        add("warn", "No sales for 4 weeks or more: " + ", ".join(p["product_id"] for p in stopped[:6])
            + ". Check whether this is dead stock tying up your cash.")
    est = sum(1 for p in products if p["cost_assumed"])
    if est:
        add("info", f"{est} product(s) use an estimated cost, so their profit is approximate. Enter the real costs on the Setup page.")
    return out


def _health(totals, products, weekly, monthly_exp):
    """A 0 to 100 score from four checks a shop owner can understand. Each check is worth up to 25 points."""
    checks = []

    m = totals["margin_pct"]
    pts = 25 if m >= 35 else 18 if m >= 25 else 10 if m >= 15 else 4 if m > 0 else 0
    checks.append(dict(name="Margin on each sale", points=pts, detail=f"You keep {m}% of sales after the cost of goods."))

    n = len(products)
    losers = [p for p in products if p["gross"] < 0]
    pts = 25 if not losers else max(0, 25 - round(25 * len(losers) / max(n, 1) * 2))
    checks.append(dict(name="No product loses money", points=pts,
                       detail="Every product earns a gross profit." if not losers else
                       f"{len(losers)} of {n} products lose money on every sale on average."))

    top = max((p["share_of_gross"] for p in products), default=0)
    pts = 25 if top <= 40 else 18 if top <= 60 else 10 if top <= 80 else 4
    checks.append(dict(name="Not relying on one product", points=pts,
                       detail=f"Your best product brings {top:.0f}% of gross profit." if products else "No products yet."))

    full = [w for w in weekly if w["days"] >= 7]
    if len(full) >= 4:
        good = sum(1 for w in full[-8:] if w["net"] > 0 or (monthly_exp == 0 and w["gross"] > 0))
        k = len(full[-8:])
        pts = round(25 * good / k)
        checks.append(dict(name="Weeks that make money", points=pts,
                           detail=f"{good} of your last {k} full weeks ended in profit."))
    else:
        checks.append(dict(name="Weeks that make money", points=12,
                           detail="Upload at least four full weeks to score this check."))

    score = sum(c["points"] for c in checks)
    label = "Strong" if score >= 80 else "Healthy" if score >= 60 else "Needs attention" if score >= 40 else "At risk"
    return dict(score=score, label=label, checks=checks)
