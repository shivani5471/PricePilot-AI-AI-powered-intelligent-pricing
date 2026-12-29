"""Turn a raw retail export into PricePilot's daily sales.csv and products.csv.

Works with transaction-style files (one row per sale, like the UCI "Online Retail" data on Kaggle)
and with files that are already one row per product per day.
"""
import csv
import datetime
import io
import os
import re
import statistics
from collections import defaultdict

DATE_FORMATS = [
    "%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%d", "%m/%d/%Y %H:%M", "%d/%m/%Y %H:%M",
    "%m/%d/%Y %H:%M:%S", "%d/%m/%Y %H:%M:%S", "%m/%d/%Y", "%d/%m/%Y", "%Y/%m/%d", "%d-%m-%Y %H:%M", "%d-%m-%Y",
]


def normalize_csv_text(text):
    """Make a pasted/uploaded export readable: drop the BOM and NUL bytes, and turn a tab or
    semicolon separated file (common from Excel) into a comma separated one."""
    text = (text or "").lstrip("\ufeff").replace("\x00", "")
    head = text[:20000].split("\n", 1)[0]
    counts = {d: head.count(d) for d in (",", ";", "\t", "|")}
    best = max(counts, key=counts.get)
    if best == "," or counts[best] == counts[","]:
        # "Rent;25,000": a comma that sits inside amounts like 25,000 is a thousands mark, not a separator
        lines = [l for l in text[:20000].split("\n") if l.strip()][:20]
        thousands = lines and all(re.search(r"\d,\d{3}(?!\d)", l) for l in lines[1:] or lines)
        others = {d: c for d, c in counts.items() if d != "," and c > 0}
        if thousands and others and counts[","] <= max(others.values()):
            best = max(others, key=others.get)
    if best != "," and counts[best] >= counts[","]:
        out = io.StringIO()
        w = csv.writer(out, lineterminator="\n")
        for row in csv.reader(io.StringIO(text), delimiter=best):
            w.writerow(row)
        return out.getvalue()
    return text


def to_number(value):
    """'Rs. 1,575.50', '₹1575', '1 575' and '(20)' all become numbers; blank or text raises ValueError."""
    if value is None:
        raise ValueError("empty")
    s = str(value).strip()
    neg = s.startswith("(") and s.endswith(")")
    s = re.sub(r"(?i)rs\.?|inr|usd|eur|[₹$€£\s,()]", "", s)
    n = float(s)
    return -n if neg else n


def _read_xlsx(path):
    try:
        import openpyxl
    except ImportError:
        raise ValueError("This is an Excel file. Either run  pip install openpyxl  and try again, "
                         "or open it in Excel and use File > Save As > CSV.")
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    out = io.StringIO()
    w = csv.writer(out)
    for row in wb.worksheets[0].iter_rows(values_only=True):
        w.writerow(["" if v is None else (v.strftime("%Y-%m-%d %H:%M:%S") if hasattr(v, "strftime") else v) for v in row])
    return out.getvalue()


def _read_text(path):
    if path.lower().endswith((".xlsx", ".xlsm")):
        return _read_xlsx(path)
    with open(path, "rb") as f:
        raw = f.read()
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return raw.decode("latin-1")      # many retail exports are not UTF-8


def _detect_format(samples):
    """Pick the first date format that reads every sample. A file where every date is ambiguous
    (all day numbers 12 or below) is read as day/month, the common order in India and the UK."""
    samples = [s.strip() for s in samples if s and s.strip()]
    ok = []
    for fmt in DATE_FORMATS:
        try:
            for s in samples:
                datetime.datetime.strptime(s, fmt)
            ok.append(fmt)
        except ValueError:
            continue
    if not ok:
        raise ValueError("Could not read the dates. Pass the format with --date-format, for example \"%d/%m/%Y\".")
    for fmt in ok:                      # day-first formats win when both orders fit
        if fmt.startswith("%d/") or fmt.startswith("%d-"):
            return fmt
    return ok[0]


GUESS = dict(
    date=["InvoiceDate", "Order Date", "Order_Date", "OrderDate", "timestamp", "date", "Date", "Invoice Date"],
    product=["StockCode", "Product ID", "Product_ID", "ProductID", "product_id", "SKU", "sku", "Item", "Product",
             "Product Name", "Product_Name", "product_name", "Item Name", "Sub_Category", "Sub-Category", "Product Category", "Category", "category"],
    qty=["Quantity", "quantity", "qty", "Qty", "units", "Units", "Units Sold"],
    price=["UnitPrice", "Unit Price", "unit_price", "unit_price_inr", "Price", "price"],
    total=["Sales", "sales", "Amount", "Total", "total_amount", "Total Amount", "revenue_inr", "Revenue"],
    discount=["discount_pct", "Discount", "discount", "Discount %", "discount_percent"],
    id=["transaction_id", "Transaction ID", "TransactionID", "Row_ID", "Row ID", "order_line_id"],
)
CATEGORY_LIKE = {"Sub_Category", "Sub-Category", "Category", "category"}


def _norm(name):
    return "".join(ch if ch.isalnum() else "_" for ch in name.strip().lower()).strip("_")


def is_category(name):
    return _norm(name or "") in {"sub_category", "category", "product_category"}


def guess_columns(names):
    """Match column names ignoring capital letters, spaces, hyphens and underscores."""
    by_norm = {}
    for n in names:
        by_norm.setdefault(_norm(n), n)
    return {key: next((by_norm[_norm(o)] for o in options if _norm(o) in by_norm), None) for key, options in GUESS.items()}


def infer_columns(text, cols):
    """Fill in columns whose names were not recognised by looking at what the values are:
    dates read as dates, small whole numbers as quantities, other numbers as prices, text with repeats as products."""
    text = normalize_csv_text(text)
    reader = csv.DictReader(io.StringIO(text))
    names = [n.strip() for n in (reader.fieldnames or [])]
    reader.fieldnames = names
    rows = []
    for r in reader:
        rows.append(r)
        if len(rows) >= 400:
            break
    if not rows:
        return cols
    cols = dict(cols)
    used = {v for v in cols.values() if v}
    vals = {n: [(r.get(n) or "").strip() for r in rows if (r.get(n) or "").strip()] for n in names}

    def numeric(n):
        out = []
        for v in vals[n]:
            try:
                out.append(to_number(v))
            except ValueError:
                return None
        return out if len(out) >= max(3, len(rows) // 2) else None

    def is_date(n):
        sample = vals[n][:200]
        if len(sample) < 3 or numeric(n) is not None and all(abs(x) < 1e6 for x in numeric(n)):
            return False
        try:
            _detect_format(sample)
            return True
        except ValueError:
            return False

    free = lambda: [n for n in names if n not in used]
    if not cols.get("date"):
        for n in free():
            if is_date(n):
                cols["date"] = n; used.add(n); break
    nums = {n: numeric(n) for n in free() if n not in {cols.get("date")}}
    nums = {n: v for n, v in nums.items() if v and all(x > 0 for x in v[: len(v)]) or v and sum(1 for x in v if x > 0) > 0.8 * len(v)}
    idlike = lambda n: "id" in _norm(n).split("_") or _norm(n).endswith("id")
    if not cols.get("qty"):
        cand = [n for n, v in nums.items() if not idlike(n) and all(float(x).is_integer() for x in v) and sorted(v)[len(v) // 2] <= 100]
        if cand:
            cols["qty"] = min(cand, key=lambda n: sorted(nums[n])[len(nums[n]) // 2]); used.add(cols["qty"]); nums.pop(cols["qty"])
    left = {n: v for n, v in nums.items() if n not in used and not idlike(n)}
    if not cols.get("price") and not cols.get("total") and left:
        order = sorted(left, key=lambda n: sorted(left[n])[len(left[n]) // 2])
        cols["price"] = order[0]; used.add(order[0])
        if len(order) > 1 and not cols.get("total"):
            cols["total"] = order[-1]; used.add(order[-1])
    if cols.get("price") and not cols.get("total") and cols.get("qty") and cols["price"] in names:
        xs, ys = [], []
        for r in rows:                      # a column that rises with the quantity is a line total, not a unit price
            try:
                xs.append(to_number(r[cols["qty"]])); ys.append(to_number(r[cols["price"]]))
            except (ValueError, KeyError, TypeError):
                pass
        if len(xs) > 5:
            mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
            sx = sum((a - mx) ** 2 for a in xs) ** 0.5; sy = sum((b - my) ** 2 for b in ys) ** 0.5
            if sx and sy and sum((a - mx) * (b - my) for a, b in zip(xs, ys)) / (sx * sy) > 0.9:
                cols["total"], cols["price"] = cols["price"], None
    elif not cols.get("price") and cols.get("total") and left:
        cols["price"] = min(left, key=lambda n: sorted(left[n])[len(left[n]) // 2]); used.add(cols["price"])
    if not cols.get("product"):
        best = None
        for n in free():
            v = vals[n]
            if not v or numeric(n) is not None or n == cols.get("date"):
                continue
            distinct = len(set(v))
            if 1 < distinct <= max(2, 0.5 * len(v)):
                if best is None or distinct > best[1]:
                    best = (n, distinct)
        if best:
            cols["product"] = best[0]
    return cols


def aggregate_daily(text, date_col, product_col, price_col, qty_col, total_col=None, date_format=None,
                    discount_col=None, id_col=None):
    """Sum a sales export into {product: {date: (units, average price paid)}}. Returns (by_product, stats)."""
    text = normalize_csv_text(text)
    reader = csv.DictReader(io.StringIO(text))
    names = [n.strip() for n in (reader.fieldnames or [])]
    reader.fieldnames = names
    wanted = [date_col, product_col, qty_col] + ([total_col] if total_col else [price_col])
    missing = [c for c in wanted if c not in names]
    if missing:
        raise ValueError(f"Column(s) not found: {', '.join(missing)}. Your file has: {', '.join(names)}. "
                         "Use --date-col, --product-col, --price-col (or --total-col) and --qty-col to name the right ones.")
    rows = list(reader)
    if not rows:
        raise ValueError("The file has no rows.")
    distinct = list({r[date_col] for r in rows if r.get(date_col)})[:5000]
    fmt = date_format or _detect_format(distinct)

    as_fraction = False
    if discount_col:                                  # 0.2 means 20% in some files, 20 in others
        vals = []
        for r in rows:
            try:
                vals.append(to_number(r[discount_col]))
            except (ValueError, TypeError, KeyError):
                pass
        as_fraction = bool(vals) and max(vals) <= 1 and "pct" not in discount_col.lower() and "%" not in discount_col

    daily = defaultdict(lambda: [0.0, 0.0])          # (product, date) -> [units, revenue]
    unreadable = skipped = duplicates = 0
    seen = set()
    for r in rows:
        if id_col and r.get(id_col):                  # the same transaction listed twice is one sale
            key = tuple(r.values())
            if key in seen:
                duplicates += 1
                continue
            seen.add(key)
        try:
            d = datetime.datetime.strptime(r[date_col].strip(), fmt).date()
            q = to_number(r[qty_col])
            p = to_number(r[total_col]) / q if total_col else to_number(r[price_col])
            if discount_col and not total_col:
                dv = to_number(r.get(discount_col) or 0)
                p *= 1 - (dv if as_fraction else dv / 100)    # the price actually paid after discount
        except (ValueError, AttributeError, TypeError, ZeroDivisionError):
            unreadable += 1
            continue
        if q <= 0 or p <= 0:                         # returns, cancellations, free items
            skipped += 1
            continue
        a = daily[(r[product_col].strip(), d)]
        a[0] += q
        a[1] += q * p
    by_product = defaultdict(dict)
    for (pid, d), (units, revenue) in daily.items():
        by_product[pid][d] = (units, revenue / units)    # average price paid that day
    return by_product, dict(date_format=fmt, rows=len(rows), unreadable=unreadable, skipped=skipped, duplicates=duplicates)


def prepare(src, out_dir, date_col="InvoiceDate", product_col="StockCode", price_col="UnitPrice",
            qty_col="Quantity", date_format=None, top=10, min_days=60, cost_ratio=0.6, total_col=None):
    """If total_col is given (the amount paid for the line, e.g. Superstore's Sales), the unit price
    is worked out as total / quantity and price_col is not needed."""
    by_product, stats = aggregate_daily(_read_text(src), date_col, product_col, price_col, qty_col, total_col, date_format)
    fmt, rows, unreadable, skipped = stats["date_format"], stats["rows"], stats["unreadable"], stats["skipped"]

    eligible, dropped = [], defaultdict(int)
    for pid, days in by_product.items():
        prices = [round(v[1], 2) for v in days.values()]
        if len(days) < min_days:
            dropped[f"fewer than {min_days} days with sales"] += 1
        elif len(set(prices)) < 4 or statistics.pstdev(prices) / statistics.mean(prices) < 0.03:
            dropped["price almost never changes, so price sensitivity cannot be measured"] += 1
        else:
            eligible.append((len(days), pid))
    eligible.sort(reverse=True)
    keep = [pid for _, pid in eligible[:top]]
    if not keep:
        why = "; ".join(f"{n} product(s): {k}" for k, n in dropped.items()) or "no sales rows could be read"
        raise ValueError(f"No product has enough usable history. Dropped: {why}. "
                         "Try a smaller --min-days, or a file with more days or more price changes.")

    os.makedirs(out_dir, exist_ok=True)
    kept_info = []
    with open(os.path.join(out_dir, "sales.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["date", "product_id", "price", "units"])
        for pid in keep:
            days = by_product[pid]
            first, last = min(days), max(days)
            price = days[first][1]
            d = first
            while d <= last:
                if d in days:
                    units, price = days[d]
                else:
                    units = 0                         # no sales that day; keep the last price
                w.writerow([d.isoformat(), pid, round(price, 2), round(units, 2)])
                d += datetime.timedelta(days=1)
            med = statistics.median(v[1] for v in days.values())
            kept_info.append((pid, len(days), (last - first).days + 1, med, round(med * cost_ratio, 2)))
    with open(os.path.join(out_dir, "products.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["product_id", "unit_cost", "var_cost", "min_margin_pct", "max_change_pct"])
        for pid, _, _, _, cost in kept_info:
            w.writerow([pid, cost, 0, 20, 5])
    return dict(date_format=fmt, rows=rows, unreadable=unreadable, skipped=skipped,
                products_total=len(by_product), kept=kept_info, dropped=dict(dropped), cost_ratio=cost_ratio)
