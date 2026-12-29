"""Generate a synthetic sales history with known demand, to test the pipeline."""
import csv
import datetime
import os
import random

from .demand import DemandModel

PRODUCTS = {
    # product_id: (true demand model, unit_cost, var_cost)
    "SHIRT": (DemandModel(base=30, ref_price=500, elasticity=2.5), 300, 40),
    "HEADPHONES": (DemandModel(base=12, ref_price=1500, elasticity=1.8, noise=0.12), 900, 60),
    "MUG": (DemandModel(base=40, ref_price=250, elasticity=3.2, noise=0.18), 120, 20),
}


def generate(out_dir, days=180, seed=1, start=datetime.date(2026, 1, 5)):
    """start must be a Monday. Returns the true elasticities for checking calibration."""
    os.makedirs(out_dir, exist_ok=True)
    rng = random.Random(seed)
    truth = {}
    with open(os.path.join(out_dir, "sales.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["date", "product_id", "price", "units"])
        for pid, (model, _, _) in PRODUCTS.items():
            truth[pid] = model.elasticity
            price = model.ref_price
            for day in range(days):
                if day % 7 == 0:   # the owner tries a new price each week
                    price = round(model.ref_price * rng.choice([0.9, 0.95, 1.0, 1.05, 1.1]))
                d = start + datetime.timedelta(days=day)
                units = model.sample_units(price, d.weekday(), rng)
                w.writerow([d.isoformat(), pid, price, units])
    with open(os.path.join(out_dir, "products.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["product_id", "unit_cost", "var_cost", "min_margin_pct", "max_change_pct"])
        for pid, (_, uc, vc) in PRODUCTS.items():
            w.writerow([pid, uc, vc, 20, 5])
    return truth


def generate_transactions(path, days=240, seed=5, start=datetime.date(2026, 1, 5)):
    """A messy, Online-Retail-style export (one row per invoice line) to test `prepare`.

    It includes returns, a free item, a non-UTF-8 character, a product whose price never
    changes and a product with too few sales days. `prepare` should drop the last two.
    """
    rng = random.Random(seed)
    items = {
        "SH100": (DemandModel(base=30, ref_price=500, elasticity=2.5), "Cotton shirt"),
        "MUG200": (DemandModel(base=40, ref_price=250, elasticity=3.2, noise=0.18), "Café mug"),
        "PEN300": (DemandModel(base=25, ref_price=120, elasticity=2.0), "Gel pen set"),
    }
    header = ["InvoiceNo", "StockCode", "Description", "Quantity", "InvoiceDate", "UnitPrice", "CustomerID", "Country"]
    inv = 10000

    def stamp(d):
        return f"{d.month}/{d.day}/{d.year} {rng.randint(9, 19)}:{rng.randint(0, 59):02d}"

    with open(path, "w", newline="", encoding="latin-1") as f:
        w = csv.writer(f)
        w.writerow(header)
        for pid, (model, desc) in items.items():
            price = model.ref_price
            for day in range(days):
                if day % 7 == 0:
                    price = round(model.ref_price * rng.choice([0.9, 0.95, 1.0, 1.05, 1.1]))
                d = start + datetime.timedelta(days=day)
                left = model.sample_units(price, d.weekday(), rng)
                while left > 0:
                    q = min(left, rng.randint(1, 4))
                    left -= q
                    inv += 1
                    w.writerow([inv, pid, desc, q, stamp(d), price, rng.randint(1000, 2000), "India"])
                if rng.random() < 0.02:                      # a return
                    w.writerow([f"C{inv}", pid, desc, -1, stamp(d), price, rng.randint(1000, 2000), "India"])
        w.writerow([inv + 1, "SH100", "Cotton shirt", 1, stamp(start), 0, 1500, "India"])   # free item
        for day in range(days):                                # price never changes
            inv += 1
            w.writerow([inv, "CON400", "Fixed price tin", rng.randint(5, 15), stamp(start + datetime.timedelta(days=day)), 99, 1500, "India"])
        for day in range(10):                                  # too few days
            inv += 1
            w.writerow([inv, "RARE500", "Rare item", 1, stamp(start + datetime.timedelta(days=day * 7)), 300 + day * 10, 1500, "India"])
    return items
