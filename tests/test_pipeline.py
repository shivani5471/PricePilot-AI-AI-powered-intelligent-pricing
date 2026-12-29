import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pricepilot.calibrate import fit_all, load_costs, load_sales
from pricepilot.recommend import recommend
from pricepilot.sampledata import generate
from pricepilot.simulate import setup


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.mkdtemp()
        cls.truth = generate(cls.dir, days=180, seed=3)
        cls.fits, cls.skipped = fit_all(load_sales(os.path.join(cls.dir, "sales.csv")))
        cls.costs = load_costs(os.path.join(cls.dir, "products.csv"))

    def test_all_products_fitted(self):
        self.assertEqual(set(self.fits), set(self.truth))
        self.assertFalse(self.skipped)

    def test_calibration_recovers_elasticity(self):
        for pid, true_e in self.truth.items():
            est = self.fits[pid].model.elasticity
            self.assertAlmostEqual(est, true_e, delta=0.6, msg=f"{pid}: true {true_e}, estimated {est:.2f}")

    def test_weekend_demand_is_higher(self):
        wd = self.fits["SHIRT"].model.weekday
        self.assertGreater(wd[5], wd[0])

    def test_recommendation_respects_guardrails(self):
        for pid, fit in self.fits.items():
            grid, guard, _ = setup(fit, self.costs[pid])
            rec = recommend(fit, self.costs[pid])
            self.assertGreaterEqual(rec["recommended_price"], guard.floor - 1e-9)
            self.assertLessEqual(abs(rec["recommended_price"] - fit.last_price), guard.max_step + 1e-9)

    def test_floor_above_current_price_is_flagged(self):
        fit = self.fits["SHIRT"]
        cost = dict(self.costs["SHIRT"], min_margin=0.55)   # floor ~527, today's price 500
        rec = recommend(fit, cost)
        _, guard, _ = setup(fit, cost)
        self.assertGreaterEqual(rec["recommended_price"], guard.floor - 1e-9)   # the floor still wins
        self.assertEqual(rec["confidence"], "low")                                # but a person must check it
        self.assertIn("beyond daily limit", rec["notes"])

    def test_expected_profit_matches_simulation(self):
        import statistics
        from pricepilot.agents import Fixed
        from pricepilot.simulate import run_once
        fit = self.fits["HEADPHONES"]
        _, _, unit_total = setup(fit, self.costs["HEADPHONES"])
        price = fit.last_price
        expected = sum(fit.model.expected_profit(price, d % 7, unit_total) for d in range(365))
        simulated = statistics.mean(run_once(Fixed(price), fit.model, unit_total, 365, s)[0] for s in range(200))
        self.assertAlmostEqual(simulated / expected, 1.0, delta=0.015)

    def test_too_little_data_is_skipped(self):
        short = {"X": [r for r in load_sales(os.path.join(self.dir, "sales.csv"))["SHIRT"]][:10]}
        fits, skipped = fit_all(short)
        self.assertIn("X", skipped)


class RealDataPathTests(unittest.TestCase):
    """The route a raw retail export takes: prepare -> validate -> train."""

    @classmethod
    def setUpClass(cls):
        from pricepilot.prepare import prepare
        from pricepilot.sampledata import generate_transactions
        cls.dir = tempfile.mkdtemp()
        cls.raw = os.path.join(cls.dir, "transactions.csv")
        generate_transactions(cls.raw)
        cls.info = prepare(cls.raw, os.path.join(cls.dir, "out"))
        cls.sales = load_sales(os.path.join(cls.dir, "out", "sales.csv"))

    def test_prepare_cleans_a_messy_export(self):
        self.assertEqual({k[0] for k in self.info["kept"]}, {"SH100", "MUG200", "PEN300"})
        self.assertEqual(self.info["date_format"], "%m/%d/%Y %H:%M")
        self.assertGreaterEqual(self.info["skipped"], 1)          # returns and the free item
        self.assertEqual(len(self.info["dropped"]), 2)            # constant-price and too-few-days products

    def test_prepare_sums_units_per_day(self):
        import datetime
        day = datetime.date(2026, 1, 5)
        shirt = {d: (p, u) for d, p, u in self.sales["SH100"]}
        self.assertGreater(shirt[day][1], 0)
        self.assertEqual(shirt[day][0], 550)

    def test_prepare_can_work_out_price_from_a_total_column(self):
        import csv
        from pricepilot.prepare import prepare
        src = os.path.join(self.dir, "with_total.csv")
        with open(self.raw, newline="", encoding="latin-1") as a, open(src, "w", newline="") as b:
            w = csv.writer(b)
            w.writerow(["Order Date", "Product", "Quantity", "Sales"])
            for r in csv.DictReader(a):
                w.writerow([r["InvoiceDate"], r["StockCode"], r["Quantity"], float(r["Quantity"]) * float(r["UnitPrice"])])
        info = prepare(src, os.path.join(self.dir, "t"), date_col="Order Date", product_col="Product", total_col="Sales")
        self.assertEqual({k[0] for k in info["kept"]}, {"SH100", "MUG200", "PEN300"})

    def test_prepare_reads_excel_files(self):
        import csv
        import openpyxl
        from pricepilot.prepare import prepare
        src = os.path.join(self.dir, "retail.xlsx")
        wb = openpyxl.Workbook()
        ws = wb.active
        import datetime as dt
        with open(self.raw, newline="", encoding="latin-1") as a:
            for i, r in enumerate(csv.reader(a)):
                if i:
                    r[3], r[5] = int(r[3]), float(r[5])
                    r[4] = dt.datetime.strptime(r[4], "%m/%d/%Y %H:%M")
                ws.append(r)
        wb.save(src)
        info = prepare(src, os.path.join(self.dir, "xl"))
        self.assertEqual({k[0] for k in info["kept"]}, {"SH100", "MUG200", "PEN300"})

    def test_weekly_mode_validates_and_fits(self):
        from pricepilot.calibrate import fit_all
        from pricepilot.validate import validate
        fits, _ = fit_all(self.sales, weekly=True)
        self.assertTrue(fits)
        for r in validate(self.sales, weekly=True):
            self.assertNotIn("error", r)

    def test_cheap_products_get_a_penny_price_grid(self):
        from pricepilot.calibrate import fit_all
        from pricepilot.simulate import setup
        cheap = {"P": [(d, round(p / 100, 2), u) for d, p, u in self.sales["PEN300"]]}     # prices around 1.20
        fit = fit_all(cheap)[0]["P"]
        grid, guard, _ = setup(fit, dict(unit_cost=0.7, var_cost=0, min_margin=0.2, max_change_pct=0.05))
        self.assertGreater(len(grid), 4)
        self.assertTrue(any(p != int(p) for p in grid))

    def test_prepare_explains_wrong_columns(self):
        from pricepilot.prepare import prepare
        with self.assertRaises(ValueError) as cm:
            prepare(self.raw, os.path.join(self.dir, "x"), date_col="Nope")
        self.assertIn("Column(s) not found", str(cm.exception))

    def test_demand_model_beats_a_simple_average_on_unseen_days(self):
        from pricepilot.validate import validate
        for r in validate(self.sales):
            self.assertGreater(r["gain_pct"], 0, r["product_id"])

    def test_q_agent_learns_to_climb_to_a_better_price(self):
        from pricepilot.demand import DemandModel
        from pricepilot.rl import train_q
        model, grid = DemandModel(), list(range(400, 701, 25))     # best price is about 565
        policy, curve, base = train_q(model, grid, 340, 0.0, 400, episodes=300, seed=0)
        prev = None
        for d in range(40):
            prev = policy.choose(d % 7, prev)
        self.assertGreaterEqual(prev, 525)
        self.assertGreater(curve[-1][1], curve[0][1])             # better than the untrained agent

    def test_q_agent_never_goes_below_the_floor(self):
        from pricepilot.demand import DemandModel
        from pricepilot.rl import train_q
        model, grid = DemandModel(), list(range(400, 701, 25))
        policy, _, _ = train_q(model, grid, 340, 450, 500, episodes=200, seed=1)
        prev = None
        for d in range(120):
            prev = policy.choose(d % 7, prev)
            self.assertGreaterEqual(prev, 450)


if __name__ == "__main__":
    unittest.main()


class MessyExportTests(unittest.TestCase):
    def test_numbers_with_currency_and_commas(self):
        from pricepilot.prepare import to_number
        self.assertEqual(to_number("₹1,575.50"), 1575.5)
        self.assertEqual(to_number("Rs. 250"), 250)
        with self.assertRaises(ValueError):
            to_number("abc")

    def test_semicolon_and_tab_files_become_comma_files(self):
        from pricepilot.prepare import normalize_csv_text
        for sep in (";", "\t"):
            out = normalize_csv_text("\ufeffdate%sproduct_id%sprice%sunits\n2026-01-05%sA%s5%s2\n" % ((sep,) * 6))
            self.assertTrue(out.startswith("date,product_id,price,units"))
