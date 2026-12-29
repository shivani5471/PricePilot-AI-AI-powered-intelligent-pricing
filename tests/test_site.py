import http.client
import json
import os
import sys
import tempfile
import threading
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["PRICEPILOT_DB"] = os.path.join(tempfile.mkdtemp(), "test.db")

from http.server import ThreadingHTTPServer

from pricepilot import books, db, server
from pricepilot.sampledata import generate_transactions


class Client:
    def __init__(self, port):
        self.port, self.cookie = port, None

    def call(self, method, path, body=None):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=120)
        headers = {"Content-Type": "application/json"}
        if self.cookie:
            headers["Cookie"] = self.cookie
        c.request(method, path, json.dumps(body) if body is not None else None, headers)
        r = c.getresponse()
        data = r.read()
        sc = r.getheader("Set-Cookie")
        if sc and "Max-Age=0" not in sc:
            self.cookie = sc.split(";")[0]
        elif sc:
            self.cookie = None
        try:
            return r.status, json.loads(data)
        except ValueError:
            return r.status, data


class SiteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        db.init()
        cls.httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
        cls.port = cls.httpd.server_address[1]
        threading.Thread(target=cls.httpd.serve_forever, daemon=True).start()
        path = os.path.join(tempfile.mkdtemp(), "shop.csv")
        generate_transactions(path)
        with open(path, encoding="latin-1") as f:
            cls.csv = f.read()

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()

    def test_everything_needs_a_login(self):
        st, body = Client(self.port).call("GET", "/api/books")
        self.assertEqual(st, 401)

    def test_full_journey_and_isolation(self):
        a = Client(self.port)
        self.assertEqual(a.call("POST", "/api/register", dict(email="a@shop.in", password="longpassword", shop_name="Asha"))[0], 200)
        st, up = a.call("POST", "/api/upload", dict(csv=self.csv, filename="week.csv"))
        self.assertEqual(st, 200, up)
        self.assertGreater(up["days_added"], 100)
        st, again = a.call("POST", "/api/upload", dict(csv=self.csv, filename="week.csv"))
        self.assertEqual(again["days_added"], 0)                      # same days are replaced, not doubled
        self.assertEqual(again["days_replaced"], up["days_added"])

        st, bk = a.call("GET", "/api/books")
        self.assertFalse(bk["empty"])
        t = bk["totals"]
        self.assertAlmostEqual(t["revenue"] - t["cogs"], t["gross"], places=1)
        self.assertGreater(bk["assumed_costs"], 0)                    # no costs entered yet

        st, su = a.call("POST", "/api/setup", dict(monthly_expenses=30000, costs={"MUG200": dict(unit_cost=100, var_cost=10)}))
        self.assertEqual(st, 200)
        st, bk2 = a.call("GET", "/api/books")
        self.assertGreater(bk2["totals"]["expenses"], 0)
        self.assertEqual(bk2["assumed_costs"], bk["assumed_costs"] - 1)

        st, pr = a.call("GET", "/api/products")
        self.assertEqual(st, 200)
        self.assertEqual(len(pr["products"]), 3)
        st, ol = a.call("GET", "/api/outlook")
        self.assertEqual(st, 200)
        self.assertAlmostEqual(ol["keep_net"], ol["keep_gross"] - 30000, places=0)

        b = Client(self.port)                                         # a second shop sees nothing of the first
        b.call("POST", "/api/register", dict(email="b@shop.in", password="longpassword", shop_name="Bala"))
        self.assertTrue(b.call("GET", "/api/books")[1]["empty"])
        self.assertEqual(b.call("GET", "/api/products")[1]["products"], [])

    def test_login_and_logout(self):
        c = Client(self.port)
        c.call("POST", "/api/register", dict(email="c@shop.in", password="longpassword", shop_name="Chitra"))
        c.call("POST", "/api/logout", {})
        self.assertEqual(c.call("GET", "/api/me")[1]["user"], None)
        self.assertEqual(c.call("POST", "/api/login", dict(email="c@shop.in", password="wrong-password"))[0], 400)
        self.assertEqual(c.call("POST", "/api/login", dict(email="c@shop.in", password="longpassword"))[0], 200)
        self.assertEqual(c.call("GET", "/api/me")[1]["user"]["shop_name"], "Chitra")

    def test_bad_upload_explains_itself(self):
        c = Client(self.port)
        c.call("POST", "/api/register", dict(email="d@shop.in", password="longpassword", shop_name="Dev"))
        st, body = c.call("POST", "/api/upload", dict(csv="name,city\nx,y\n"))
        self.assertEqual(st, 400)                          # a plain message, never a column picker
        self.assertIn("Your file has these columns: name, city", body["error"])
        self.assertNotIn("columns", body)

    def test_unusual_column_names_are_worked_out_from_the_values(self):
        c = Client(self.port)
        c.call("POST", "/api/register", dict(email="g@shop.in", password="longpassword", shop_name="Gita"))
        rows = "".join(f"{d % 27 + 1:02d}/03/2026,Item{d % 3},{d % 4 + 1},{[250, 260, 270][d % 3]},ORD{d}\n" for d in range(90))
        st, r = c.call("POST", "/api/upload", dict(csv="Sold On,Thing,Pcs,Rate,Order No\n" + rows, filename="odd.csv"))
        self.assertEqual(st, 200, r)
        self.assertEqual(r["products"], 3)

    def test_common_column_names_are_found_whatever_the_capitals(self):
        c = Client(self.port)
        c.call("POST", "/api/register", dict(email="f@shop.in", password="longpassword", shop_name="Farah"))
        text = ("transaction_id,date,customer_id,gender,age,product,product_category,quantity,price,total_amount\n"
                "1,2024-01-05,C1,F,30,Notebook,Stationery,2,50,100\n2,2024-01-06,C2,M,40,Notebook,Stationery,1,55,55\n"
                "3,2024-01-06,C3,F,22,Pen,Stationery,4,10,40\n")
        st, r = c.call("POST", "/api/upload", dict(csv=text, filename="shop.csv"))
        self.assertEqual(st, 200, r)
        self.assertIsNone(r["grouped_by"])               # a real product column was found
        self.assertEqual(r["products"], 2)

    def test_file_without_product_column_groups_by_category_and_handles_discounts(self):
        c = Client(self.port)
        c.call("POST", "/api/register", dict(email="e@shop.in", password="longpassword", shop_name="Esha"))
        text = ("transaction_id,timestamp,category,unit_price_inr,quantity,discount_pct\n"
                "T1,2024-01-05 10:00:00,Books,100,2,10\nT1,2024-01-05 10:00:00,Books,100,2,10\n"
                "T2,2024-01-06 11:00:00,Books,100,1,0\nT3,2024-01-06 12:00:00,Toys,900000,1,0\n"
                "T4,2024-01-06 12:30:00,Toys,500,1,0\nT5,2024-01-07 12:30:00,Toys,520,1,0\n"
                "T6,2024-01-08 12:30:00,Toys,510,0,0\n")
        st, r = c.call("POST", "/api/upload", dict(csv=text, filename="odd.csv"))
        self.assertEqual(st, 200, r)
        self.assertEqual(r["grouped_by"], "category")
        self.assertEqual(r["duplicates"], 1)             # T1 listed twice
        self.assertTrue(r["discount_used"])
        self.assertEqual(r["outliers"], 1)               # the 900000 price is a typo
        bk = c.call("GET", "/api/books")[1]
        books_row = next(p for p in bk["products"] if p["product_id"] == "Books")
        self.assertEqual(books_row["units"], 3)
        self.assertAlmostEqual(books_row["revenue"], 2 * 90 + 100)


class BooksTests(unittest.TestCase):
    def test_profit_and_loss_numbers(self):
        import datetime as dt
        d0 = dt.date(2026, 1, 5)
        sales = {"A": [(d0 + dt.timedelta(days=i), 100, 10) for i in range(28)],
                 "B": [(d0 + dt.timedelta(days=i), 50, 4) for i in range(28)]}
        r = books.report(sales, {"A": (60, 0), "B": (60, 0)}, dict(monthly_expenses=0, cost_ratio=0.6))
        self.assertEqual(r["totals"]["revenue"], 28 * 1200)
        self.assertEqual(r["totals"]["gross"], 28 * 360)
        self.assertTrue(any("lost money" in i["text"] for i in r["insights"]))     # B is sold below cost
        self.assertEqual(books.inr(1234567), "₹12,34,567")


if __name__ == "__main__":
    unittest.main()


class HomePageTests(unittest.TestCase):
    def test_public_demo_is_real_and_needs_no_login(self):
        from pricepilot import public_demo
        d = public_demo.get()
        self.assertEqual(len(d["fixed"]["prices"]), d["days"])
        self.assertEqual([r["practice"] for r in d["runs"]], list(public_demo.PRACTICE))
        self.assertTrue(all(len(r["cum"]) == d["days"] for r in d["runs"]))
        self.assertIn(d["start_price"], [c["price"] for c in d["curve"]])
        self.assertTrue(0 <= d["sample"]["health"]["score"] <= 100)

    def test_health_and_weekday_in_books(self):
        from pricepilot import books
        import datetime
        rows = [(datetime.date(2026, 1, 5) + datetime.timedelta(days=i), 10.0, 3) for i in range(60)]
        r = books.report({"A": rows}, {}, dict(monthly_expenses=0, cost_ratio=0.6))
        self.assertEqual(len(r["weekday"]), 7)
        self.assertEqual(len(r["health"]["checks"]), 4)
        self.assertTrue(all(0 <= c["points"] <= 25 for c in r["health"]["checks"]))


class CostsFileTests(unittest.TestCase):
    def test_costs_with_any_column_names(self):
        import tempfile as _t
        os.environ["PRICEPILOT_DB"] = os.path.join(_t.mkdtemp(), "c.db")
        from pricepilot import db, server
        import importlib
        importlib.reload(db)
        db.init()
        uid, _tok = __import__("pricepilot.accounts", fromlist=["x"]).register("c@d.com", "password123", "S")
        import datetime
        db.upsert_sales(uid, [(datetime.date(2026, 1, 1), "Shirt", 300.0, 2), (datetime.date(2026, 1, 1), "Mug", 100.0, 1)])
        found, un, bad = server.read_costs(uid, "Product,Cost Price (INR)\nshirt,₹180\nMUG, 55.5\nTote,10\n")
        self.assertEqual(found, {"Shirt": (180.0, 0.0), "Mug": (55.5, 0.0)})
        self.assertEqual(un, ["Tote"])
        found, _, _ = server.read_costs(uid, "item;buying price\nShirt;200\n")     # semicolons, two columns
        self.assertEqual(found, {"Shirt": (200.0, 0.0)})
        with self.assertRaises(ValueError) as cm:
            server.read_costs(uid, "a,b,c\nx,y,z\n")
        self.assertIn("Your file has", str(cm.exception))


class TrajectoryTests(unittest.TestCase):
    def test_graph_matches_the_tables(self):
        import tempfile as _t
        from pricepilot import server
        from pricepilot.calibrate import fit_all, load_sales
        from pricepilot.sampledata import generate
        d = _t.mkdtemp()
        generate(d)
        fits, _ = fit_all(load_sales(os.path.join(d, "sales.csv")))
        m = fits["SHIRT"].model
        t = server.trajectory(m, 340, 475, 0)
        self.assertEqual(len(t["mean"]), 30)
        self.assertEqual(t["mean"][6], round(server.project(m, 340, 475, 0, 7)["mean"], 2))
        self.assertEqual(t["mean"][29], round(server.project(m, 340, 475, 0, 30)["mean"], 2))
        self.assertTrue(all(lo <= hi for lo, hi in zip(t["low"], t["high"])))


class RejectTests(unittest.TestCase):
    def test_rejecting_gives_the_next_best_price(self):
        from pricepilot.calibrate import fit_all, load_sales, load_costs
        from pricepilot.recommend import recommend
        from pricepilot.sampledata import generate
        import tempfile as _t
        d = _t.mkdtemp()
        generate(d)
        fits, _ = fit_all(load_sales(os.path.join(d, "sales.csv")))
        costs = load_costs(os.path.join(d, "products.csv"))
        fit, cost = fits["SHIRT"], costs["SHIRT"]
        seen, rejected = [], set()
        for _ in range(30):
            r = recommend(fit, cost, rejected)
            if r["recommended_price"] == r["current_price"]:
                break
            self.assertNotIn(r["recommended_price"], seen)       # never the same price twice
            seen.append(r["recommended_price"])
            rejected.add(r["recommended_price"])
        self.assertGreaterEqual(len(seen), 1)
        # each "next best" is worth no more than the one before it
        gains = [recommend(fit, cost, set(seen[:i]))["expected_profit_change_pct"] for i in range(len(seen))]
        self.assertEqual(gains, sorted(gains, reverse=True))
        self.assertEqual(recommend(fit, cost, rejected)["rejected"], sorted(rejected))


class WrongBoxTests(unittest.TestCase):
    def setUp(self):
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()

    def test_costs_file_in_sales_box_and_sales_file_in_costs_box(self):
        c = Client(self.port)
        c.call("POST", "/api/register", dict(email="w@shop.in", password="longpassword", shop_name="W"))
        sales = "date,product,quantity,price\n" + "".join(f"2026-03-{d % 27 + 1:02d},Pen,{d % 3 + 1},10\n" for d in range(40))
        st, r = c.call("POST", "/api/upload", dict(csv=sales, filename="s.csv"))
        self.assertEqual(st, 200, r)
        st, r = c.call("POST", "/api/upload", dict(csv="product,cost_per_unit\nPen,4\n", filename="costs.csv"))
        self.assertEqual((st, r["costs_loaded"]["matched"]), (200, 1))
        st, r = c.call("POST", "/api/costs_csv", dict(csv=sales, filename="s.csv"))
        self.assertEqual(st, 200, r)
        self.assertIn("days_added", r)


class RunningCostTests(unittest.TestCase):
    def test_running_costs_files(self):
        r = server.read_expenses("Expense,Amount,Frequency\nRent,25000,monthly\nElectricity,18000,quarterly\nInsurance,24000,yearly\nTotal,1,monthly\n")
        self.assertEqual([(i["name"], i["monthly"]) for i in r], [("Rent", 25000.0), ("Electricity", 6000.0), ("Insurance", 2000.0)])
        r = server.read_expenses("Rent;25,000\nStaff;₹60,000\n")                    # no heading, semicolons, rupee signs
        self.assertEqual([i["monthly"] for i in r], [25000.0, 60000.0])
        r = server.read_expenses("5000\n7000\n")                                         # amounts only
        self.assertEqual(sum(i["monthly"] for i in r), 12000.0)
        with self.assertRaises(ValueError):
            server.read_expenses("Rent,Staff\nhigh,low\n")


class WhyNoPriceTests(unittest.TestCase):
    def test_reasons_are_specific(self):
        import datetime
        d0 = datetime.date(2026, 1, 1)
        rows = [(d0 + datetime.timedelta(days=i), 250.0, 3.0) for i in range(61)]
        r = server.explain_skip("Tea", rows, "x")
        self.assertEqual(r["code"], "price")
        self.assertIn("every one of its 61 selling days", r["headline"])
        self.assertEqual(len(r["test_prices"]), 2)
        short = server.explain_skip("New", rows[:14], "x")
        self.assertEqual(short["code"], "days")
        self.assertIn("Only 14 days", short["headline"])
