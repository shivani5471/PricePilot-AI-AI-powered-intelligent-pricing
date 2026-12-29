"""SQLite storage: accounts, sessions, each shop's sales, costs, settings and decisions."""
import contextlib
import datetime
import json
import os
import sqlite3

DB_PATH = os.environ.get("PRICEPILOT_DB", "pricepilot.db")

SCHEMA = """
CREATE TABLE IF NOT EXISTS users(
  id INTEGER PRIMARY KEY, email TEXT UNIQUE NOT NULL, pw_hash BLOB NOT NULL, salt BLOB NOT NULL,
  shop_name TEXT NOT NULL, created TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS sessions(
  token_hash TEXT PRIMARY KEY, user_id INTEGER NOT NULL, expires TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS sales(
  user_id INTEGER NOT NULL, date TEXT NOT NULL, product_id TEXT NOT NULL, price REAL NOT NULL, units REAL NOT NULL,
  PRIMARY KEY(user_id, date, product_id));
CREATE TABLE IF NOT EXISTS costs(
  user_id INTEGER NOT NULL, product_id TEXT NOT NULL, unit_cost REAL NOT NULL, var_cost REAL NOT NULL DEFAULT 0,
  PRIMARY KEY(user_id, product_id));
CREATE TABLE IF NOT EXISTS settings(user_id INTEGER PRIMARY KEY, json TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS uploads(
  id INTEGER PRIMARY KEY, user_id INTEGER NOT NULL, time TEXT NOT NULL, filename TEXT, rows INTEGER, first_date TEXT, last_date TEXT);
CREATE TABLE IF NOT EXISTS decisions(
  id INTEGER PRIMARY KEY, user_id INTEGER NOT NULL, time TEXT NOT NULL, product_id TEXT, action TEXT, for_date TEXT,
  current_price REAL, recommended_price REAL, mode TEXT);
CREATE TABLE IF NOT EXISTS rejections(
  user_id INTEGER NOT NULL, product_id TEXT NOT NULL, for_date TEXT NOT NULL, price REAL NOT NULL,
  PRIMARY KEY(user_id, product_id, for_date, price));
"""

DEFAULT_SETTINGS = dict(monthly_expenses=0.0, cost_ratio=0.6, min_margin=20.0, max_change=5.0, currency="₹")


@contextlib.contextmanager
def connect():
    con = sqlite3.connect(DB_PATH, timeout=15)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA journal_mode=WAL")
    try:
        yield con
        con.commit()
    finally:
        con.close()


def init():
    with connect() as c:
        c.executescript(SCHEMA)


def now():
    return datetime.datetime.now().isoformat(timespec="seconds")


# ---- users and sessions
def create_user(email, pw_hash, salt, shop):
    with connect() as c:
        try:
            cur = c.execute("INSERT INTO users(email,pw_hash,salt,shop_name,created) VALUES(?,?,?,?,?)",
                            (email, pw_hash, salt, shop, now()))
        except sqlite3.IntegrityError:
            raise ValueError("An account with this email already exists. Sign in instead.")
        return cur.lastrowid


def user_by_email(email):
    with connect() as c:
        return c.execute("SELECT * FROM users WHERE email=?", (email,)).fetchone()


def user_by_id(uid):
    with connect() as c:
        return c.execute("SELECT id,email,shop_name FROM users WHERE id=?", (uid,)).fetchone()


def add_session(token_hash, uid, expires):
    with connect() as c:
        c.execute("DELETE FROM sessions WHERE expires < ?", (now(),))
        c.execute("INSERT INTO sessions VALUES(?,?,?)", (token_hash, uid, expires))


def session_user(token_hash):
    with connect() as c:
        row = c.execute("SELECT user_id FROM sessions WHERE token_hash=? AND expires > ?", (token_hash, now())).fetchone()
        return row["user_id"] if row else None


def drop_session(token_hash):
    with connect() as c:
        c.execute("DELETE FROM sessions WHERE token_hash=?", (token_hash,))


# ---- sales
def upsert_sales(uid, rows):
    """rows: [(iso_date, product_id, price, units)]. A day and product already stored is replaced."""
    with connect() as c:
        c.executemany("INSERT OR REPLACE INTO sales(user_id,date,product_id,price,units) VALUES(?,?,?,?,?)",
                      [(uid, d, p, pr, u) for d, p, pr, u in rows])


def get_sales(uid):
    out = {}
    with connect() as c:
        for r in c.execute("SELECT date,product_id,price,units FROM sales WHERE user_id=? ORDER BY date", (uid,)):
            out.setdefault(r["product_id"], []).append((datetime.date.fromisoformat(r["date"]), r["price"], r["units"]))
    return out


def clear_sales(uid):
    with connect() as c:
        c.execute("DELETE FROM sales WHERE user_id=?", (uid,))
        c.execute("DELETE FROM uploads WHERE user_id=?", (uid,))
        c.execute("DELETE FROM decisions WHERE user_id=?", (uid,))


def log_upload(uid, filename, rows, first, last):
    with connect() as c:
        c.execute("INSERT INTO uploads(user_id,time,filename,rows,first_date,last_date) VALUES(?,?,?,?,?,?)",
                  (uid, now(), filename, rows, first, last))


def list_uploads(uid, limit=20):
    with connect() as c:
        return [dict(r) for r in c.execute(
            "SELECT time,filename,rows,first_date,last_date FROM uploads WHERE user_id=? ORDER BY id DESC LIMIT ?", (uid, limit))]


# ---- costs and settings
def set_costs(uid, costs):
    """costs: {product_id: (unit_cost, var_cost)}"""
    with connect() as c:
        c.executemany("INSERT OR REPLACE INTO costs(user_id,product_id,unit_cost,var_cost) VALUES(?,?,?,?)",
                      [(uid, p, u, v) for p, (u, v) in costs.items()])


def get_costs(uid):
    with connect() as c:
        return {r["product_id"]: (r["unit_cost"], r["var_cost"])
                for r in c.execute("SELECT product_id,unit_cost,var_cost FROM costs WHERE user_id=?", (uid,))}


def get_settings(uid):
    with connect() as c:
        row = c.execute("SELECT json FROM settings WHERE user_id=?", (uid,)).fetchone()
    return {**DEFAULT_SETTINGS, **(json.loads(row["json"]) if row else {})}


def save_settings(uid, values):
    merged = {**get_settings(uid), **values}
    with connect() as c:
        c.execute("INSERT OR REPLACE INTO settings VALUES(?,?)", (uid, json.dumps(merged)))
    return merged


# ---- decisions
def add_decision(uid, row):
    with connect() as c:
        c.execute("DELETE FROM decisions WHERE user_id=? AND product_id=? AND for_date=?",
                  (uid, row["product_id"], row["for_date"]))
        c.execute("INSERT INTO decisions(user_id,time,product_id,action,for_date,current_price,recommended_price,mode)"
                  " VALUES(?,?,?,?,?,?,?,?)",
                  (uid, row["time"], row["product_id"], row["action"], row["for_date"], row["current_price"],
                   row["recommended_price"], row["mode"]))


def list_decisions(uid):
    with connect() as c:
        return [dict(r) for r in c.execute(
            "SELECT time,product_id,action,for_date,current_price,recommended_price,mode FROM decisions WHERE user_id=? ORDER BY id",
            (uid,))]


def add_rejection(uid, product_id, for_date, price):
    with connect() as c:
        c.execute("INSERT OR IGNORE INTO rejections(user_id,product_id,for_date,price) VALUES(?,?,?,?)",
                  (uid, product_id, for_date, round(float(price), 2)))


def list_rejections(uid):
    """{(product_id, for_date): {prices the shop has already said no to}}"""
    out = {}
    with connect() as c:
        for r in c.execute("SELECT product_id,for_date,price FROM rejections WHERE user_id=?", (uid,)):
            out.setdefault((r["product_id"], r["for_date"]), set()).add(round(r["price"], 2))
    return out
