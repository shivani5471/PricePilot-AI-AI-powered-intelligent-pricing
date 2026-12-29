# PricePilot website

PricePilot is a website for small retailers. Each shop creates an account, uploads its sales every week, and gets:

1. a **profit and loss report** with plain-language findings (sales, cost of goods, gross profit, running costs, net profit, weekly and monthly trends, product by product, products sold below cost, dead stock);
2. **predicted prices**, once there is about two months of history, with the profit each price could bring over the next 7 and 30 days;
3. an **AI** that can be trained on any product, with a learning curve, plus a "try your own price" box.

## Run it on your computer

Double-click `Start PricePilot.bat` (Windows), or run `python -m pricepilot serve` and open http://localhost:8000.
Accounts and sales are kept in `pricepilot.db` in the same folder. Back that file up.

## Put it on the internet

The app uses only the Python standard library, so any small server with Python 3.10 or newer works.

1. Copy this folder to the server.
2. Start it: `PRICEPILOT_SECURE=1 python3 -m pricepilot serve --host 0.0.0.0 --port 8000`
3. Put it behind HTTPS (for example Caddy or nginx with a free Let's Encrypt certificate) and forward to port 8000.
   Do not run it on the open internet without HTTPS: passwords and sales would travel unencrypted.
4. Set `PRICEPILOT_DB=/path/to/pricepilot.db` to keep the database somewhere safe, and back it up.

What is built in: scrypt password hashing, session cookies (HttpOnly, SameSite, Secure when `PRICEPILOT_SECURE=1`),
a login attempt limit, and every shop's data kept separate.
What is not built yet: email verification and password reset, payments, an admin screen, automatic price changes in a shop system.

---

# PricePilot (prototype)

A pricing assistant for small online sellers. It learns how demand reacts to price from a
seller's sales history, compares pricing strategies in a simulator, and suggests the next
day's price within safety limits the owner sets.

Pure Python standard library (3.9+). No installs needed.

## Quick start

```bash
python -m pricepilot sample --out data                       # make a synthetic sales history
python -m pricepilot calibrate --sales data/sales.csv         # estimate price sensitivity
python -m pricepilot compare --sales data/sales.csv --costs data/products.csv
python -m pricepilot recommend --sales data/sales.csv --costs data/products.csv --out data/recommendations.csv
python -m unittest discover -s tests                          # run the tests
```

## Web app (demo product)

On Windows, double-click `Start PricePilot.bat` (no typing needed). Or use the commands below.

```bash
python -m pricepilot serve                      # opens http://127.0.0.1:8000 with sample data
python -m pricepilot serve --sales data/sales.csv --costs data/products.csv
```

- One price tag per product: today's price, the suggested price, expected effect, and whether
  the data is reliable. Products with the biggest expected gain are listed first.
- **Modes:** Shadow (suggest only), Approve (you approve or reject each suggestion), Auto
  (applies suggestions with reliable data inside your limits; anything flagged waits for you).
- **Limits you control:** lowest allowed price (as profit on top of cost) and the biggest daily
  change. If today's price is already below the lowest allowed price, the suggestion has to
  move further than the daily limit; it is flagged "Needs review" and auto mode will not apply it.
- Charts per product: last 90 days, simulated yearly profit of each approach, and how the
  price moves day to day with and without the daily limit.
- "Change data" loads your own CSVs. Decisions are listed in the app and saved to
  `decisions_log.csv` in the folder where you started the server.
- The server only listens on your own computer (127.0.0.1) and keeps everything in memory.
  It is a demo: no login, no database, one user.

JSON endpoints behind it (for a real app later): `GET /api/products`, `GET /api/compare`,
`POST /api/load`, `POST /api/decision`.

## Input files

`sales.csv` - one row per product per day:

| date | product_id | price | units |
| --- | --- | --- | --- |
| 2026-01-05 | SHIRT | 500 | 31 |

`products.csv` - costs and the owner's safety limits:

| product_id | unit_cost | var_cost | min_margin_pct | max_change_pct |
| --- | --- | --- | --- | --- |
| SHIRT | 300 | 40 | 20 | 5 |

- Price floor = (unit_cost + var_cost) x (1 + min_margin_pct/100)
- Max daily price change = max_change_pct of the product's typical price
- Dates must be ISO format (YYYY-MM-DD). Days with zero sales are skipped when fitting.

To use a Kaggle dataset, rename or map its columns to date, product_id, price, units
(aggregate to one row per product per day first) and write a matching products.csv.

## How it works

1. `calibrate.py` fits log(units) = a + b*log(price) + weekday effect for each product.
   -b is the price elasticity. It warns when price variation is too small to trust.
2. `simulate.py` runs fixed price, a rule of thumb, and a Thompson-sampling bandit inside
   the fitted demand model, with and without guardrails, over many random seeds.
3. `recommend.py` picks the best price for tomorrow among prices inside the guardrails.

## Honest limits

- Comparisons run inside the fitted model, so they are only as good as that fit. Elasticity
  estimates from a few months of data can be off by +/-0.3 or more.
- Past prices were not chosen as experiments. If the seller raised prices when demand was
  already high, the fit can be biased (confounding).
- One product at a time, no stock levels, no competitor prices, no festival effects yet.
- Results are not evidence of real-world profit gains. Validate with a shadow-mode pilot.

## Next steps

1. Run on a real dataset (Kaggle, or a seller's own spreadsheet).
2. Add stock level and competitor price to the state; try DQN once the state matters.
3. Pool data across similar products to learn faster from little data.
4. FastAPI service plus a dashboard with approve/reject for each suggestion.
5. Shadow-mode pilot with 2 or 3 sellers.

## Using real data (for example from Kaggle)

PricePilot learns from your own sales history. A raw export goes through four steps:

```
python -m pricepilot prepare --input my_sales.csv --out data_real --date-col "Order Date" --product-col "Product ID" --qty-col Quantity --price-col "Unit Price"
python -m pricepilot validate --sales data_real/sales.csv
python -m pricepilot calibrate --sales data_real/sales.csv
python -m pricepilot train --sales data_real/sales.csv --costs data_real/products.csv
```

- If the file has the amount paid but no unit price (for example a `Sales` column), use `--total-col Sales` instead of `--price-col`. Unit price is then Sales / Quantity.
- Add `--weekly` to `validate`, `calibrate`, `train`, `compare` or `recommend` when data has bulk orders (like Online Retail). Price sensitivity is then learned from weekly totals, which are far less noisy, and `validate` scores weekly totals. Only trust products that pass validation and carry no warnings.
- `.xlsx` files work too (needs `pip install openpyxl`); UCI's Online Retail is an Excel file.
- If the file has no quantity column, price sensitivity cannot be measured and the data is not usable.
- `prepare` removes returns and free items, sums units per product per day, and drops products with too few days or almost no price changes.
- **Costs are assumed** (60% of the median price) because sales files rarely include them. Edit `data_real/products.csv` with real costs before trusting any profit number.
- `validate` hides the last 30% of days, predicts them, and compares the error with a plain weekday average. If the model does not beat the average, do not trust its prices.
- `train` trains a Q-learning agent inside the fitted demand model and writes a learning curve to `results/`.
- An example messy file to practise on: `data/transactions_example.csv` (synthetic, same shape as Kaggle's Online Retail data).
- All profit gains are measured inside a model fitted from your data, so they are estimates, not proof.
