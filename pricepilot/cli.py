"""Command-line interface:  python -m pricepilot <command> ..."""
import argparse
import os

from .calibrate import fit_all, load_costs, load_sales
from .prepare import prepare
from .recommend import recommend, write_csv
from .rl import train_q, write_outputs
from .sampledata import generate, generate_transactions
from .simulate import compare, setup
from .validate import validate, verdict


def _load(args):
    fits, skipped = fit_all(load_sales(args.sales), weekly=getattr(args, "weekly", False))
    for pid, why in skipped.items():
        print(f"skipped {pid}: {why}")
    return fits


def cmd_sample(args):
    truth = generate(args.out)
    print(f"Wrote {args.out}/sales.csv and {args.out}/products.csv")
    print("True elasticities hidden in the data (calibration should recover these):")
    for pid, e in truth.items():
        print(f"  {pid:<12}{e}")


def cmd_calibrate(args):
    print(f"{'product':<12}{'days':>5}{'elasticity':>12}{'R2':>6}{'prices':>8}{'price CV':>10}  confidence")
    for pid, fit in _load(args).items():
        m = fit.model
        print(f"{pid:<12}{fit.n_days:>5}{m.elasticity:>12.2f}{fit.r2:>6.2f}{fit.price_levels:>8}"
              f"{fit.price_cv:>10.3f}  {fit.confidence}" + (f" ({'; '.join(fit.warnings)})" if fit.warnings else ""))


def cmd_compare(args):
    costs = load_costs(args.costs)
    for pid, fit in _load(args).items():
        if args.product and pid != args.product:
            continue
        if pid not in costs:
            print(f"skipped {pid}: no row in {args.costs}")
            continue
        rows, info = compare(fit, costs[pid], days=args.days, seeds=args.seeds)
        print(f"\n== {pid} (elasticity {fit.model.elasticity:.2f}, floor {info['floor']:.0f}, "
              f"max step {info['max_step']:.0f}/day) ==")
        print(f"{'strategy':<40}{'profit/yr':>14}{'+/-95%':>9}{'vs fixed':>10}{'price chg/day':>15}")
        for r in rows:
            print(f"{r['strategy']:<40}{r['profit']:>14,.0f}{r['ci']:>9,.0f}{r['vs_fixed']:>+9.1f}%{r['volatility']:>15.1f}")
        if fit.warnings:
            print("  caution: " + "; ".join(fit.warnings))


def cmd_recommend(args):
    costs = load_costs(args.costs)
    rows = []
    for pid, fit in _load(args).items():
        if pid in costs:
            rows.append(recommend(fit, costs[pid]))
        else:
            print(f"skipped {pid}: no row in {args.costs}")
    print(f"{'product':<12}{'current':>9}{'suggested':>11}{'for date':>12}{'exp. profit':>13}  confidence")
    for r in rows:
        print(f"{r['product_id']:<12}{r['current_price']:>9g}{r['recommended_price']:>11g}{r['for_date']:>12}"
              f"{r['expected_profit_change_pct']:>+12.1f}%  {r['confidence']}" + (f"  [{r['notes']}]" if r["notes"] else ""))
    if args.out:
        write_csv(rows, args.out)
        print(f"\nSaved {args.out}")


def cmd_prepare(args):
    info = prepare(args.input, args.out, args.date_col, args.product_col, args.price_col, args.qty_col,
                   args.date_format, args.top, args.min_days, args.cost_ratio, total_col=args.total_col)
    print(f"Read {info['rows']:,} rows. Dates read as {info['date_format']} "
          "(if day and month look swapped, rerun with --date-format).")
    print(f"Ignored {info['skipped']:,} returns/free rows and {info['unreadable']:,} unreadable rows.")
    print(f"Found {info['products_total']} products; kept {len(info['kept'])}:")
    print(f"  {'product':<14}{'days with sales':>16}{'days covered':>14}{'median price':>14}{'assumed cost':>14}")
    for pid, n, span, med, cost in info["kept"]:
        print(f"  {pid:<14}{n:>16}{span:>14}{med:>14.2f}{cost:>14.2f}")
    for why, n in info["dropped"].items():
        print(f"  dropped {n} product(s): {why}")
    print(f"\nIMPORTANT: sales files rarely include costs. Unit cost was ASSUMED to be "
          f"{info['cost_ratio']:.0%} of the median price.\nEdit {args.out}/products.csv with the real costs before "
          "trusting any profit numbers.")
    print(f"Wrote {args.out}/sales.csv and {args.out}/products.csv")


def cmd_validate(args):
    res = validate(load_sales(args.sales), split=args.split, weekly=args.weekly)
    print("Fit on the first part of each product's days, predict the rest" + (" (scored on weekly totals)" if args.weekly else "") + " (lower error is better).")
    print(f"{'product':<14}{'train':>6}{'test':>6}{'elasticity':>12}{'error: model':>14}{'error: average':>16}  verdict")
    for r in res:
        if "error" in r:
            print(f"{r['product_id']:<14}  {verdict(r)}")
        else:
            print(f"{r['product_id']:<14}{r['n_train']:>6}{r['n_test']:>6}{r['elasticity']:>12.2f}"
                  f"{r['wape_model']:>13.1%}{r['wape_base']:>16.1%}  {verdict(r)}")


def cmd_train(args):
    costs = load_costs(args.costs)
    for pid, fit in _load(args).items():
        if args.product and pid != args.product:
            continue
        if pid not in costs:
            print(f"skipped {pid}: no row in {args.costs}")
            continue
        grid, guard, unit_total = setup(fit, costs[pid])
        policy, curve, base = train_q(fit.model, grid, unit_total, guard.floor, fit.typical_price or fit.last_price,
                                      episodes=args.episodes, seed=args.seed)
        write_outputs(args.out, pid, policy, curve, base)
        print(f"\n== {pid}: training a Q-learning agent for {args.episodes} episodes ==")
        print(f"{'episode':>8}{'profit per day (greedy agent)':>32}")
        for ep, v in curve:
            print(f"{ep:>8}{v:>32,.0f}")
        print(f"  keep today's price: {base['keep_price']:,.0f} per day;  best single price in hindsight "
              f"({base['best_fixed_price']:g}): {base['best_fixed']:,.0f} per day")
        rows, _ = compare(fit, costs[pid], days=365, seeds=args.seeds, extra=[(policy.name, lambda s: policy)])
        print(f"{'strategy':<40}{'profit/yr':>14}{'+/-95%':>9}{'vs fixed':>10}")
        for r in rows:
            print(f"{r['strategy']:<40}{r['profit']:>14,.0f}{r['ci']:>9,.0f}{r['vs_fixed']:>+9.1f}%")
        print(f"  saved {args.out}/learning_curve_{pid}.svg, .csv and policy_{pid}.json")
        if fit.warnings:
            print("  caution: " + "; ".join(fit.warnings))


def cmd_sample_transactions(args):
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    generate_transactions(args.out)
    print(f"Wrote {args.out} (messy example in the same shape as the Kaggle Online Retail file)")


def cmd_serve(args):
    from .server import serve
    serve(host=args.host, port=args.port, open_browser=not args.no_browser)


def main(argv=None):
    p = argparse.ArgumentParser(prog="pricepilot", description="RL-style pricing assistant (prototype)")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("sample", help="write a synthetic sales.csv and products.csv")
    s.add_argument("--out", default="data")
    s.set_defaults(fn=cmd_sample)

    c = sub.add_parser("calibrate", help="estimate price sensitivity from sales history")
    c.add_argument("--sales", required=True)
    c.add_argument("--weekly", action="store_true", help="estimate price sensitivity from weekly totals (less noisy for bulk-order data)")
    c.set_defaults(fn=cmd_calibrate)

    k = sub.add_parser("compare", help="simulate fixed vs rule-based vs bandit on fitted demand")
    k.add_argument("--sales", required=True)
    k.add_argument("--costs", required=True)
    k.add_argument("--product")
    k.add_argument("--days", type=int, default=365)
    k.add_argument("--seeds", type=int, default=30)
    k.add_argument("--weekly", action="store_true", help="estimate price sensitivity from weekly totals (less noisy for bulk-order data)")
    k.set_defaults(fn=cmd_compare)

    r = sub.add_parser("recommend", help="suggest the next day's price for each product")
    r.add_argument("--sales", required=True)
    r.add_argument("--costs", required=True)
    r.add_argument("--out")
    r.add_argument("--weekly", action="store_true", help="estimate price sensitivity from weekly totals (less noisy for bulk-order data)")
    r.set_defaults(fn=cmd_recommend)

    pr = sub.add_parser("prepare", help="turn a raw retail export (e.g. from Kaggle) into sales.csv and products.csv")
    pr.add_argument("--input", required=True)
    pr.add_argument("--out", default="data_real")
    pr.add_argument("--date-col", default="InvoiceDate")
    pr.add_argument("--product-col", default="StockCode")
    pr.add_argument("--price-col", default="UnitPrice")
    pr.add_argument("--qty-col", default="Quantity")
    pr.add_argument("--total-col", help="amount paid for the line (e.g. Sales); unit price = total / quantity")
    pr.add_argument("--date-format", help='for example "%%d/%%m/%%Y %%H:%%M"; detected if left out')
    pr.add_argument("--top", type=int, default=10, help="keep this many products (most days with sales)")
    pr.add_argument("--min-days", type=int, default=60)
    pr.add_argument("--cost-ratio", type=float, default=0.6, help="assumed unit cost as a share of median price")
    pr.set_defaults(fn=cmd_prepare)

    va = sub.add_parser("validate", help="test the demand model on days it has not seen")
    va.add_argument("--sales", required=True)
    va.add_argument("--split", type=float, default=0.7)
    va.add_argument("--weekly", action="store_true", help="estimate price sensitivity from weekly totals (less noisy for bulk-order data)")
    va.set_defaults(fn=cmd_validate)

    tr = sub.add_parser("train", help="train a Q-learning price agent and compare it with the baselines")
    tr.add_argument("--sales", required=True)
    tr.add_argument("--costs", required=True)
    tr.add_argument("--product")
    tr.add_argument("--episodes", type=int, default=400)
    tr.add_argument("--seeds", type=int, default=30)
    tr.add_argument("--seed", type=int, default=0)
    tr.add_argument("--out", default="results")
    tr.add_argument("--weekly", action="store_true", help="estimate price sensitivity from weekly totals (less noisy for bulk-order data)")
    tr.set_defaults(fn=cmd_train)

    st = sub.add_parser("sample-transactions", help="write a messy example file shaped like Kaggle's Online Retail data")
    st.add_argument("--out", default="data/transactions_example.csv")
    st.set_defaults(fn=cmd_sample_transactions)

    v = sub.add_parser("serve", help="start the PricePilot website (accounts, uploads, profit and loss, prices)")
    v.add_argument("--host", default="0.0.0.0" if os.environ.get("PORT") else "127.0.0.1", help="use 0.0.0.0 to let other computers reach it")
    v.add_argument("--port", type=int, default=int(os.environ.get("PORT", 8000)))
    v.add_argument("--no-browser", action="store_true")
    v.set_defaults(fn=cmd_serve)

    args = p.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
