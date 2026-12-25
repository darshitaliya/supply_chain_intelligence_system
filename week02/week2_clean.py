"""
WEEK 2 - Clean transaction dates, returns, stock counts and missing (censored) demand observations
Supply Chain Intelligence System

Input  (from Week 1): sales_inventory.parquet, purchase_orders.parquet
Output (week2_output/):
  sales_inventory_clean.parquet   cleaned table + flags (no rows silently dropped)
  stockout_periods.parquet/.csv.gz   runs of consecutive severe-stockout days
  reconciliation_report.csv       stock-count check summary
  data_issues_log.csv             every issue found: how many rows, what we did
  week2_verification.csv          before / after numbers + self-test result
  sales_inventory_clean_sample_10k.csv

Run:  python week2_clean.py  <folder with the two week-1 parquet files>  <output folder>
"""
import os
import sys
import time
import numpy as np
import pandas as pd

KEY = ["sku_id", "location_id"]
TOL = 0.05                # stock difference up to this many units is treated as rounding
PERIOD_MIN_HOURS = 6      # a day counts as "demand censored" if the product was out of stock >= 6 hours
T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:6.1f}s] {msg}", flush=True)


# ------------------------------------------------------------------ 1. DATES
def check_dates(df, today=None):
    """Find bad dates, future dates, duplicates and missing days. Returns (clean df, issues list)."""
    issues = []
    n0 = len(df)
    today = pd.Timestamp(today) if today is not None else pd.Timestamp.today().normalize()
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")

    bad = df["date"].isna()
    issues.append(("invalid_date", int(bad.sum()), "rows dropped", "date could not be read"))
    df = df[~bad]

    fut = df["date"] > today
    issues.append(("future_date", int(fut.sum()), "rows dropped", f"date after {today.date()}"))
    df = df[~fut]

    dup = df.duplicated(KEY + ["date"], keep="first")
    issues.append(("duplicate_sku_store_date", int(dup.sum()), "kept first row, dropped the rest",
                   "same SKU, store and date more than once"))
    df = df[~dup]

    # missing days: compare with the full calendar of the file
    all_days = pd.date_range(df["date"].min(), df["date"].max(), freq="D")
    n_series = df.groupby(KEY, sort=False).ngroups
    expected = n_series * len(all_days)
    missing = expected - len(df)
    issues.append(("missing_days", int(missing), "reported only (not filled)",
                   f"{n_series:,} series x {len(all_days)} calendar days = {expected:,} expected rows"))
    df = df.sort_values(KEY + ["date"], kind="stable").reset_index(drop=True)
    return df, issues, n0


# ------------------------------------------------------------------ 2. RETURNS
def handle_returns(df):
    """Split sales into gross sales, returns and net sales. A negative units_sold is treated as a return."""
    df = df.copy()
    if "returns" not in df.columns:
        df["returns"] = np.where(df["units_sold"] < 0, -df["units_sold"], 0.0)
    df["units_gross"] = df["units_sold"].clip(lower=0)
    df["units_net"] = df["units_gross"] - df["returns"]
    n_ret = int((df["returns"] > 0).sum())
    issue = ("returns_found", n_ret, "moved to `returns` column; forecasting uses units_gross",
             "negative units_sold treated as return" + ("" if n_ret else " (none in this dataset)"))
    return df, [issue]


# ------------------------------------------------------------------ 3 + 4. STOCK MOVEMENT AND RECONCILIATION
def reconcile_stock(df, po):
    """opening + received - sold + returns = expected closing.  Compare with recorded closing stock."""
    df = df.copy()
    po = po.copy()
    po["receive_date"] = pd.to_datetime(po["receive_date"])
    rec = (po.groupby(KEY + ["receive_date"], sort=False)["qty_received"].sum()
             .rename("received").reset_index().rename(columns={"receive_date": "date"}))
    df = df.merge(rec, on=KEY + ["date"], how="left")
    df["received"] = df["received"].fillna(0.0)

    df["opening_stock"] = df.groupby(KEY, sort=False)["closing_stock"].shift()
    df["expected_closing"] = (df["opening_stock"] + df["received"] - df["units_gross"] + df["returns"]).clip(lower=0)
    df["stock_diff"] = df["closing_stock"] - df["expected_closing"]

    first = df["opening_stock"].isna()
    ok = df["stock_diff"].abs() <= TOL
    forced_zero = (~first) & (~ok) & (df["closing_stock"] == 0) & (df["stockout_hours"] > 0)
    topup = (~first) & (~ok) & (df["closing_stock"] > 0) & (df["expected_closing"] <= TOL)
    status = np.select([first, ok, forced_zero, topup],
                       ["first_day_no_opening", "match", "explained_real_stockout_forced_zero",
                        "explained_small_topup_after_zero"], default="unexplained_mismatch")
    df["recon_status"] = status
    # stock_adjustment: the part of stock_diff that we can explain (simulator forced stock to 0 or added a small top-up)
    explained = np.isin(status, ["explained_real_stockout_forced_zero", "explained_small_topup_after_zero"])
    df["stock_adjustment"] = np.where(explained, df["stock_diff"], 0.0)
    # closing stock is 0 but the real data shows no stockout hour that day: should not happen, so we flag it
    df["zero_stock_no_stockout_flag"] = ((df["closing_stock"] == 0) & (df["stockout_hours"] == 0)).astype(np.int8)
    return df


# ------------------------------------------------------------------ 5 + 6. CENSORED DEMAND AND STOCKOUT PERIODS
def flag_censored(df):
    df = df.copy()
    h = df["stockout_hours"]
    df["censored_level"] = pd.cut(h, [-1, 0, 5, 11, 24], labels=["none", "minor", "moderate", "severe"]).astype(str)
    df["demand_censored"] = (h >= PERIOD_MIN_HOURS).astype(np.int8)
    df["zero_sales_reason"] = np.select(
        [(df["units_gross"] == 0) & (h > 0), (df["units_gross"] == 0) & (h == 0)],
        ["stockout_sales_hidden", "true_zero_demand"], default="")
    return df


def build_periods(df):
    """A stockout period = consecutive calendar days with demand_censored == 1 for the same SKU and store."""
    df = df.sort_values(KEY + ["date"], kind="stable").reset_index(drop=True)
    flag = df["demand_censored"] == 1
    g = df.groupby(KEY, sort=False)
    prev_flag = g["demand_censored"].shift(fill_value=0) == 1
    gap = g["date"].diff().dt.days.ne(1)            # first row of a series or a missing day breaks a period
    start = flag & (~prev_flag | gap)
    df["period_no"] = start.groupby([df["sku_id"], df["location_id"]], sort=False).cumsum()
    df.loc[~flag, "period_no"] = 0
    p = df[flag]
    per = (p.groupby(KEY + ["period_no"], sort=False)
             .agg(start_date=("date", "min"), end_date=("date", "max"), n_days=("date", "size"),
                  stockout_hours=("stockout_hours", "sum"), units_sold=("units_gross", "sum"),
                  estimated_lost_units=("estimated_lost_units", "sum")).reset_index())
    per["estimated_lost_units"] = per["estimated_lost_units"].round(3)
    return df, per


# ------------------------------------------------------------------ SELF TEST (does every rule catch what it should?)
def selftest():
    """Build a tiny table with known faults and check that every rule catches exactly those faults."""
    days = pd.date_range("2024-01-01", periods=10)
    rows = [dict(date=str(day.date()), sku_id=s, location_id="L1", units_sold=2.0, closing_stock=20.0 - 2 * t,
                 stockout_hours=0.0, estimated_lost_units=0.0)
            for s in ["S1", "S2"] for t, day in enumerate(days)]
    df = pd.DataFrame(rows)
    df.loc[3, "units_sold"] = -1.0                                   # fault 1: a return (S1, 4 Jan)
    df = pd.concat([df, df.iloc[[5]]], ignore_index=True)            # fault 2: duplicate row
    df = pd.concat([df, df.iloc[[0]].assign(date="not-a-date"),      # fault 3: unreadable date
                    df.iloc[[1]].assign(date="2999-01-01")],         # fault 4: future date
                   ignore_index=True)
    df = df[~((df.sku_id == "S2") & (df.date == "2024-01-08"))]      # fault 5: one missing day
    clean, issues, _ = check_dates(df, today="2025-01-01")
    got = {i[0]: i[1] for i in issues}
    res = [("unreadable date detected", got["invalid_date"] == 1),
           ("future date detected", got["future_date"] == 1),
           ("duplicate detected", got["duplicate_sku_store_date"] == 1),
           ("missing day detected", got["missing_days"] == 1)]
    clean, r_issue = handle_returns(clean)
    res.append(("return detected and split", r_issue[0][1] == 1 and clean["returns"].sum() == 1.0))
    po = pd.DataFrame({"sku_id": ["S1"], "location_id": ["L1"], "receive_date": ["2024-01-05"], "qty_received": [10.0]})
    rr = reconcile_stock(clean[clean.sku_id == "S1"].copy().assign(stockout_hours=0.0), po)
    res.append(("stock mismatch caught when a delivery is not in closing stock",
                (rr.loc[rr.date == "2024-01-05", "recon_status"] == "unexplained_mismatch").all()))
    t = pd.DataFrame({"date": pd.date_range("2024-01-01", periods=6), "sku_id": "A", "location_id": "L",
                      "units_gross": [1, 0, 0, 3, 0, 2], "stockout_hours": [0, 10, 24, 0, 8, 0],
                      "estimated_lost_units": 1.0})
    t["demand_censored"] = (t.stockout_hours >= PERIOD_MIN_HOURS).astype(int)
    _, per = build_periods(t)
    res.append(("2 stockout periods found (days 2-3 and day 5)", len(per) == 2 and list(per.n_days) == [2, 1]))
    return res


# ------------------------------------------------------------------ MAIN
def run(in_dir, out_dir="week2_output"):
    os.makedirs(out_dir, exist_ok=True)
    s = pd.read_parquet(os.path.join(in_dir, "sales_inventory.parquet"))
    po = pd.read_parquet(os.path.join(in_dir, "purchase_orders.parquet"))
    log(f"loaded sales {s.shape}, purchase orders {po.shape}")
    rows_before = len(s)

    s, issues, _ = check_dates(s)
    log("dates checked")
    s, r_issues = handle_returns(s)
    issues += r_issues
    log("returns handled")
    s = reconcile_stock(s, po)
    log("stock reconciled")
    s = flag_censored(s)
    s, periods = build_periods(s)
    log(f"censored demand flagged, {len(periods):,} stockout periods")

    # ---- issues from reconciliation / zero sales
    vc = s["recon_status"].value_counts()
    for k, v in vc.items():
        if k in ("match", "first_day_no_opening"):
            continue
        action = ("flagged; expected because simulated stock is forced to 0 on real stockout days"
                  if "forced_zero" in k else
                  "flagged; simulator adds a small stock when the real data says not out of stock at day end"
                  if "topup" in k else "flagged for review")
        issues.append((f"stock_mismatch:{k}", int(v), action, f"|closing - expected| > {TOL} units"))
    nz = int(s["zero_stock_no_stockout_flag"].sum())
    issues.append(("zero_stock_but_no_stockout_hours", nz,
                   "flagged in zero_stock_no_stockout_flag; kept (very rare, cause not yet found)",
                   f"closing_stock = 0 but stockout_hours = 0 ({nz / len(s) * 100:.4f}% of rows, "
                   f"{s.loc[s.zero_stock_no_stockout_flag == 1].groupby(KEY).ngroups} series)"))
    z = s["zero_sales_reason"].value_counts()
    issues.append(("zero_sales_with_stockout", int(z.get("stockout_sales_hidden", 0)), "flagged (demand hidden)",
                   "units_gross = 0 and stockout_hours > 0"))
    issues.append(("zero_sales_true_zero_demand", int(z.get("true_zero_demand", 0)), "kept as real zero demand",
                   "units_gross = 0 and no stockout"))
    log_df = pd.DataFrame(issues, columns=["check", "rows_affected", "action", "note"])
    log_df.to_csv(os.path.join(out_dir, "data_issues_log.csv"), index=False)

    # ---- reconciliation report
    rep = (s.groupby("recon_status").agg(rows=("stock_diff", "size"), mean_abs_diff=("stock_diff", lambda x: x.abs().mean()),
                                         max_abs_diff=("stock_diff", lambda x: x.abs().max())).reset_index())
    rep["share_pct"] = (rep["rows"] / len(s) * 100).round(2)
    rep.round(4).to_csv(os.path.join(out_dir, "reconciliation_report.csv"), index=False)

    # ---- save clean table + periods
    keep = ["date", "sku_id", "location_id", "units_sold", "units_gross", "returns", "units_net", "opening_stock",
            "received", "expected_closing", "closing_stock", "stock_diff", "stock_adjustment", "recon_status", "zero_stock_no_stockout_flag", "stockout_hours",
            "stockout_flag", "censored_level", "demand_censored", "zero_sales_reason", "period_no",
            "estimated_demand", "estimated_lost_units"]
    keep += [c for c in s.columns if c not in keep]
    s = s[keep]
    small = s.copy()                                   # smaller file: float32 numbers and category text
    keep3 = {"units_sold", "units_gross", "returns", "units_net", "estimated_demand", "estimated_lost_units"}
    for c in small.select_dtypes("float").columns:   # sales and demand keep 3 decimals; stock and weather 2 decimals (smaller file)
        small[c] = small[c].round(3 if c in keep3 else 2).astype("float32")
    for c in ["sku_id", "location_id", "recon_status", "censored_level", "zero_sales_reason"]:
        small[c] = small[c].astype("category")
    small.to_parquet(os.path.join(out_dir, "sales_inventory_clean.parquet"), index=False,
                     compression="zstd", compression_level=9)
    del small
    s.head(10000).to_csv(os.path.join(out_dir, "sales_inventory_clean_sample_10k.csv"), index=False)
    periods.to_parquet(os.path.join(out_dir, "stockout_periods.parquet"), index=False)
    periods.to_csv(os.path.join(out_dir, "stockout_periods.csv.gz"), index=False, compression="gzip")

    # ---- verification
    st = selftest()
    flag_ok = bool(((s.stockout_hours >= PERIOD_MIN_HOURS) == (s.demand_censored == 1)).all())
    per_ok = int(periods["n_days"].sum()) == int((s.demand_censored == 1).sum())
    ver = [
        ("rows_before", rows_before), ("rows_after", len(s)), ("rows_removed", rows_before - len(s)),
        ("series", s.groupby(KEY, sort=False).ngroups),
        ("date_from", str(s.date.min().date())), ("date_to", str(s.date.max().date())),
        ("returns_rows", int((s.returns > 0).sum())),
        ("stock_match_pct_of_comparable_rows", round(float((s.recon_status == "match").sum() /
                                                       (s.recon_status != "first_day_no_opening").sum() * 100), 2)),
        ("zero_stock_no_stockout_rows", int(s.zero_stock_no_stockout_flag.sum())),
        ("stock_unexplained_mismatch_rows", int((s.recon_status == "unexplained_mismatch").sum())),
        ("demand_censored_rows", int(s.demand_censored.sum())),
        ("demand_censored_pct", round(float(s.demand_censored.mean() * 100), 2)),
        ("stockout_periods", len(periods)),
        ("avg_period_length_days", round(float(periods.n_days.mean()), 2)),
        ("longest_period_days", int(periods.n_days.max())),
        ("check_flag_matches_stockout_hours", flag_ok),
        ("check_period_days_equal_censored_days", per_ok),
    ] + [(f"selftest: {n}", ok) for n, ok in st]
    pd.DataFrame(ver, columns=["check", "result"]).to_csv(os.path.join(out_dir, "week2_verification.csv"), index=False)
    return log_df, rep, pd.DataFrame(ver, columns=["check", "result"])


if __name__ == "__main__":
    in_dir = sys.argv[1] if len(sys.argv) > 1 else "supply_chai_intelligence_system/week01/data"
    out_dir = sys.argv[2] if len(sys.argv) > 2 else "week2_output"
    log_df, rep, ver = run(in_dir, out_dir)
    pd.set_option("display.width", 200, "display.max_colwidth", 80)
    print("\n=== ISSUES LOG ===\n", log_df.to_string(index=False))
    print("\n=== RECONCILIATION ===\n", rep.to_string(index=False))
    print("\n=== VERIFICATION ===\n", ver.to_string(index=False))
    log("DONE. Folder: " + out_dir)
