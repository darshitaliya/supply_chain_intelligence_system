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
  validation_report.csv           missing values, negative values and purchase order checks
  threshold_sensitivity.csv       what changes if the 6-hour limit is changed
  inconsistent_records_117.csv    the rows with stock 0 but no stockout hour, with their cause
  rejected_rows.csv, rejected_purchase_orders.csv   rows that failed a check (header only if none)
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
COMPLETE_HOURS = 24       # out of stock the whole day: demand cannot be estimated
CAP_HOURS = 20            # above this the week-1 formula is capped (in-stock share is never below 4 of 24 hours)
T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:6.1f}s] {msg}", flush=True)


# ------------------------------------------------------------------ 0. VALIDATION: MISSING VALUES, NEGATIVE VALUES, PURCHASE ORDERS
def validate_sales(df):
    """Check missing and impossible values. Rows without an ID are rejected; other problems are flagged, never filled."""
    df = df.copy()
    rep = []
    need = KEY + ["date", "units_sold", "closing_stock", "stockout_hours"]
    absent = [c for c in need if c not in df.columns]
    if absent:
        raise ValueError(f"sales file is missing required columns: {absent}")

    for c in df.columns:
        rep.append(("sales", f"missing values in {c}", int(df[c].isna().sum()),
                    "row rejected" if c in KEY + ["date"] else "flagged, not filled" if c in need else "reported only"))
    no_id = df[KEY].isna().any(axis=1)
    rejected = df[no_id].assign(reject_reason="missing SKU or location ID")
    df = df[~no_id].copy()

    df["missing_value_flag"] = df[["units_sold", "closing_stock", "stockout_hours"]].isna().any(axis=1).astype(np.int8)
    df["negative_stock_flag"] = (df["closing_stock"] < 0).astype(np.int8)
    bad_h = (df["stockout_hours"] < 0) | (df["stockout_hours"] > 24)
    rep.append(("sales", "negative units_sold", int((df["units_sold"] < 0).sum()), "treated as a return"))
    rep.append(("sales", "negative closing_stock", int(df["negative_stock_flag"].sum()), "flagged, value kept"))
    rep.append(("sales", "stockout_hours outside 0 to 24", int(bad_h.sum()), "set to missing and flagged"))
    df.loc[bad_h, "stockout_hours"] = np.nan
    df.loc[bad_h, "missing_value_flag"] = 1
    for c in ["estimated_demand", "estimated_lost_units"]:
        if c in df.columns:
            rep.append(("sales", f"negative {c}", int((df[c] < 0).sum()), "reported only"))
    return df, rejected, rep


def validate_po(po, sales, suppliers=None):
    """Check every purchase order. Orders that fail any check are rejected and not counted as received stock."""
    po = po.copy()
    need = ["po_id", "sku_id", "location_id", "supplier_id", "order_date", "receive_date",
            "qty_ordered", "qty_received", "lead_time_days"]
    absent = [c for c in need if c not in po.columns]
    if absent:
        raise ValueError(f"purchase order file is missing required columns: {absent}")
    for c in ["order_date", "receive_date"]:
        po[c] = pd.to_datetime(po[c], errors="coerce")
    first, last = pd.to_datetime(sales["date"], errors="coerce").agg(["min", "max"])
    checks = {
        "missing value in a required field": po[need].isna().any(axis=1),
        "duplicate po_id": po.duplicated("po_id", keep="first"),
        "quantity ordered or received is zero or negative": (po["qty_ordered"] <= 0) | (po["qty_received"] <= 0),
        "received more than ordered": po["qty_received"] > po["qty_ordered"] + TOL,
        "received before ordered": po["receive_date"] < po["order_date"],
        "lead_time_days does not match the dates": (po["receive_date"] - po["order_date"]).dt.days != po["lead_time_days"],
        "order or receive date outside the sales period": (po["order_date"] < first) | (po["receive_date"] > last),
        "unknown SKU": ~po["sku_id"].isin(sales["sku_id"].unique()),
        "unknown location": ~po["location_id"].isin(sales["location_id"].unique()),
    }
    if suppliers is not None:
        checks["unknown supplier"] = ~po["supplier_id"].isin(suppliers)
    reason = pd.Series("", index=po.index)
    rep = []
    for name, bad in checks.items():
        rep.append(("purchase_orders", name, int(bad.sum()), "order rejected"))
        if bad.any():
            reason[bad] += name + "; "
    bad = reason != ""
    return po[~bad].copy(), po[bad].assign(reject_reason=reason[bad]), rep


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
    df["units_gross"] = df["units_sold"].clip(lower=0)      # this clip is not hiding anything: the negative part is in `returns`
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
    # NOT clipped to zero: a negative value means more was sold than the records say was available
    df["expected_closing"] = df["opening_stock"] + df["received"] - df["units_gross"] + df["returns"]
    df["negative_expected_flag"] = (df["expected_closing"] < -TOL).astype(np.int8)
    df["stock_shortfall"] = np.where(df["negative_expected_flag"] == 1, -df["expected_closing"], 0.0)
    df["stock_diff"] = df["closing_stock"] - df["expected_closing"]

    first = df.groupby(KEY, sort=False).cumcount() == 0
    unknown = (~first) & df["stock_diff"].isna()            # a needed value is missing
    negative = df["negative_expected_flag"] == 1
    ok = df["stock_diff"].abs() <= TOL
    forced_zero = (~first) & (~ok) & (df["closing_stock"] == 0) & (df["stockout_hours"] > 0)
    topup = (~first) & (~ok) & (df["closing_stock"] > 0) & (df["expected_closing"] <= TOL)
    status = np.select([first, unknown, negative, ok, forced_zero, topup],
                       ["first_day_no_opening", "cannot_check_missing_value", "negative_expected_closing", "match", "explained_real_stockout_forced_zero",
                        "explained_small_topup_after_zero"], default="unexplained_mismatch")
    df["recon_status"] = status
    # stock_adjustment: the part of stock_diff that we can explain (simulator forced stock to 0 or added a small top-up)
    explained = np.isin(status, ["explained_real_stockout_forced_zero", "explained_small_topup_after_zero"])
    df["stock_adjustment"] = np.where(explained, df["stock_diff"], 0.0)
    # Closing stock is 0 but the real data shows no stockout hour that day.
    # Cause (found by replaying the week-1 simulation): yesterday's stock equals today's sales, so the balance is 0, but
    # decimal arithmetic left a tiny positive number (below 0.0005). The simulator tests `stock == 0.0`, so it did not add
    # its small top-up, and the tiny number was then rounded to 0.000. The stock arithmetic is right, so values are kept.
    df["zero_stock_no_stockout_flag"] = ((df["closing_stock"] == 0) & (df["stockout_hours"] == 0)).astype(np.int8)
    sold_out = (df["opening_stock"] + df["received"] - df["units_gross"] + df["returns"]).abs() <= 0.01   # 0.01: PO quantities have 2 decimals
    df["zero_stock_cause"] = np.where(df["zero_stock_no_stockout_flag"] == 0, "",
                                      np.where(sold_out, "sold_out_exactly_rounding_residue", "unknown"))
    return df


# ------------------------------------------------------------------ 5 + 6. CENSORED DEMAND AND STOCKOUT PERIODS
def flag_censored(df):
    df = df.copy()
    h = df["stockout_hours"]
    df["censored_level"] = pd.cut(h, [-1, 0, 5, 11, 24], labels=["none", "minor", "moderate", "severe"])
    df["censored_level"] = df["censored_level"].astype(object).where(h.notna(), "unknown")
    df["demand_censored"] = (h >= PERIOD_MIN_HOURS).astype(np.int8)
    df["zero_sales_reason"] = np.select(
        [(df["units_gross"] == 0) & (h > 0), (df["units_gross"] == 0) & (h == 0)],
        ["stockout_sales_hidden", "true_zero_demand"], default="")
    # How far can estimated_demand be trusted?
    df["demand_estimate_quality"] = np.select(
        [h.isna() | df["units_gross"].isna(), h >= COMPLETE_HOURS, h > CAP_HOURS, h > 0],
        ["unknown", "not_estimable", "capped", "estimated"], default="observed")
    # Complete stockout: the formula would give sales x 6, which is 0 when nothing was sold. That is not zero demand, so
    # the estimate is left empty instead of showing a wrong number.
    df.loc[df["demand_estimate_quality"].isin(["not_estimable", "unknown"]), ["estimated_demand", "estimated_lost_units"]] = np.nan
    return df


def threshold_table(df):
    """Show what the choice of the stockout limit changes."""
    h = df["stockout_hours"]
    weekend = df["date"].dt.dayofweek >= 5
    k = [df["sku_id"], df["location_id"], weekend]
    normal = df["units_gross"].where(h == 0)
    base = normal.groupby(k, sort=False).transform("mean")          # same SKU, store and weekday/weekend, no stockout
    base = base.where(normal.groupby(k, sort=False).transform("count") >= 5)
    ok = base.notna()
    lost = df["estimated_lost_units"].sum()
    rows = []
    for t in [1, 3, 4, 5, 6, 7, 8, 10, 12, 24]:
        at = ok & (h == t)
        rows.append((t, int((h >= t).sum()), round((h >= t).mean() * 100, 2),
                     round(df.loc[h >= t, "estimated_lost_units"].sum() / lost * 100, 1),
                     round(df.loc[at, "units_gross"].sum() / base[at].sum() * 100, 1)))
    return pd.DataFrame(rows, columns=["limit_hours", "rows_flagged", "rows_flagged_pct", "estimated_lost_units_covered_pct",
                                       "sales_at_exactly_this_many_hours_vs_normal_pct"])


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
    p = df[flag].assign(_full=lambda x: (x["stockout_hours"] >= COMPLETE_HOURS).astype(np.int32),
                        _known=lambda x: x["estimated_lost_units"].notna().astype(np.int32))
    per = (p.groupby(KEY + ["period_no"], sort=False)
             .agg(start_date=("date", "min"), end_date=("date", "max"), n_days=("date", "size"),
                  stockout_hours=("stockout_hours", "sum"), units_sold=("units_gross", "sum"),
                  complete_stockout_days=("_full", "sum"), _known=("_known", "sum"),
                  estimated_lost_units=("estimated_lost_units", "sum")).reset_index())
    # lost units are a lower limit when a period has complete stockout days, and unknown when all its days are complete
    per.loc[per["_known"] == 0, "estimated_lost_units"] = np.nan
    per = per.drop(columns="_known")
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

    # ---- added after the week-2 review
    good = pd.DataFrame({"date": pd.date_range("2024-01-01", periods=6), "sku_id": "A", "location_id": "L",
                         "units_sold": [1.0, 2, 1, 9, 1, 1], "closing_stock": [10.0, 8, 7, 0, 0, 0],
                         "stockout_hours": [0.0, 0, 0, 5, 24, 22], "estimated_demand": [1.0, 2, 1, 11, 6, 6],
                         "estimated_lost_units": [0.0, 0, 0, 2, 5, 5]})
    b = good.astype({"sku_id": object}).copy()
    b.loc[0, "sku_id"] = None
    b.loc[1, "units_sold"] = np.nan
    b.loc[2, "closing_stock"] = -3.0
    b.loc[3, "stockout_hours"] = 30.0
    v, rej, _ = validate_sales(b)
    res.append(("missing ID rejected, missing sales flagged", len(rej) == 1 and v.loc[1, "missing_value_flag"] == 1))
    res.append(("negative stock flagged and kept", v.loc[2, "negative_stock_flag"] == 1 and v.loc[2, "closing_stock"] == -3))
    res.append(("impossible stockout hours flagged", np.isnan(v.loc[3, "stockout_hours"]) and v.loc[3, "missing_value_flag"] == 1))

    one = dict(po_id="P0", sku_id="A", location_id="L", supplier_id="S", order_date="2024-01-01",
               receive_date="2024-01-03", qty_ordered=5.0, qty_received=5.0, lead_time_days=2)
    faults = [{}, dict(po_id="P0"), dict(po_id="P1", qty_received=-5.0), dict(po_id="P2", qty_received=50.0),
              dict(po_id="P3", receive_date="2023-12-30", lead_time_days=-2), dict(po_id="P4", lead_time_days=9),
              dict(po_id="P5", receive_date="2024-02-01", lead_time_days=31), dict(po_id="P6", sku_id="ZZ"),
              dict(po_id="P7", location_id="ZZ"), dict(po_id="P8", supplier_id="ZZ"), dict(po_id="P9", order_date=None)]
    okpo, badpo, rep = validate_po(pd.DataFrame([{**one, **f} for f in faults]), good, ["S"])
    res.append(("every purchase order fault rejected, good order kept",
                list(okpo.po_id) == ["P0"] and len(badpo) == 10 and all(x[2] >= 1 for x in rep)))

    none = pd.DataFrame({"sku_id": ["A"], "location_id": ["L"], "receive_date": ["2023-01-01"], "qty_received": [1.0]})
    x, _ = handle_returns(good)
    x = reconcile_stock(x, none)
    res.append(("negative expected stock kept and flagged (7 - 9 = -2)", x.loc[3, "expected_closing"] == -2
                and x.loc[3, "negative_expected_flag"] == 1 and x.loc[3, "recon_status"] == "negative_expected_closing"))
    x = flag_censored(x)
    res.append(("complete stockout has no demand estimate, 22 hours is marked capped",
                np.isnan(x.loc[4, "estimated_demand"]) and list(x.demand_estimate_quality[3:]) == ["estimated", "not_estimable", "capped"]))
    return res


# ------------------------------------------------------------------ MAIN
def run(in_dir, out_dir="week2_output"):
    os.makedirs(out_dir, exist_ok=True)
    s = pd.read_parquet(os.path.join(in_dir, "sales_inventory.parquet"))
    po = pd.read_parquet(os.path.join(in_dir, "purchase_orders.parquet"))
    log(f"loaded sales {s.shape}, purchase orders {po.shape}")
    rows_before = len(s)

    s, rejected, val = validate_sales(s)
    sup_file = os.path.join(in_dir, "supplier_master.csv")
    suppliers = pd.read_csv(sup_file)["supplier_id"] if os.path.exists(sup_file) else None
    po, po_rejected, po_val = validate_po(po, s, suppliers)
    pd.DataFrame(val + po_val, columns=["table", "check", "rows_found", "action"]).to_csv(
        os.path.join(out_dir, "validation_report.csv"), index=False)
    rejected.to_csv(os.path.join(out_dir, "rejected_rows.csv"), index=False)
    po_rejected.to_csv(os.path.join(out_dir, "rejected_purchase_orders.csv"), index=False)
    log(f"validated: {len(rejected)} sales rows and {len(po_rejected)} purchase orders rejected")

    s, issues, _ = check_dates(s)
    issues = [("missing_id", len(rejected), "rows rejected", "SKU or location ID is empty"),
              ("missing_or_impossible_value", int(s["missing_value_flag"].sum()), "flagged, not filled", "sales, stock or stockout hours"),
              ("negative_closing_stock", int(s["negative_stock_flag"].sum()), "flagged, value kept", "recorded stock below 0"),
              ("invalid_purchase_order", len(po_rejected), "order rejected", "see validation_report.csv")] + issues
    log("dates checked")
    s, r_issues = handle_returns(s)
    issues += r_issues
    log("returns handled")
    s = reconcile_stock(s, po)
    log("stock reconciled")
    s = flag_censored(s)
    threshold_table(s).to_csv(os.path.join(out_dir, "threshold_sensitivity.csv"), index=False)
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
                  if "topup" in k else "flagged, not clipped; shortage saved in stock_shortfall"
                  if "negative" in k else "flagged for review")
        issues.append((f"stock_mismatch:{k}", int(v), action, f"expected closing < -{TOL} units" if "negative" in k
                       else f"|closing - expected| > {TOL} units"))
    odd = s[s["zero_stock_no_stockout_flag"] == 1]
    odd[["date"] + KEY + ["opening_stock", "received", "units_gross", "expected_closing", "closing_stock", "stockout_hours",
                          "zero_stock_cause"]].to_csv(os.path.join(out_dir, "inconsistent_records_117.csv"), index=False)
    nz = len(odd)
    issues.append(("zero_stock_but_no_stockout_hours", nz,
                   "flagged and kept; cause found: sold out exactly, tiny decimal remainder rounded to 0",
                   f"closing_stock = 0 but stockout_hours = 0 ({nz / len(s) * 100:.4f}% of rows, "
                   f"{s.loc[s.zero_stock_no_stockout_flag == 1].groupby(KEY).ngroups} series)"))
    issues.append(("complete_stockout_24h", int((s["demand_estimate_quality"] == "not_estimable").sum()),
                   "estimated demand left empty", "no selling hour in the day, demand cannot be estimated"))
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
            "received", "expected_closing", "negative_expected_flag", "stock_shortfall", "closing_stock", "stock_diff", "stock_adjustment",
            "recon_status", "zero_stock_no_stockout_flag", "zero_stock_cause", "missing_value_flag", "negative_stock_flag", "stockout_hours",
            "stockout_flag", "censored_level", "demand_censored", "zero_sales_reason", "period_no",
            "estimated_demand", "estimated_lost_units", "demand_estimate_quality"]
    keep += [c for c in s.columns if c not in keep]
    s = s[keep]
    small = s.copy()                                   # smaller file: float32 numbers and category text
    keep3 = {"units_sold", "units_gross", "returns", "units_net", "estimated_demand", "estimated_lost_units"}
    for c in small.select_dtypes("float").columns:   # sales and demand keep 3 decimals; stock and weather 2 decimals (smaller file)
        small[c] = small[c].round(3 if c in keep3 else 2).astype("float32")
    for c in ["sku_id", "location_id", "recon_status", "censored_level", "zero_sales_reason", "zero_stock_cause",
              "demand_estimate_quality"]:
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
        ("zero_stock_cause_unknown_rows", int((s.zero_stock_cause == "unknown").sum())),
        ("negative_expected_closing_rows", int(s.negative_expected_flag.sum())),
        ("lowest_expected_closing", round(float(s.expected_closing.min()), 2)),
        ("purchase_orders_checked", len(po) + len(po_rejected)), ("purchase_orders_rejected", len(po_rejected)),
        ("complete_stockout_rows_without_estimate", int((s.demand_estimate_quality == "not_estimable").sum())),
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
    in_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "week01", "data")
    out_dir = sys.argv[2] if len(sys.argv) > 2 else "week2_output"
    log_df, rep, ver = run(in_dir, out_dir)
    pd.set_option("display.width", 200, "display.max_colwidth", 80)
    print("\n=== ISSUES LOG ===\n", log_df.to_string(index=False))
    print("\n=== RECONCILIATION ===\n", rep.to_string(index=False))
    print("\n=== VERIFICATION ===\n", ver.to_string(index=False))
    log("DONE. Folder: " + out_dir)
