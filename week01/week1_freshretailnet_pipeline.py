"""
WEEK 1 - Supply Chain Intelligence System (Demand Forecasting, Inventory Optimization, Risk Prediction)
One-file pipeline: FreshRetailNet-50K (REAL sales + stockout)  ->  all Week 1 deliverables.

Run in Google Colab as ONE cell (or: python week1_freshretailnet_pipeline.py)

What is REAL    : sales (sale_amount), stockout hours, store/product ids, categories, promo, holiday, weather
What is DERIVED : sku_id / location_id formats, stockout_flag, estimated demand (simple method)
What is SIMULATED: closing stock quantity, suppliers, purchase orders, lead-time   (public data does not have them)

Outputs (folder week1_output/ and week1_output.zip):
  sku_master.csv, location_master.csv, supplier_master.csv,
  sales_inventory.csv, purchase_orders.csv,
  data_dictionary.csv, source_of_fields.csv,
  data_quality_report.csv, lost_demand_note.md
"""
import os
import shutil
import numpy as np
import pandas as pd

# ------------------------------- SETTINGS -------------------------------
N_STORES = 5          # how many stores to keep (laptop friendly)
N_SKUS = 50           # how many products to keep
N_SUPPLIERS = 6
SEED = 42
OUT = "week1_output"
rng = np.random.default_rng(SEED)


def load_raw():
    """Download FreshRetailNet-50K train split from Hugging Face."""
    try:
        import datasets  # noqa
    except ImportError:
        os.system("pip install -q datasets pyarrow")
    from datasets import load_dataset
    ds = load_dataset("Dingdong-Inc/FreshRetailNet-50K")
    return ds["train"].to_pandas()


def pick_subset(df):
    """Pick N_STORES stores and N_SKUS products that actually co-occur (store x product series)."""
    series = df.groupby(["store_id", "product_id"]).size().reset_index(name="n")
    store_rank = series.groupby("store_id").size().sort_values(ascending=False)
    stores = store_rank.index[:N_STORES].tolist()
    s = series[series.store_id.isin(stores)]
    cover = s.groupby("product_id").agg(stores_cov=("store_id", "nunique"), days=("n", "sum"))
    cover = cover.sort_values(["stores_cov", "days"], ascending=False)
    skus = cover.index[:N_SKUS].tolist()
    sub = df[df.store_id.isin(stores) & df.product_id.isin(skus)].copy()
    return sub


def build(df, out=OUT):
    os.makedirs(out, exist_ok=True)
    required = ["store_id", "product_id", "dt", "sale_amount"]
    missing = [c for c in required if c not in df.columns]
    assert not missing, f"Missing required columns: {missing}"

    sub = pick_subset(df)
    sub["dt"] = pd.to_datetime(sub["dt"])
    sub = sub.sort_values(["store_id", "product_id", "dt"]).reset_index(drop=True)

    # ---------------- IDs ----------------
    sub["sku_id"] = sub.product_id.map(lambda x: f"SKU-{int(x):04d}")
    sub["location_id"] = sub.store_id.map(lambda x: f"STORE-{int(x):03d}")

    # ---------------- stockout info (REAL) ----------------
    if "hours_stock_status" in sub.columns:
        hs = np.vstack(sub["hours_stock_status"].apply(np.asarray).values).astype(float)
        sub["stockout_hours"] = hs.sum(axis=1)               # hours (of 24) the product was out of stock
        sub["end_of_day_stockout"] = (hs[:, -1] > 0).astype(int)
    elif "stock_hour6_22_cnt" in sub.columns:
        sub["stockout_hours"] = sub["stock_hour6_22_cnt"].astype(float)
        sub["end_of_day_stockout"] = (sub["stockout_hours"] > 0).astype(int)
    else:
        raise ValueError("No stockout column found (hours_stock_status / stock_hour6_22_cnt)")
    sub["stockout_flag"] = (sub["stockout_hours"] > 0).astype(int)

    # ---------------- estimated demand (DERIVED, simple) ----------------
    in_stock_share = (24 - sub["stockout_hours"]).clip(lower=4) / 24.0     # cap: do not divide by tiny numbers
    sub["estimated_demand"] = np.where(sub.stockout_flag == 1,
                                       sub.sale_amount / in_stock_share, sub.sale_amount)
    sub["estimated_lost_units"] = (sub["estimated_demand"] - sub["sale_amount"]).clip(lower=0)

    # ---------------- master tables ----------------
    cat_cols = [c for c in ["first_category_id", "second_category_id", "third_category_id"] if c in sub.columns]
    sku_master = (sub.groupby("sku_id")
                  .agg(product_id=("product_id", "first"),
                       **{c: (c, "first") for c in cat_cols})
                  .reset_index())
    sku_master["status"] = "Active"
    sku_master["supplier_id"] = [f"SUP-{(int(p) % N_SUPPLIERS) + 1:02d}" for p in sku_master.product_id]

    loc_cols = [c for c in ["city_id", "management_group_id"] if c in sub.columns]
    location_master = (sub.groupby("location_id")
                       .agg(store_id=("store_id", "first"), **{c: (c, "first") for c in loc_cols})
                       .reset_index())
    location_master["type"] = "store"

    supplier_master = pd.DataFrame({
        "supplier_id": [f"SUP-{i+1:02d}" for i in range(N_SUPPLIERS)],
        "supplier_name": [f"Supplier {i+1}" for i in range(N_SUPPLIERS)],
        "avg_lead_days": rng.integers(1, 5, N_SUPPLIERS),          # fresh food = short lead times
    })
    sup_lead = supplier_master.set_index("supplier_id").avg_lead_days.to_dict()
    sku_sup = sku_master.set_index("sku_id").supplier_id.to_dict()

    # ---------------- SIMULATED stock + purchase orders ----------------
    sub["closing_stock"] = 0.0
    po_rows, po_n = [], 1
    for (loc, sku), g in sub.groupby(["location_id", "sku_id"], sort=False):
        idx = g.index.values
        sold = g.sale_amount.values
        eod_out = g.end_of_day_stockout.values
        dates = g.dt.values
        sup = sku_sup[sku]
        L = sup_lead[sup]
        avg = max(float(np.mean(sold)), 0.05)
        reorder_pt = avg * (L + 1)
        order_qty = avg * 5
        stock = order_qty
        pipe = []                                                    # [arrive_idx, qty, po_row_idx]
        closing = np.zeros(len(g))
        for t in range(len(g)):
            for a in [p for p in pipe if p[0] <= t]:
                stock += a[1]
                po_rows[a[2]]["receive_date"] = pd.Timestamp(dates[t]).date()
                po_rows[a[2]]["qty_received"] = round(a[1], 2)
            pipe = [p for p in pipe if p[0] > t]
            stock = max(stock - sold[t], 0.0)
            if eod_out[t] == 1:                                      # REAL stockout wins over simulation
                stock = 0.0
            elif stock == 0.0:
                stock = round(avg * 0.25, 3)                         # real data says not out of stock at day end
            on_order = sum(p[1] for p in pipe)
            if stock + on_order <= reorder_pt:
                lt = max(1, int(round(rng.gamma(shape=4, scale=L / 4))))
                po_rows.append({"po_id": f"PO-{po_n:06d}", "sku_id": sku, "location_id": loc,
                                "supplier_id": sup, "order_date": pd.Timestamp(dates[t]).date(),
                                "receive_date": None, "qty_ordered": round(order_qty, 2),
                                "qty_received": None})
                pipe.append([t + lt, order_qty, len(po_rows) - 1])
                po_n += 1
            closing[t] = stock
        sub.loc[idx, "closing_stock"] = np.round(closing, 3)

    po = pd.DataFrame(po_rows).dropna(subset=["receive_date"]).reset_index(drop=True)
    po["lead_time_days"] = (pd.to_datetime(po.receive_date) - pd.to_datetime(po.order_date)).dt.days

    # ---------------- sales_inventory (final table) ----------------
    keep = ["dt", "sku_id", "location_id", "sale_amount", "closing_stock", "stockout_hours",
            "stockout_flag", "estimated_demand", "estimated_lost_units"]
    for c in ["discount", "activity_flag", "holiday_flag", "precpt", "avg_temperature",
              "avg_humidity", "avg_wind_level"]:
        if c in sub.columns:
            keep.append(c)
    sales = sub[keep].rename(columns={"dt": "date", "sale_amount": "units_sold"})
    sales["date"] = sales["date"].dt.date
    sales[["estimated_demand", "estimated_lost_units"]] = sales[["estimated_demand", "estimated_lost_units"]].round(3)

    # ---------------- save ----------------
    sku_master.drop(columns=["supplier_id"]).to_csv(f"{out}/sku_master.csv", index=False)
    sku_master[["sku_id", "supplier_id"]].to_csv(f"{out}/sku_supplier_map.csv", index=False)
    location_master.to_csv(f"{out}/location_master.csv", index=False)
    supplier_master.to_csv(f"{out}/supplier_master.csv", index=False)
    sales.to_csv(f"{out}/sales_inventory.csv", index=False)
    po.to_csv(f"{out}/purchase_orders.csv", index=False)

    # ---------------- documentation ----------------
    dd = [
        ("sales_inventory", "date", "Calendar day", "REAL (dt)"),
        ("sales_inventory", "sku_id", "Product ID, format SKU-0001 (from product_id)", "DERIVED"),
        ("sales_inventory", "location_id", "Store ID, format STORE-001 (from store_id)", "DERIVED"),
        ("sales_inventory", "units_sold", "Daily sales (sale_amount) - censored during stockouts", "REAL"),
        ("sales_inventory", "closing_stock", "End-of-day stock quantity, constrained by real stockout status", "SIMULATED"),
        ("sales_inventory", "stockout_hours", "Hours of the day product was out of stock", "REAL"),
        ("sales_inventory", "stockout_flag", "1 if any stockout hour that day", "DERIVED"),
        ("sales_inventory", "estimated_demand", "units_sold scaled by in-stock share of the day (simple method)", "DERIVED"),
        ("sales_inventory", "estimated_lost_units", "estimated_demand - units_sold", "DERIVED"),
        ("sales_inventory", "discount/activity_flag/holiday_flag", "Promotion and holiday context", "REAL"),
        ("sales_inventory", "precpt/avg_temperature/avg_humidity/avg_wind_level", "Weather context", "REAL"),
        ("purchase_orders", "po_id", "Purchase order number", "SIMULATED"),
        ("purchase_orders", "supplier_id", "Supplier of the SKU", "SIMULATED"),
        ("purchase_orders", "order_date/receive_date", "When ordered / received", "SIMULATED"),
        ("purchase_orders", "lead_time_days", "receive_date - order_date", "SIMULATED"),
        ("sku_master", "sku_id, product_id, category ids, status", "SKU identifier master", "DERIVED from real ids"),
        ("location_master", "location_id, store_id, city_id, type", "Location identifier master", "DERIVED from real ids"),
        ("supplier_master", "supplier_id, supplier_name, avg_lead_days", "Supplier master", "SIMULATED"),
    ]
    pd.DataFrame(dd, columns=["table", "field", "meaning", "source"]).to_csv(f"{out}/data_dictionary.csv", index=False)

    dups = int(sales.duplicated(["date", "sku_id", "location_id"]).sum())
    checks = {
        "rows_sales_inventory": len(sales),
        "n_sku": sales.sku_id.nunique(),
        "n_locations": sales.location_id.nunique(),
        "date_from": str(sales.date.min()),
        "date_to": str(sales.date.max()),
        "n_days": sales.date.nunique(),
        "blank_sku_or_location": int(sales[["sku_id", "location_id"]].isna().sum().sum()),
        "duplicate_rows": dups,
        "negative_sales": int((sales.units_sold < 0).sum()),
        "negative_stock": int((sales.closing_stock < 0).sum()),
        "stockout_row_share_pct": round(sales.stockout_flag.mean() * 100, 2),
        "estimated_lost_units_pct_of_demand": round(
            sales.estimated_lost_units.sum() / max(sales.estimated_demand.sum(), 1e-9) * 100, 2),
        "n_purchase_orders": len(po),
        "lead_time_min_days": int(po.lead_time_days.min()),
        "lead_time_mean_days": round(po.lead_time_days.mean(), 2),
        "lead_time_max_days": int(po.lead_time_days.max()),
        "negative_lead_time": int((po.lead_time_days < 0).sum()),
    }
    pd.DataFrame(list(checks.items()), columns=["check", "result"]).to_csv(f"{out}/data_quality_report.csv", index=False)

    note = f"""# Lost demand - is it observable?

**Answer: Partly YES.** In the real data (FreshRetailNet-50K) every product-store-day has hourly stock status,
so we can see WHEN a product was out of stock. Lost demand itself (the sales that never happened) is still not
recorded directly - `units_sold` is censored (a lower bound of true demand) on stockout hours.

* Stockout rows in our subset: **{checks['stockout_row_share_pct']}%**
* Estimated lost units (simple scaling by in-stock hours): **{checks['estimated_lost_units_pct_of_demand']}% of estimated demand**
* Stock quantity, suppliers, purchase orders and lead times are **not available in public data** and are
  **simulated**; stock is constrained so it is zero whenever the real data shows an end-of-day stockout.

Limitations: short time window, perishable fresh food, one retailer, simulated supply side.
"""
    open(f"{out}/lost_demand_note.md", "w", encoding="utf-8").write(note)

    shutil.make_archive(out, "zip", out)
    return checks


if __name__ == "__main__":
    raw = load_raw()
    print("RAW shape:", raw.shape)
    print("RAW columns:", raw.columns.tolist())
    res = build(raw)
    for k, v in res.items():
        print(f"{k:40s}{v}")
    try:                                    # in Google Colab: download the zip automatically
        from google.colab import files
        files.download("week1_output.zip")
    except Exception:
        print("Saved: week1_output.zip")
