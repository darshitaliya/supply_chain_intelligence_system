"""
WEEK 1 - FULL DATASET version (all ~4.5 million rows of FreshRetailNet-50K train split)
Supply Chain Intelligence System: Demand Forecasting, Inventory Optimization, Risk Prediction

Run in Google Colab as ONE cell (needs ~8 GB RAM: use a normal Colab runtime, not a tiny one).
    !pip install -q huggingface_hub pyarrow numba
    exec(open("week1_full_pipeline.py").read())      # or just paste this file into a cell

REAL      : sales (sale_amount), hourly stockout status, store/product ids, categories, promo, holiday, weather
DERIVED   : sku_id, location_id, stockout_flag, estimated_demand, estimated_lost_units
SIMULATED : closing_stock, suppliers, purchase orders, lead time (not available in public data)

Output folder  week1_full_output/ :
  sales_inventory.parquet (+ .csv.gz), purchase_orders.parquet (+ .csv.gz),
  sku_master.csv, location_master.csv, supplier_master.csv, sku_supplier_map.csv,
  data_dictionary.csv, data_quality_report.csv, lost_demand_note.md,
  sales_inventory_sample_10k.csv  (small preview, fine for GitHub)
"""
import os, sys, time
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

SEED = 42
N_SUPPLIERS = 20
OUT = "week1_full_output"
PARQUET_PATH = None          # set to a local train.parquet path to skip the download
T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


# ---------------- optional speed-up (works without numba too, just slower) ----------------
try:
    from numba import njit
except Exception:                      # pragma: no cover
    def njit(*a, **k):
        def deco(f):
            return f
        return deco if not (a and callable(a[0])) else a[0]


@njit(cache=False)
def simulate(starts, ends, sold, eod_out, lead, seed):
    """Per series (SKU x store): simulate stock + purchase orders. Real end-of-day stockout always wins."""
    np.random.seed(seed)
    n = len(sold)
    closing = np.zeros(n)
    po_order_row = np.empty(n, np.int64)
    po_recv_row = np.full(n, -1, np.int64)
    po_qty = np.empty(n)
    po_grp = np.empty(n, np.int64)
    npo = 0
    for g in range(len(starts)):
        a = starts[g]
        b = ends[g]
        L = lead[g]
        m = 0.0
        for i in range(a, b):
            m += sold[i]
        avg = max(m / (b - a), 0.05)
        rp = avg * (L + 1)
        oq = avg * 5.0
        stock = oq
        pipe_t = np.empty(256, np.int64)
        pipe_po = np.empty(256, np.int64)
        k_pipe = 0
        for t in range(b - a):
            k = 0
            for i in range(k_pipe):
                if pipe_t[i] <= t:
                    stock += oq
                    po_recv_row[pipe_po[i]] = a + t
                else:
                    pipe_t[k] = pipe_t[i]
                    pipe_po[k] = pipe_po[i]
                    k += 1
            k_pipe = k
            stock = max(stock - sold[a + t], 0.0)
            if eod_out[a + t] == 1:
                stock = 0.0
            elif stock == 0.0:
                stock = avg * 0.25
            if stock + k_pipe * oq <= rp and k_pipe < 255:
                lt = max(1, int(round(np.random.gamma(4.0, L / 4.0))))
                po_order_row[npo] = a + t
                po_qty[npo] = oq
                po_grp[npo] = g
                pipe_t[k_pipe] = t + lt
                pipe_po[k_pipe] = npo
                k_pipe += 1
                npo += 1
            closing[a + t] = stock
    return closing, po_order_row[:npo], po_recv_row[:npo], po_qty[:npo], po_grp[:npo]


def get_parquet():
    if PARQUET_PATH and os.path.exists(PARQUET_PATH):
        return PARQUET_PATH
    from huggingface_hub import hf_hub_download
    log("downloading train.parquet from Hugging Face (about 100 MB) ...")
    return hf_hub_download(repo_id="Dingdong-Inc/FreshRetailNet-50K", filename="data/train.parquet",
                           repo_type="dataset")


def run(path, out=OUT):
    os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(SEED)
    schema = pq.read_schema(path).names
    log(f"columns in file: {schema}")
    need = ["store_id", "product_id", "dt", "sale_amount"]
    assert all(c in schema for c in need), f"missing columns {[c for c in need if c not in schema]}"
    use = [c for c in ["city_id", "store_id", "management_group_id", "first_category_id", "second_category_id",
                       "third_category_id", "product_id", "dt", "sale_amount", "hours_stock_status",
                       "stock_hour6_22_cnt", "discount", "activity_flag", "holiday_flag", "precpt",
                       "avg_temperature", "avg_humidity", "avg_wind_level"] if c in schema]
    tbl = pq.read_table(path, columns=use)          # hours_sale (big list column) is NOT loaded
    log(f"loaded {tbl.num_rows:,} rows")

    # ---- stockout hours (real) without turning lists into python objects ----
    if "hours_stock_status" in tbl.column_names:
        col = tbl.column("hours_stock_status").combine_chunks()
        flat = col.values.to_numpy(zero_copy_only=False)
        hs = flat.reshape(len(col), -1)
        stockout_hours = hs.sum(axis=1).astype(np.float32)
        eod_out = (hs[:, -1] > 0).astype(np.int8)
        del flat, hs, col
        tbl = tbl.drop(["hours_stock_status"])
    else:
        stockout_hours = tbl.column("stock_hour6_22_cnt").to_numpy().astype(np.float32)
        eod_out = (stockout_hours > 0).astype(np.int8)
    df = tbl.to_pandas()
    del tbl
    df["stockout_hours"] = stockout_hours
    df["end_of_day_stockout"] = eod_out
    df["dt"] = pd.to_datetime(df["dt"])
    df = df.sort_values(["store_id", "product_id", "dt"], kind="stable").reset_index(drop=True)
    log("sorted by store, product, date")

    # ---- ids + derived (real-based) ----
    df["sku_id"] = "SKU-" + df.product_id.astype(int).astype(str).str.zfill(4)
    df["location_id"] = "STORE-" + df.store_id.astype(int).astype(str).str.zfill(3)
    df["stockout_flag"] = (df.stockout_hours > 0).astype(np.int8)
    share = (24 - df.stockout_hours).clip(lower=4) / 24.0
    df["estimated_demand"] = np.where(df.stockout_flag == 1, df.sale_amount / share, df.sale_amount)
    df["estimated_lost_units"] = (df.estimated_demand - df.sale_amount).clip(lower=0)

    # ---- master tables ----
    cats = [c for c in ["first_category_id", "second_category_id", "third_category_id"] if c in df.columns]
    sku_master = df.groupby("sku_id", sort=True).agg(product_id=("product_id", "first"),
                                                     **{c: (c, "first") for c in cats}).reset_index()
    sku_master["status"] = "Active"
    sku_master["supplier_id"] = [f"SUP-{(int(p) % N_SUPPLIERS) + 1:02d}" for p in sku_master.product_id]
    lcols = [c for c in ["city_id", "management_group_id"] if c in df.columns]
    location_master = df.groupby("location_id", sort=True).agg(store_id=("store_id", "first"),
                                                               **{c: (c, "first") for c in lcols}).reset_index()
    location_master["type"] = "store"
    supplier_master = pd.DataFrame({"supplier_id": [f"SUP-{i + 1:02d}" for i in range(N_SUPPLIERS)],
                                    "supplier_name": [f"Supplier {i + 1}" for i in range(N_SUPPLIERS)],
                                    "avg_lead_days": rng.integers(1, 5, N_SUPPLIERS)})
    log(f"masters: {len(sku_master)} SKUs, {len(location_master)} locations, {len(supplier_master)} suppliers")

    # ---- simulation of stock + purchase orders (SIMULATED) ----
    key = df.store_id.values.astype(np.int64) * 100000 + df.product_id.values.astype(np.int64)
    change = np.flatnonzero(np.diff(key)) + 1
    starts = np.concatenate([[0], change]).astype(np.int64)
    ends = np.concatenate([change, [len(df)]]).astype(np.int64)
    grp_prod = df.product_id.values[starts]
    lead_arr = supplier_master.avg_lead_days.values[(grp_prod % N_SUPPLIERS).astype(int)].astype(np.float64)
    log(f"{len(starts):,} store-product series; simulating stock and orders ...")
    closing, o_row, r_row, qty, grp = simulate(starts, ends, df.sale_amount.values.astype(np.float64),
                                               df.end_of_day_stockout.values.astype(np.int8), lead_arr, SEED)
    df["closing_stock"] = np.round(closing, 3)
    log(f"simulation done: {len(o_row):,} orders placed")

    ok = r_row >= 0                                   # drop orders still in transit at the end
    o_row, r_row, qty, grp = o_row[ok], r_row[ok], qty[ok], grp[ok]
    po = pd.DataFrame({
        "po_id": ["PO-" + str(i + 1).zfill(7) for i in range(len(o_row))],
        "sku_id": df.sku_id.values[o_row],
        "location_id": df.location_id.values[o_row],
        "supplier_id": ["SUP-" + str(int(p) % N_SUPPLIERS + 1).zfill(2) for p in df.product_id.values[o_row]],
        "order_date": df.dt.values[o_row],
        "receive_date": df.dt.values[r_row],
        "qty_ordered": np.round(qty, 2),
        "qty_received": np.round(qty, 2)})
    po["lead_time_days"] = (po.receive_date - po.order_date).dt.days
    po["order_date"] = po.order_date.dt.date
    po["receive_date"] = po.receive_date.dt.date

    # ---- final sales_inventory table ----
    keep = ["dt", "sku_id", "location_id", "sale_amount", "closing_stock", "stockout_hours", "stockout_flag",
            "estimated_demand", "estimated_lost_units"] + [c for c in
            ["discount", "activity_flag", "holiday_flag", "precpt", "avg_temperature", "avg_humidity",
             "avg_wind_level"] if c in df.columns]
    sales = df[keep].rename(columns={"dt": "date", "sale_amount": "units_sold"})
    sales["estimated_demand"] = sales.estimated_demand.round(3)
    sales["estimated_lost_units"] = sales.estimated_lost_units.round(3)
    sales["date"] = sales.date.dt.date

    # ---- save ----
    sku_master.drop(columns=["supplier_id"]).to_csv(f"{out}/sku_master.csv", index=False)
    sku_master[["sku_id", "supplier_id"]].to_csv(f"{out}/sku_supplier_map.csv", index=False)
    location_master.to_csv(f"{out}/location_master.csv", index=False)
    supplier_master.to_csv(f"{out}/supplier_master.csv", index=False)
    sales.to_parquet(f"{out}/sales_inventory.parquet", index=False)
    po.to_parquet(f"{out}/purchase_orders.parquet", index=False)
    log("parquet files saved; writing csv.gz (a few minutes) ...")
    sales.to_csv(f"{out}/sales_inventory.csv.gz", index=False, compression="gzip")
    po.to_csv(f"{out}/purchase_orders.csv.gz", index=False, compression="gzip")
    sales.head(10000).to_csv(f"{out}/sales_inventory_sample_10k.csv", index=False)

    # ---- documentation + verification ----
    dd = [("sales_inventory", "date", "Calendar day", "REAL (dt)"),
          ("sales_inventory", "sku_id", "SKU-0000 format from product_id", "DERIVED"),
          ("sales_inventory", "location_id", "STORE-000 format from store_id", "DERIVED"),
          ("sales_inventory", "units_sold", "Daily sales (sale_amount), censored during stockouts", "REAL"),
          ("sales_inventory", "closing_stock", "End-of-day stock quantity, forced to 0 on real stockout days", "SIMULATED"),
          ("sales_inventory", "stockout_hours", "Hours of the day product was out of stock", "REAL"),
          ("sales_inventory", "stockout_flag", "1 if any stockout hour that day", "DERIVED"),
          ("sales_inventory", "estimated_demand", "units_sold scaled by in-stock share of day (in-stock share >= 4h)", "DERIVED"),
          ("sales_inventory", "estimated_lost_units", "estimated_demand - units_sold", "DERIVED"),
          ("sales_inventory", "discount/activity_flag/holiday_flag", "Promotion and holiday context", "REAL"),
          ("sales_inventory", "precpt/avg_temperature/avg_humidity/avg_wind_level", "Weather context", "REAL"),
          ("purchase_orders", "po_id, order_date, receive_date, qty_*", "Purchase orders", "SIMULATED"),
          ("purchase_orders", "supplier_id", "Supplier of the SKU", "SIMULATED"),
          ("purchase_orders", "lead_time_days", "receive_date - order_date", "SIMULATED"),
          ("sku_master", "sku_id, product_id, category ids, status", "SKU identifier master", "DERIVED from real ids"),
          ("location_master", "location_id, store_id, city_id, type", "Location identifier master", "DERIVED from real ids"),
          ("supplier_master", "supplier_id, supplier_name, avg_lead_days", "Supplier master", "SIMULATED")]
    pd.DataFrame(dd, columns=["table", "field", "meaning", "source"]).to_csv(f"{out}/data_dictionary.csv", index=False)

    lead = po.lead_time_days
    checks = {
        "rows_sales_inventory": len(sales), "n_sku": sales.sku_id.nunique(),
        "n_locations": sales.location_id.nunique(), "n_series": len(starts),
        "date_from": str(sales.date.min()), "date_to": str(sales.date.max()), "n_days": sales.date.nunique(),
        "blank_sku_or_location": int(sales[["sku_id", "location_id"]].isna().sum().sum()),
        "duplicate_rows": int(sales.duplicated(["date", "sku_id", "location_id"]).sum()),
        "negative_sales": int((sales.units_sold < 0).sum()), "negative_stock": int((sales.closing_stock < 0).sum()),
        "avg_stockout_hours_per_day": round(float(sales.stockout_hours.mean()), 2),
        "stockout_day_share_pct": round(float(sales.stockout_flag.mean() * 100), 2),
        "estimated_lost_units_pct_of_demand": round(float(sales.estimated_lost_units.sum() /
                                                          max(sales.estimated_demand.sum(), 1e-9) * 100), 2),
        "n_purchase_orders": len(po), "lead_time_min_days": int(lead.min()),
        "lead_time_mean_days": round(float(lead.mean()), 2), "lead_time_max_days": int(lead.max()),
        "negative_lead_time": int((lead < 0).sum())}
    pd.DataFrame(list(checks.items()), columns=["check", "result"]).to_csv(f"{out}/data_quality_report.csv", index=False)
    open(f"{out}/lost_demand_note.md", "w", encoding="utf-8").write(f"""# Lost demand - is it observable?

**Answer: Partly YES.** The real data (FreshRetailNet-50K) has hourly stock status for every product-store-day, so we can
see WHEN a product was out of stock. The sales that never happened are not recorded: `units_sold` is a lower bound of
true demand during stockouts.

* Rows analysed: **{checks['rows_sales_inventory']:,}** ({checks['n_sku']} SKUs x {checks['n_locations']} stores, {checks['n_days']} days)
* Average stockout hours per day: **{checks['avg_stockout_hours_per_day']} of 24**
* Days with any stockout hour: **{checks['stockout_day_share_pct']}%**
* Estimated lost units (simple scaling by in-stock hours): **{checks['estimated_lost_units_pct_of_demand']}% of estimated demand**
* Stock quantity, suppliers, purchase orders and lead times are **not in public data** and are **simulated**.

Limitations: short time window, perishable fresh food, one retailer, simulated supply side.
""")
    return checks


if __name__ == "__main__" or "get_ipython" in globals() or True:
    p = get_parquet()
    res = run(p)
    for k, v in res.items():
        print(f"{k:40s}{v}")
    log("DONE. Folder: " + OUT)
    try:
        import shutil
        shutil.make_archive(OUT, "zip", OUT)
        log("zip created: " + OUT + ".zip")
    except Exception as e:
        print("zip failed:", e)
