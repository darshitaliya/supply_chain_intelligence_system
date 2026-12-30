# Supply Chain Intelligence System
Demand Forecasting, Inventory Optimization and Risk Prediction.

## Week 01: Data collection and identifiers
Collect SKU-level sales, stock and supplier lead-time records, define SKU and location identifiers, and document whether lost demand is observable.

**Data source:** FreshRetailNet-50K (Hugging Face, CC BY 4.0), https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K

| Field group | Source |
|---|---|
| Sales, stockout hours, store/product IDs, promotion, holiday, weather | Real (FreshRetailNet-50K) |
| `sku_id`, `location_id`, `stockout_flag`, `estimated_demand` | Derived |
| Stock quantity, suppliers, purchase orders, lead time | Simulated (not available in public data) |

**Run:** `week01/week1_full_pipeline.py` (all 4.5M rows, Google Colab, about 4 min).

Full dataset details, sample output and verification: [`week01/DATASET_DETAILS.md`](week01/DATASET_DETAILS.md)

Week 01 output (full 4.5M-row run): `week01/data/`. Report: [`week01/Week01_Report.pdf`](week01/Week01_Report.pdf).

## Week 02: Data cleaning, stock reconciliation and stockout flags
Validate values, purchase orders, dates, returns and stock movements, reconcile stock counts, and flag stockout periods where sales understate demand. 4.5M rows checked, 0 removed; 44.17% of days flagged as demand-censored (6 or more stockout hours); 674,168 stockout periods.

**Run:** `week02/week2_clean.py` (about 25 seconds). **Before modelling:** column rules in `week02/data/data_dictionary.csv`, enforced by `week02/leakage_guard.py`. Details: [`week02/README.md`](week02/README.md). Report: [`week02/Week02_Report.pdf`](week02/Week02_Report.pdf).

## Week 03: Seasonality, stockouts and demand variability
Weekday pattern, stockout frequency, demand types (smooth, erratic, intermittent, lumpy) and high-volume versus sparse SKUs. Weekend sales are 28.1% higher; 122 SKUs (14%) make 80% of sales.

**Notebook:** [`week03/week3_eda.ipynb`](week03/week3_eda.ipynb). Details: [`week03/README.md`](week03/README.md). Report: [`week03/Week03_Report.pdf`](week03/Week03_Report.pdf).
