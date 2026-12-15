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

**Run:** `week01/week1_full_pipeline.py` (all 4.5M rows, Google Colab, about 4 min) or `week01/week1_freshretailnet_pipeline.py` (small 5-store subset).

Full dataset details, sample output and verification: [`week01/DATASET_DETAILS.md`](week01/DATASET_DETAILS.md)

Week 01 output: `week01/data/` (CSV files + lost demand note) and `week01/week1_output.zip` (same files, zipped). Report will be added to `week01/`.
