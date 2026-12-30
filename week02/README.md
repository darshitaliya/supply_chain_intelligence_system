# Week 02: Data cleaning, stock reconciliation and stockout flags

**Task:** Clean transaction dates, returns, stock counts and missing demand observations. Validate dates, returns and stock movements, reconcile inventory counts, and flag stockout periods where sales understate demand.

**Input:** Week 01 data (`../week01/data/`). **Report:** [`Week02_Report.pdf`](Week02_Report.pdf)

## What was done
| Step | Result |
|---|---|
| Validation: missing values, negative values and 1,534,626 purchase orders | 0 problems found; every rule tested on rows with known faults |
| Dates (invalid, future, duplicate, missing days) | 0 found, 0 rows removed |
| Returns (negative sales moved to `returns`) | 0 in this dataset, rule tested on a small table |
| Stock reconciliation (opening + received - sold + returns = expected closing) | 44.57% match, 28.02% negative expected stock (flagged), 26.29% explained, 0 unexplained |
| Missing (censored) demand: 6 or more stockout hours | 1,987,436 rows (44.17%) flagged |
| Stockout periods (consecutive censored days) | 674,168 periods, average 2.95 days, longest 90 days |
| Self-tests | 13 of 13 pass, and 6 of 6 leakage tests |

Stock quantity, orders and lead times are simulated (Week 01), so stock differences come from our own simulation, not from a real store.

## Changes after review
| Review comment | Change |
|---|---|
| 117 inconsistent records | Cause found by replaying the Week 01 simulation (all 4,500,000 stock values reproduced). The product sold out exactly (in 5 rows, on the day before), a tiny decimal remainder (below 0.0005) was left, so the top-up was skipped and the value was rounded to 0. Listed in `data/inconsistent_records_117.csv` |
| Validation of missing values, negative values and purchase orders | `validate_sales()` and `validate_po()`; results in `data/validation_report.csv` |
| Negative expected closing stock | No longer clipped to 0. 1,260,866 rows are flagged in `negative_expected_flag`, shortage in `stock_shortfall` |
| Six-hour limit | Compared with other limits in `data/threshold_sensitivity.csv`. It covers 93.3% of estimated lost units and keeps 55.8% of rows. It is a careful choice, not a natural limit in the data |
| Complete stockouts (24 h) | Demand cannot be estimated, so `estimated_demand` is empty on 170,717 rows. See `demand_estimate_quality` |
| Data dictionary and leakage | `data/data_dictionary.csv` has a `model_use` rule for every column; `leakage_guard.py` enforces and tests it |

## Run
```
python week2_clean.py <folder with week-1 parquet files> <output folder>
```
Takes about 25 seconds for all 4.5M rows. Needs pandas, numpy, pyarrow.

```
python leakage_guard.py
```
Tests the leakage rules on 2,000 series.

## Files
| File | Content |
|---|---|
| `week2_clean.py` | Full cleaning script with self-tests |
| `leakage_guard.py` | Safe model inputs, split by date, leakage tests |
| `Week02_Report.pdf` | Week 02 report |
| `data/sales_inventory_clean.parquet` | Cleaned table, 4,500,000 rows, 36 columns (about 75 MB) |
| `data/sales_inventory_clean_sample_10k.csv` | First 10,000 rows for a quick look |
| `data/stockout_periods.parquet` / `.csv.gz` | 674,168 stockout periods |
| `data/data_issues_log.csv` | Every issue found and the action taken |
| `data/reconciliation_report.csv` | Stock check summary |
| `data/data_dictionary.csv` | Meaning, source, type and model use of every column |
| `data/validation_report.csv` | Missing value, negative value and purchase order checks |
| `data/threshold_sensitivity.csv` | Comparison of stockout limits |
| `data/inconsistent_records_117.csv` | The 117 rows with their cause |
| `data/leakage_check.csv` | Result of the leakage tests |
| `data/rejected_rows.csv`, `data/rejected_purchase_orders.csv` | Rejected records (empty for this dataset) |
| `data/week2_verification.csv` | Checks and self-test results |

Read the clean file with `pd.read_parquet(...)`.
