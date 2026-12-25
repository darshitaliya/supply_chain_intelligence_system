# Week 02: Data cleaning, stock reconciliation and stockout flags

**Task:** Clean transaction dates, returns, stock counts and missing demand observations. Validate dates, returns and stock movements, reconcile inventory counts, and flag stockout periods where sales understate demand.

**Input:** Week 01 data (`../week01/data/`). **Report:** [`Week02_Report.pdf`](Week02_Report.pdf)

## What was done
| Step | Result |
|---|---|
| Dates (invalid, future, duplicate, missing days) | 0 found, 0 rows removed |
| Returns (negative sales moved to `returns`) | 0 in this dataset, rule tested on a small table |
| Stock reconciliation (opening + received - sold + returns = expected closing) | 58.1% match, 40.78% explained, 0 unexplained |
| Missing (censored) demand: 6 or more stockout hours | 19,87,436 rows (44.17%) flagged |
| Stockout periods (consecutive censored days) | 6,74,168 periods, average 2.95 days, longest 90 days |
| Self-tests | 7 of 7 pass |

Stock quantity, orders and lead times are simulated (Week 01), so the explained stock differences come from our own simulation rules. 117 rows have closing stock 0 but no stockout hour; they are flagged (`zero_stock_no_stockout_flag`) and kept. See Section 11 of the report.

## Run
```
python week2_clean.py <folder with week-1 parquet files> <output folder>
```
Takes about 25 seconds for all 4.5M rows. Needs pandas, numpy, pyarrow.

## Files
| File | Content |
|---|---|
| `week2_clean.py` | Full cleaning script with self-tests |
| `Week02_Report.pdf` | Week 02 report |
| `data/sales_inventory_clean.parquet` | Cleaned table, 4,500,000 rows, 30 columns (about 69 MB) |
| `data/sales_inventory_clean_sample_10k.csv` | First 10,000 rows for a quick look |
| `data/stockout_periods.parquet` / `.csv.gz` | 6,74,168 stockout periods |
| `data/data_issues_log.csv` | Every issue found and the action taken |
| `data/reconciliation_report.csv` | Stock check summary |
| `data/week2_verification.csv` | Checks and self-test results |

Read the clean file with `pd.read_parquet(...)`.
