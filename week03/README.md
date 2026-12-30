# Week 03: Seasonality, stockouts and demand variability

**Task:** Plot product seasonality, stockout frequency and demand variability, inspect intermittent demand, and identify high-volume versus sparse SKUs.

**Input:** Week 02 cleaned data (`../week02/data/`). **Report:** [`Week03_Report.pdf`](Week03_Report.pdf)

## Main results
| Topic | Result |
|---|---|
| Seasonality | Weekend sales are 28.1% higher than Monday to Friday |
| Stockout frequency | Median SKU is out of stock on 39% of its days |
| Demand variability | Median CV 0.48; 90.8% of SKU-store series are smooth |
| Intermittent demand | 0.7% of series are intermittent or lumpy on in-stock days |
| High-volume SKUs | 122 SKUs (14%) make 80% of sales |
| Sparse SKUs | 24 SKUs sell rarely even when in stock |

The data covers 90 days, so only weekly seasonality can be studied.

## Run
Open `week3_eda.ipynb` in Google Colab or Jupyter and run all cells. The data is loaded from this repository.

## Files
| File | Content |
|---|---|
| `week3_eda.ipynb` | Notebook with code, charts and findings |
| `Week03_Report.pdf` | Week 03 report |
| `data/sku_profile.csv` | One row per SKU: ABC class, segment, demand type, CV, stockout share |
| `data/series_profile.csv.gz` | One row per SKU-store series: CV, ADI, CV2, demand type |
