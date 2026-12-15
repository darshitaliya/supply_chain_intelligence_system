# Lost demand - is it observable?

**Answer: Partly YES.** The real data (FreshRetailNet-50K) has hourly stock status for every product-store-day, so we can
see WHEN a product was out of stock. The sales that never happened are not recorded: `units_sold` is a lower bound of
true demand during stockouts.

* Rows analysed: **4,500,000** (865 SKUs x 898 stores, 90 days)
* Average stockout hours per day: **5.97 of 24**
* Days with any stockout hour: **60.02%**
* Estimated lost units (simple scaling by in-stock hours): **32.3% of estimated demand**
* Stock quantity, suppliers, purchase orders and lead times are **not in public data** and are **simulated**.

Limitations: short time window, perishable fresh food, one retailer, simulated supply side.
