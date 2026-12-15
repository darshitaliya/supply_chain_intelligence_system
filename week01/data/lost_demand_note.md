# Lost demand - is it observable?

**Answer: Partly YES.** In the real data (FreshRetailNet-50K) every product-store-day has hourly stock status,
so we can see WHEN a product was out of stock. Lost demand itself (the sales that never happened) is still not
recorded directly - `units_sold` is censored (a lower bound of true demand) on stockout hours.

* Stockout rows in our subset: **63.07%**
* Estimated lost units (simple scaling by in-stock hours): **34.09% of estimated demand**
* Stock quantity, suppliers, purchase orders and lead times are **not available in public data** and are
  **simulated**; stock is constrained so it is zero whenever the real data shows an end-of-day stockout.

Limitations: short time window, perishable fresh food, one retailer, simulated supply side.
