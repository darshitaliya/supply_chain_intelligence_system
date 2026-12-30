"""
Data leakage guard for the forecasting weeks.

Leakage = the model sees information that would not be known on the day the forecast is made.
The column `model_use` in data/data_dictionary.csv says how each column may be used:

  key                 identifies the row
  target              the value to predict (its past values may be used as lags)
  known_in_advance    may be used for the forecast day itself (holiday; promotions only if planned before the forecast)
  past_only           may be used only as a lag of at least `horizon` days
  never               must not be used as a model input

Use:
  from leakage_guard import make_features, time_split
  table, features = make_features(df, horizon=7)
  train, valid, test = time_split(table)

Run `python leakage_guard.py` to test it on the real data.
"""
import os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
KEY = ["sku_id", "location_id"]
TARGET = "units_gross"


def rules():
    d = pd.read_csv(os.path.join(HERE, "data", "data_dictionary.csv"))
    d = d[d["table"] == "sales_inventory_clean"]
    return d.set_index("field")["model_use"].to_dict()


def check_columns(same_day=(), lagged=()):
    """Raise an error if a column is used in a way the data dictionary does not allow."""
    use = rules()
    for c in same_day:
        if use.get(c) != "known_in_advance":
            raise ValueError(f"LEAKAGE: '{c}' is '{use.get(c, 'not in dictionary')}', it cannot be used for the forecast day")
    for c in lagged:
        if use.get(c) not in ("past_only", "target", "known_in_advance"):
            raise ValueError(f"LEAKAGE: '{c}' is '{use.get(c, 'not in dictionary')}', it cannot be used even as a lag")


def make_features(df, horizon=7, same_day=("holiday_flag",), lagged=(TARGET, "stockout_hours")):
    """Build model inputs that use only data from `horizon` or more days before the forecast day."""
    check_columns(same_day, lagged)
    df = df.sort_values(KEY + ["date"]).reset_index(drop=True)
    if not (df.groupby(KEY, observed=True)["date"].diff().dropna() == pd.Timedelta(days=1)).all():
        raise ValueError("missing or duplicate days: a lag in rows would not be a lag in days")
    out = df[KEY + ["date", TARGET, "demand_censored", *same_day]].copy()
    out["weekday"] = out["date"].dt.dayofweek
    features = ["weekday", *same_day]
    g = df.groupby(KEY, observed=True, sort=False)
    for c in lagged:
        old = g[c].shift(horizon)
        out[f"{c}_lag{horizon}"] = old
        out[f"{c}_mean7_lag{horizon}"] = (old.groupby([df[k] for k in KEY], observed=True, sort=False)
                                          .rolling(7).mean().reset_index(level=[0, 1], drop=True).sort_index())
        features += [f"{c}_lag{horizon}", f"{c}_mean7_lag{horizon}"]
    return out, features


def time_split(table, valid_days=14, test_days=14):
    """Split by date, never at random: train is the oldest part, test is the newest part."""
    last = table["date"].max()
    test_start = last - pd.Timedelta(days=test_days - 1)
    valid_start = test_start - pd.Timedelta(days=valid_days)
    return (table[table["date"] < valid_start],
            table[(table["date"] >= valid_start) & (table["date"] < test_start)],
            table[table["date"] >= test_start])


def selftest(df, horizon=7):
    """The real test: change every value after a cut-off day. Inputs for forecasts made on that day must not change."""
    res = []
    blocked = 0
    for kw in [dict(same_day=["stockout_hours"]), dict(same_day=["estimated_demand"]), dict(lagged=["closing_stock"]),
               dict(lagged=["received"]), dict(same_day=["avg_temperature"]), dict(lagged=["not_a_column"])]:
        try:
            check_columns(**kw)
        except ValueError:
            blocked += 1
    res.append(("6 wrong uses of columns are blocked", blocked == 6))
    use = rules()
    res.append(("every column of the clean table is in the dictionary", set(df.columns) == set(use)))

    a, features = make_features(df, horizon)
    cut = pd.Timestamp("2024-06-01")
    changed = df.copy()
    later = changed["date"] > cut
    changed.loc[later, [TARGET, "stockout_hours"]] = 999.0
    b, _ = make_features(changed, horizon)
    seen = a["date"] <= cut + pd.Timedelta(days=horizon)
    res.append(("changing the future does not change the inputs", a.loc[seen, features].equals(b.loc[seen, features])))
    after = a["date"] > cut + pd.Timedelta(days=horizon)
    res.append(("the test itself works: later inputs do change", not a.loc[after, features].equals(b.loc[after, features])))

    train, valid, test = time_split(a)
    res.append(("train is before validation, validation is before test",
                train.date.max() < valid.date.min() and valid.date.max() < test.date.min()))
    res.append(("no row is lost or repeated in the split", len(train) + len(valid) + len(test) == len(a)))
    return res, (train, valid, test)


if __name__ == "__main__":
    data = pd.read_parquet(os.path.join(HERE, "data", "sales_inventory_clean.parquet"))
    some = data[["sku_id", "location_id"]].drop_duplicates().sample(2000, random_state=42)
    data = data.astype({"sku_id": str, "location_id": str}).merge(some.astype(str), on=KEY)
    result, parts = selftest(data)
    for name, ok in result:
        print("PASS" if ok else "FAIL", "-", name)
    for name, part in zip(["train", "validation", "test"], parts):
        print(f"{name:11s}{part.date.min().date()} to {part.date.max().date()}  {len(part):,} rows")
    pd.DataFrame(result, columns=["check", "result"]).to_csv(os.path.join(HERE, "data", "leakage_check.csv"), index=False)
    raise SystemExit(0 if all(ok for _, ok in result) else 1)
