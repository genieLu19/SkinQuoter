"""Offline benchmark with a chronological split and prior-day features."""
import json
from pathlib import Path
from datetime import date

from .market import CATALOG, connect, history, seed, summarize


def evaluate(path):
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.feature_extraction import DictVectorizer
    from sklearn.metrics import mean_absolute_error
    from sklearn.pipeline import make_pipeline

    train, test = [], []
    cutoff = "2026-11-09"
    with connect(path) as db:
        rows = db.execute("SELECT sku,sold_on,price FROM sale ORDER BY sold_on,sku,seq").fetchall()
        features_by_day = {}
        for sku, day, price in rows:
            key = (sku, day)
            if key not in features_by_day:
                as_of = date.fromisoformat(day)
                short = summarize(history(db, sku, as_of, 7), as_of)
                recent = summarize(history(db, sku, as_of, 14), as_of)
                features_by_day[key] = (short, recent)
            short, recent = features_by_day[key]
            if recent["sales"] < 8:
                continue
            features = {"sku": sku, "median_7d": short["median"] or recent["median"],
                        "median_14d": recent["median"], "sales_14d": recent["sales"]}
            (train if day < cutoff else test).append((features, price))
    train_x, train_y = zip(*train)
    test_x, test_y = zip(*test)
    model = make_pipeline(DictVectorizer(sparse=False),
                          HistGradientBoostingRegressor(loss="absolute_error", random_state=37))
    model.fit(list(train_x), list(train_y))
    baseline = [row["median_14d"] for row in test_x]
    return {"dataset": "synthetic", "holdout_start": cutoff, "train_sales": len(train),
            "holdout_sales": len(test), "baseline_mae_rub": round(mean_absolute_error(test_y, baseline), 2),
            "model_mae_rub": round(mean_absolute_error(test_y, model.predict(list(test_x))), 2),
            "covered_skus": sorted({row["sku"] for row in test_x}),
            "catalog_skus": len(CATALOG)}


if __name__ == "__main__":
    path = Path("var/demo.sqlite")
    seed(path)
    print(json.dumps(evaluate(path), ensure_ascii=False, indent=2))

