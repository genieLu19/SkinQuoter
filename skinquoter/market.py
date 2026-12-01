from contextlib import closing
from datetime import date, timedelta
from pathlib import Path
import math
import random
import sqlite3
import statistics

CATALOG = {
    "ember-field": ("Ember Circuit", "Field", 4500),
    "ember-mint": ("Ember Circuit", "Mint", 5900),
    "oxide-field": ("Oxide Bloom", "Field", 3200),
    "oxide-mint": ("Oxide Bloom", "Mint", 4200),
    "lunar-mint": ("Lunar Archive", "Mint", 11000),
}
DEMO_DATE = date(2026, 11, 30)
MIN_SALES = 8


def seed(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = random.Random(37)
    with closing(sqlite3.connect(path)) as db, db:
        db.executescript("""
        CREATE TABLE IF NOT EXISTS sale (
          sku TEXT, sold_on TEXT, seq INTEGER, price INTEGER CHECK(price > 0),
          PRIMARY KEY (sku, sold_on, seq));
        CREATE TABLE IF NOT EXISTS listing (
          id INTEGER PRIMARY KEY, sku TEXT, price INTEGER CHECK(price > 0),
          listed_on TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS watch (
          sku TEXT, target INTEGER CHECK(target > 0), PRIMARY KEY(sku, target));
        """)
        for sku, (_, _, base) in CATALOG.items():
            for age in range(120, 0, -1):
                day = DEMO_DATE - timedelta(days=age)
                count = rng.randint(1, 4) if sku != "lunar-mint" else int(age in (11, 55))
                for seq in range(count):
                    price = round(base * (1 + .001 * (120-age) + rng.gauss(0, .055)))
                    db.execute("INSERT OR IGNORE INTO sale VALUES (?,?,?,?)", (sku, day.isoformat(), seq, price))
        listings = [(1, "ember-field", 4850), (2, "ember-mint", 7600),
                    (3, "oxide-field", 3390), (4, "oxide-mint", 4690),
                    (5, "lunar-mint", 10500), (6, "ember-mint", 6300)]
        db.executemany("INSERT OR IGNORE INTO listing VALUES (?,?,?,?)",
                       [(i, s, p, (DEMO_DATE - timedelta(days=i % 3)).isoformat()) for i, s, p in listings])


def connect(path):
    db = sqlite3.connect(path)
    db.row_factory = sqlite3.Row
    return closing(db)


def history(db, sku, as_of, days):
    return [dict(row) for row in db.execute(
        """SELECT sold_on, price FROM sale WHERE sku = ? AND sold_on >= ?
           AND sold_on < ? ORDER BY sold_on, seq""",
        (sku, (as_of - timedelta(days=days)).isoformat(), as_of.isoformat()),
    )]


def summarize(rows, as_of):
    if not rows:
        return {"sales": 0, "median": None, "range": None, "last_sale_days": None}
    prices = sorted(row["price"] for row in rows)
    last_age = (as_of - date.fromisoformat(rows[-1]["sold_on"])).days
    return {
        "sales": len(prices), "median": round(statistics.median(prices)),
        "range": [prices[math.floor(.1*(len(prices)-1))], prices[math.ceil(.9*(len(prices)-1))]],
        "last_sale_days": last_age,
    }


def alternatives(db, sku, budget, as_of):
    rows = db.execute(
        """SELECT id, sku, price FROM listing WHERE price <= ? AND listed_on <= ?
           AND listed_on >= ? ORDER BY price, id""",
        (budget, as_of.isoformat(), (as_of-timedelta(days=7)).isoformat()),
    )
    candidates = []
    for row in rows:
        stats = summarize(history(db, row["sku"], as_of, 14), as_of)
        if stats["sales"] >= MIN_SALES and stats["last_sale_days"] <= 7:
            candidates.append({**dict(row), "median": stats["median"],
                               "gap_pct": round((row["price"]/stats["median"]-1)*100, 1)})
    return sorted(candidates, key=lambda x: (x["sku"] != sku, x["gap_pct"], x["price"]))[:5]


def watchlist(db, as_of):
    watches = [dict(row) for row in db.execute("SELECT sku,target FROM watch ORDER BY sku,target")]
    for item in watches:
        item["matches"] = [dict(row) for row in db.execute(
            """SELECT id, price FROM listing WHERE sku=? AND price<=? AND listed_on BETWEEN ? AND ?
               ORDER BY price,id""",
            (item["sku"], item["target"], (as_of-timedelta(days=7)).isoformat(), as_of.isoformat()),
        )]
    return watches

