#!/usr/bin/env python
"""Generate varied, deliberately messy sample datasets into sample_data/.

Usage: python scripts/make_sample_data.py [--out DIR] [--skip-big]
"""
from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FIRST = ["Ana", "Ben", "Chen", "Dara", "Eli", "Fatima", "Gus", "Hana", "Ivan", "Jia", "Kofi", "Lena"]
LAST = ["Smith", "Garcia", "Khan", "Nguyen", "Okafor", "Silva", "Muller", "Rossi", "Kim", "Singh"]
REGIONS = ["North", "South", "East", "West"]
PRODUCTS = ["Widget", "Gadget", "Doohickey", "Gizmo", "Thingamajig"]


def make_sales(rng, n=500):
    d = pd.date_range("2023-01-01", periods=n, freq="D")[rng.permutation(n)] if False else \
        pd.to_datetime("2023-01-01") + pd.to_timedelta(rng.integers(0, 365, n), unit="D")
    qty = rng.integers(1, 20, n)
    price = rng.choice([9.99, 14.5, 25.0, 99.0, 4.25], n)
    return pd.DataFrame({
        "order_id": [f"ORD-{i:05d}" for i in range(1, n + 1)],
        "order_date": d.strftime("%Y-%m-%d"),
        "region": rng.choice(REGIONS, n), "product": rng.choice(PRODUCTS, n),
        "customer_email": [f"user{rng.integers(1, 300)}@example.com" for _ in range(n)],
        "quantity": qty, "unit_price": price, "revenue": (qty * price).round(2),
        "returned": rng.choice(["yes", "no"], n, p=[0.1, 0.9]),
    })


def make_cryptic(rng, n=300):
    return pd.DataFrame({
        "c1": rng.integers(1000, 9999, n), "c2": rng.choice(["A", "B", "C"], n),
        "c3": rng.normal(50, 12, n).round(2),
        "X_AMT_01": rng.gamma(2, 150, n).round(2),
        "X_DT_02": (pd.to_datetime("2022-06-01") + pd.to_timedelta(rng.integers(0, 200, n), unit="D")).strftime("%Y%m%d"),
        "FLG": rng.choice(["Y", "N"], n), "v7": np.where(rng.random(n) < 0.3, np.nan, rng.random(n)),
    })


def make_messy_dates(rng, n=120):
    base = pd.to_datetime("2021-01-01") + pd.to_timedelta(rng.integers(0, 700, n), unit="D")
    fmts = ["%Y-%m-%d", "%d/%m/%Y", "%B %d, %Y", "%d %b %Y", "%Y/%m/%d"]
    vals = [d.strftime(fmts[i % len(fmts)]) for i, d in enumerate(base)]
    return pd.DataFrame({"event": [f"evt{i}" for i in range(n)], "when": vals, "ambiguous": [
        d.strftime("%d/%m/%Y") if d.day <= 12 else d.replace(day=d.day % 12 + 1).strftime("%d/%m/%Y") for d in base],
        "value": rng.integers(1, 100, n)})


def make_mixed_types(rng, n=200):
    mixed = [str(rng.integers(1, 100)) if rng.random() < 0.6 else rng.choice(["n/a?", "unknown", "see note", "TBD"]) for _ in range(n)]
    return pd.DataFrame({
        "id": range(1, n + 1), "reading": mixed,
        "zip": [f"{rng.integers(0, 99999):05d}" for _ in range(n)],
        "amount_text": [f"{rng.integers(1000, 99999):,}" for _ in range(n)],
        "ratio": [f"{rng.integers(0, 100)}%" for _ in range(n)],
    })


def make_customers_latin1(rng, n=100):
    names = ["José Álvarez", "François Dupont", "Zoë Müller", "Søren Ångström", "Chloé Béranger"]
    return pd.DataFrame({
        "client_id": range(1, n + 1), "nom": rng.choice(names, n), "ville": rng.choice(["Zürich", "São Paulo", "Köln", "Málaga"], n),
        "montant": rng.integers(10, 500, n),
    })


def make_semicolon_eu(rng, n=150):
    return pd.DataFrame({
        "Datum": (pd.to_datetime("2022-01-01") + pd.to_timedelta(rng.integers(0, 300, n), unit="D")).strftime("%d.%m.%Y"),
        "Betrag": [f"{v:.2f}".replace(".", ",") for v in rng.gamma(2, 100, n)],
        "Kategorie": rng.choice(["Miete", "Essen", "Reisen", "Freizeit"], n),
    })


def make_hr(rng, n=250):
    dept = rng.choice(["Eng", "Sales", "HR", "Ops", "Finance"], n)
    return pd.DataFrame({
        "employee_id": [f"E{i:04d}" for i in range(1, n + 1)],
        "name": [f"{rng.choice(FIRST)} {rng.choice(LAST)}" for _ in range(n)],
        "department": dept, "hire_date": (pd.to_datetime("2015-01-01") + pd.to_timedelta(rng.integers(0, 3000, n), unit="D")).strftime("%m/%d/%Y"),
        "salary": rng.normal(75000, 20000, n).round(0), "manager_id": rng.integers(1, 20, n),
        "is_remote": rng.choice([True, False], n), "phone": [f"+1-555-{rng.integers(100, 999)}-{rng.integers(1000, 9999)}" for _ in range(n)],
        "performance": rng.choice(["low", "medium", "high"], n),
    })


def make_sensors(rng, n=2000):
    ts = pd.date_range("2024-03-01", periods=n, freq="15min")
    t = np.arange(n)
    return pd.DataFrame({
        "timestamp": ts.strftime("%Y-%m-%d %H:%M:%S"), "device": rng.choice(["s-01", "s-02", "s-03"], n),
        "temperature_c": (20 + 5 * np.sin(t / 96 * 2 * np.pi) + rng.normal(0, 0.5, n)).round(2),
        "humidity": np.clip(rng.normal(55, 10, n), 0, 100).round(1),
        "battery": np.where(rng.random(n) < 0.02, np.nan, 100 - t / n * 40).round(1),
    })


def make_survey(rng, n=180):
    comments = ["Great service, will come back again soon", "The checkout process was slow and confusing for me",
                "Loved the product quality but delivery took far too long", "Support team was helpful and answered quickly",
                "Not worth the price in my opinion, expected more features", "Easy to use, clean interface and fast"]
    return pd.DataFrame({
        "respondent": range(1, n + 1), "age_group": rng.choice(["18-24", "25-34", "35-44", "45-54", "55+"], n),
        "satisfaction": rng.integers(1, 6, n), "would_recommend": rng.choice(["Yes", "No", "Maybe"], n),
        "comment": [rng.choice(comments) + f" ({rng.integers(0, 999)})" for _ in range(n)],
    })


def make_medical(rng, n=300):
    return pd.DataFrame({
        "patient_id": [f"P{i:06d}" for i in range(1, n + 1)], "age": rng.integers(18, 90, n),
        "sex": rng.choice(["M", "F"], n), "systolic_bp": rng.normal(125, 18, n).round(0),
        "diastolic_bp": rng.normal(80, 10, n).round(0), "bmi": rng.normal(27, 5, n).round(1),
        "diagnosis": rng.choice(["I10", "E11", "J45", "M54", "Z00"], n),
        "smoker": rng.choice(["never", "former", "current"], n), "admit_date": (pd.to_datetime("2023-01-01") + pd.to_timedelta(rng.integers(0, 365, n), unit="D")).strftime("%Y-%m-%d"),
        "length_of_stay": np.where(rng.random(n) < 0.1, np.nan, rng.integers(1, 15, n)),
    })


def make_finance(rng, n=220):
    amt = rng.normal(500, 800, n).round(2)
    return pd.DataFrame({
        "txn_id": [f"TX{i:07d}" for i in range(n)],
        "posted": (pd.to_datetime("2024-01-01") + pd.to_timedelta(rng.integers(0, 120, n), unit="D")).strftime("%Y-%m-%d"),
        "amount": [f"${a:,.2f}" if a >= 0 else f"(${-a:,.2f})" for a in amt],
        "fee": [f"{rng.integers(0, 50)} USD" for _ in range(n)],
        "rate": [f"{rng.random() * 10:.2f}%" for _ in range(n)],
        "account": rng.choice(["CHK-1001", "SAV-2002", "CHK-1003"], n),
        "memo": rng.choice(["rent", "payroll", "groceries", "refund", "transfer"], n),
    })


def make_junk_header(rng, n=60):
    body = pd.DataFrame({"sku": [f"S{i:04d}" for i in range(n)], "stock": rng.integers(0, 200, n), "price": rng.random(n).round(3) * 100})
    return "Inventory export\nGenerated by legacy system v2\n\n" + body.to_csv(index=False)


def make_dup_columns():
    return "name,score,score,name\nann,1,2,x\nbob,3,4,y\ncy,5,6,z\n"


def make_shop_db(path: Path, rng):
    if path.exists():
        path.unlink()
    con = sqlite3.connect(path)
    con.executescript("""
    PRAGMA foreign_keys=ON;
    CREATE TABLE customers(customer_id INTEGER PRIMARY KEY, name TEXT, email TEXT, country TEXT, signup_date TEXT);
    CREATE TABLE products(product_id INTEGER PRIMARY KEY, title TEXT, category TEXT, price REAL);
    CREATE TABLE orders(order_id INTEGER PRIMARY KEY, customer_id INTEGER REFERENCES customers(customer_id), order_date TEXT, status TEXT);
    CREATE TABLE order_items(item_id INTEGER PRIMARY KEY, order_id INTEGER REFERENCES orders(order_id),
        product_id INTEGER REFERENCES products(product_id), quantity INTEGER, discount REAL);
    CREATE VIEW order_totals AS SELECT order_id, sum(quantity) AS units FROM order_items GROUP BY order_id;
    """)
    nc, npd, no = 80, 25, 400
    con.executemany("INSERT INTO customers VALUES (?,?,?,?,?)", [
        (i, f"{rng.choice(FIRST)} {rng.choice(LAST)}", f"c{i}@mail.com", rng.choice(["US", "DE", "IN", "BR"]),
         str((pd.to_datetime("2022-01-01") + pd.Timedelta(days=int(rng.integers(0, 400)))).date())) for i in range(1, nc + 1)])
    con.executemany("INSERT INTO products VALUES (?,?,?,?)", [
        (i, f"Product {i}", rng.choice(["toys", "tools", "books", "food"]), float(round(rng.random() * 100 + 1, 2))) for i in range(1, npd + 1)])
    con.executemany("INSERT INTO orders VALUES (?,?,?,?)", [
        (i, int(rng.integers(1, nc + 1)), str((pd.to_datetime("2023-01-01") + pd.Timedelta(days=int(rng.integers(0, 365)))).date()),
         rng.choice(["shipped", "pending", "cancelled"])) for i in range(1, no + 1)])
    con.executemany("INSERT INTO order_items VALUES (?,?,?,?,?)", [
        (i, int(rng.integers(1, no + 1)), int(rng.integers(1, npd + 1)), int(rng.integers(1, 6)), float(rng.choice([0, 0, 0.1, 0.2])))
        for i in range(1, 1200)])
    con.commit()
    con.close()


def make_shop_duckdb(path: Path, sqlite_path: Path):
    import duckdb
    if path.exists():
        path.unlink()
    con = duckdb.connect(str(path))
    con.execute("CREATE TABLE dept(dept_id INTEGER PRIMARY KEY, dept_name VARCHAR)")
    con.execute("CREATE TABLE emp(emp_id INTEGER PRIMARY KEY, dept_id INTEGER REFERENCES dept(dept_id), salary DOUBLE, hired DATE)")
    con.execute("INSERT INTO dept VALUES (1,'Eng'),(2,'Sales'),(3,'Ops')")
    con.execute("INSERT INTO emp SELECT i, 1 + i % 3, 40000 + i * 137.5, DATE '2020-01-01' + CAST(i AS INTEGER) FROM range(1, 200) t(i)")
    con.close()


def make_big(path: Path, n=1_000_000):
    rng = np.random.default_rng(7)
    df = pd.DataFrame({
        "event_id": np.arange(n), "ts": (pd.to_datetime("2024-01-01") + pd.to_timedelta(rng.integers(0, 86400 * 90, n), unit="s")).strftime("%Y-%m-%d %H:%M:%S"),
        "user_id": rng.integers(1, 50_000, n), "category": rng.choice(["a", "b", "c", "d", "e"], n),
        "amount": rng.gamma(2, 20, n).round(2), "flag": rng.choice(["true", "false"], n),
        "score": np.where(rng.random(n) < 0.05, np.nan, rng.random(n)).round(4),
    })
    df.to_csv(path, index=False)


def main(out: Path | None = None, skip_big: bool = False) -> Path:
    out = Path(out or ROOT / "sample_data")
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)

    make_sales(rng).to_csv(out / "sales.csv", index=False)
    make_cryptic(rng).to_csv(out / "cryptic.csv", index=False)
    make_messy_dates(rng).to_csv(out / "messy_dates.csv", index=False)
    make_mixed_types(rng).to_csv(out / "mixed_types.csv", index=False)
    make_customers_latin1(rng).to_csv(out / "latin1_customers.csv", index=False, encoding="latin-1")
    make_customers_latin1(rng).to_csv(out / "utf16_customers.txt", index=False, encoding="utf-16")
    make_customers_latin1(rng).to_csv(out / "utf8_bom.csv", index=False, encoding="utf-8-sig")
    make_semicolon_eu(rng).to_csv(out / "semicolon_eu.csv", index=False, sep=";")
    make_hr(rng).to_csv(out / "hr.tsv", index=False, sep="\t")
    make_sensors(rng).to_csv(out / "sensors.csv", index=False)
    make_survey(rng).to_csv(out / "survey.csv", index=False)
    make_medical(rng).to_csv(out / "medical.csv", index=False)
    make_finance(rng).to_csv(out / "finance.csv", index=False)
    (out / "junk_header.csv").write_text(make_junk_header(rng))
    (out / "dup_columns.csv").write_text(make_dup_columns())

    with pd.ExcelWriter(out / "multisheet.xlsx") as xw:
        make_sales(rng, 80).to_excel(xw, sheet_name="Sales", index=False)
        make_hr(rng, 40).to_excel(xw, sheet_name="HR", index=False)
        pd.DataFrame({"note": ["see other sheets"]}).to_excel(xw, sheet_name="ReadMe", index=False)

    nested = [{"id": i, "user": {"name": f"u{i}", "address": {"city": rng.choice(["Oslo", "Lima", "Pune"])}},
               "tags": ["a", "b"][: i % 3], "score": float(rng.random())} for i in range(1, 61)]
    (out / "nested.json").write_text(json.dumps(nested))
    (out / "api_response.json").write_text(json.dumps({"status": "ok", "count": 2, "results": nested[:2] * 5}))
    with open(out / "events.jsonl", "w") as f:
        for i in range(300):
            f.write(json.dumps({"event": rng.choice(["click", "view", "buy"]), "ts": f"2024-05-{1 + i % 28:02d}T10:00:00Z",
                                "props": {"page": f"/p{i % 7}", "ms": int(rng.integers(5, 900))}}) + "\n")
    make_sales(rng, 400).to_parquet(out / "sales.parquet", index=False)

    make_shop_db(out / "shop.sqlite", rng)
    make_shop_duckdb(out / "company.duckdb", out / "shop.sqlite")

    (out / "empty_header_only.csv").write_text("a,b,c\n")
    (out / "zero_bytes.csv").write_bytes(b"")
    (out / "single_row.csv").write_text("name,value,when\nonly,42,2024-01-01\n")
    (out / "all_null.csv").write_text("a,b,c\n,,\n,,\n,,\n")
    if not skip_big:
        make_big(out / "big_1m.csv")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    ap.add_argument("--skip-big", action="store_true")
    a = ap.parse_args()
    d = main(a.out, a.skip_big)
    print(f"wrote {len(list(d.iterdir()))} files to {d}")
