"""
Incremental KAMIS loader -> DuckDB.

Setup (once):
    pip install playwright pandas lxml duckdb
    python -m playwright install chromium

Usage:
    python kamis_incremental.py                      # incremental, maize (product 1)
    python kamis_incremental.py --full               # full reload for the product
    python kamis_incremental.py --product 1 --product 2
    python kamis_incremental.py --html saved_page.html   # offline test, no network
    python kamis_incremental.py --show               # print DB summary only
"""
import argparse
import time
from io import StringIO
from datetime import timedelta   # add at top

import duckdb
import pandas as pd
from playwright.sync_api import sync_playwright

BASE = "https://kamis.kilimo.go.ke/site/market"
DB_PATH = "kamis.duckdb"
TABLE = "market_prices"
LOOKBACK_DAYS = 7
PER_PAGE = 500
FULL_PER_PAGE = 3000          # site's max per page, used for --full
SLEEP_BETWEEN_PAGES = 1.5
UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/124.0 Safari/537.36")

# product id -> label (add more ids here later)
PRODUCTS = {1: "dry_maize"}


# ---------------------------------------------------------------- parsing
def page_url(product: int, offset: int, per_page: int) -> str:
    path = BASE if offset == 0 else f"{BASE}/{offset}"
    return f"{path}?product={product}&per_page={per_page}"


def _price(series: pd.Series) -> pd.Series:
    # "47.78/Kg" -> 47.78 ; " - " -> NaN
    return pd.to_numeric(series.astype(str).str.extract(r"([\d.]+)")[0], errors="coerce")


def parse_table(html: str, product: int) -> pd.DataFrame:
    df = pd.read_html(StringIO(html))[0]
    df.columns = [c.strip() for c in df.columns]
    df["Date"] = pd.to_datetime(df["Date"]).dt.date
    for col in ["Commodity", "Classification", "Grade", "Sex", "Market", "County"]:
        df[col] = df[col].astype(str).str.strip()
    out = pd.DataFrame({
        "product_id": product,
        "commodity": df["Commodity"],
        "classification": df["Classification"],
        "grade": df["Grade"],
        "sex": df["Sex"],
        "market": df["Market"],
        "wholesale": _price(df["Wholesale"]),
        "retail": _price(df["Retail"]),
        "supply_volume": pd.to_numeric(df["Supply Volume"], errors="coerce"),
        "county": df["County"],
        "date": df["Date"],
    })
    # flag, don't fix: obviously bad rows stay in the table but can be filtered
    out["is_suspect"] = (
        (out["county"].str.lower() == "test")
        | (out["market"].str.lower().str.contains("test"))
        | (out["wholesale"] > 1000)
        | (out["retail"] > 1000)
        | (out["wholesale"] < 5)
        | (out["retail"] < 10)
        | (out["wholesale"] > out["retail"] * 1.5)
    )
    return out


# --------------------------------------------------------------- fetching
def fetch_since(product: int, cutoff, per_page: int) -> pd.DataFrame:
    """Walk pages newest-first until the oldest row on a page is older than cutoff."""
    cutoff = pd.Timestamp(cutoff).date() if cutoff is not None else None
    frames, offset = [], 0

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)   # try headless=False if blocked
        ctx = browser.new_context(user_agent=UA)
        page = ctx.new_page()

        while True:
            url = page_url(product, offset, per_page)
            print(f"  GET {url}")
            page.goto(url, wait_until="domcontentloaded", timeout=120000)
            try:
                page.wait_for_selector("table tbody tr", timeout=120000)
            except Exception:
                print("  no table rows -> stopping")
                break

            df = parse_table(page.content(), product)
            if df.empty:
                break

            # loud failure if site ever changes ordering (early stop relies on it)
            assert pd.Series(df["date"]).is_monotonic_decreasing, "page not newest-first"

            frames.append(df if cutoff is None else df[df["date"] >= cutoff])

            reached_old = cutoff is not None and df["date"].min() < cutoff
            if reached_old or len(df) < per_page:
                break
            offset += per_page
            time.sleep(SLEEP_BETWEEN_PAGES)

        browser.close()

    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


# ------------------------------------------------------------------- DB
def connect(path: str = DB_PATH) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect(path)
    con.execute(f"""
        CREATE TABLE IF NOT EXISTS {TABLE} (
            product_id     INTEGER,
            commodity      VARCHAR,
            classification VARCHAR,
            grade          VARCHAR,
            sex            VARCHAR,
            market         VARCHAR,
            wholesale      DOUBLE,
            retail         DOUBLE,
            supply_volume  DOUBLE,
            county         VARCHAR,
            date           DATE,
            is_suspect     BOOLEAN,
            loaded_at      TIMESTAMP DEFAULT current_timestamp
        )
    """).fetchall()
    return con


def replace_window(con, product: int, df: pd.DataFrame, cutoff) -> int:
    """Delete date >= cutoff for product, insert df. Atomic; no-op if df empty."""
    if df.empty:
        print("  nothing fetched -> leaving DB untouched")
        return 0
    cols = ["product_id", "commodity", "classification", "grade", "sex", "market",
            "wholesale", "retail", "supply_volume", "county", "date", "is_suspect"]
    cur = con.cursor()                      # fresh cursor, no pending results
    cur.register("new_rows", df[cols])
    cur.execute("BEGIN")
    try:
        if cutoff is None:
            cur.execute(f"DELETE FROM {TABLE} WHERE product_id = ?", [product])
        else:
            cur.execute(f"DELETE FROM {TABLE} WHERE product_id = ? AND date >= ?",
                        [product, cutoff])
        cur.execute(f"INSERT INTO {TABLE} ({', '.join(cols)}) "
                    f"SELECT {', '.join(cols)} FROM new_rows")
        cur.execute("COMMIT")
    except Exception:
        cur.execute("ROLLBACK")
        raise
    finally:
        cur.unregister("new_rows")
        cur.close()
    return len(df)


def watermark(con, product: int):
    return con.execute(f"SELECT MAX(date) FROM {TABLE} WHERE product_id = ?", [product]).fetchone()[0]


def show(con):
    print(con.execute(f"""
        SELECT product_id, COUNT(*) AS rows, MIN(date) AS first_date, MAX(date) AS last_date,
               SUM(is_suspect::INT) AS suspect_rows
        FROM {TABLE} GROUP BY 1 ORDER BY 1
    """).df().to_string(index=False))


# ------------------------------------------------------------------ main
def run_product(con, product: int, full: bool):
    wm = None if full else watermark(con, product)
    if wm is None:
        cutoff, per_page = None, FULL_PER_PAGE
        print(f"[product {product}] full load")
    else:
        cutoff = wm - timedelta(days=LOOKBACK_DAYS)
        per_page = PER_PAGE
        print(f"[product {product}] watermark={wm} cutoff={cutoff}")

    df = fetch_since(product, cutoff, per_page)
    n = replace_window(con, product, df, cutoff)
    print(f"[product {product}] loaded {n} rows")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--product", type=int, action="append")
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--html", help="parse a saved HTML page offline (testing)")
    ap.add_argument("--db", default=DB_PATH)
    ap.add_argument("--show", action="store_true")
    args = ap.parse_args()

    con = connect(args.db)

    if args.show:
        show(con)
        return

    if args.html:
        with open(args.html, encoding="utf-8") as f:
            df = parse_table(f.read(), (args.product or [1])[0])
        print(df.head(10).to_string())
        print(f"\nparsed {len(df)} rows, suspect={int(df['is_suspect'].sum())}, "
              f"dates {df['date'].min()} .. {df['date'].max()}")
        # idempotency test: loading the same window twice must not change row count
        product = (args.product or [1])[0]
        cutoff = df["date"].min()
        replace_window(con, product, df, cutoff)
        c1 = con.execute(f"SELECT COUNT(*) FROM {TABLE}").fetchone()[0]
        replace_window(con, product, df, cutoff)
        c2 = con.execute(f"SELECT COUNT(*) FROM {TABLE}").fetchone()[0]
        print(f"idempotent reload: {c1} == {c2} -> {c1 == c2}")
        show(con)
        return

    for pid in (args.product or list(PRODUCTS)):
        run_product(con, pid, args.full)
    show(con)


if __name__ == "__main__":
    main()
