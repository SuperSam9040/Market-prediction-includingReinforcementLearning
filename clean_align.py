"""
pipeline/clean_align.py
Phase 3 — Clean, forward-fill, and 15-minute-align raw price bars.

Reads raw_price_bars, resamples to 15-min OHLCV, forward-fills commodity
gaps (Gold/Oil off-market hours), stamps each bar with a market_open flag,
aligns all four assets to one continuous 15-min UTC grid, and writes to
clean_price_bars.

Usage:
    python -m pipeline.clean_align
    python -m pipeline.clean_align --asset BTC
    python -m pipeline.clean_align --start 2024-01-01 --end 2024-06-01
"""

import argparse, sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import pandas as pd
import psycopg2.extras
from loguru import logger
from db.connection import get_conn, log_ingestion
from config import ALL_ASSETS, RESAMPLE_INTERVAL

COMMODITY_ASSETS = {"GOLD", "OIL"}

OHLCV_AGG = {
    "open":   "first",
    "high":   "max",
    "low":    "min",
    "close":  "last",
    "volume": "sum",
}

_CREATE_TABLE = """
CREATE TABLE IF NOT EXISTS clean_price_bars (
    id          BIGSERIAL PRIMARY KEY,
    asset       VARCHAR(10)   NOT NULL,
    ts          TIMESTAMPTZ   NOT NULL,
    open        NUMERIC(20,8),
    high        NUMERIC(20,8),
    low         NUMERIC(20,8),
    close       NUMERIC(20,8),
    volume      NUMERIC(30,8),
    market_open BOOLEAN       NOT NULL DEFAULT TRUE,
    inserted_at TIMESTAMPTZ   NOT NULL DEFAULT NOW(),
    UNIQUE (asset, ts)
);
CREATE INDEX IF NOT EXISTS idx_clean_bars_asset_ts ON clean_price_bars (asset, ts DESC);
"""


# ── Schema ────────────────────────────────────────────────────────────────────

def ensure_table(conn) -> None:
    """Create clean_price_bars if it doesn't exist, and add any missing columns."""
    with conn.cursor() as cur:
        cur.execute(_CREATE_TABLE)
        # Idempotent migration: add market_open if the table pre-dates this column
        cur.execute("""
            ALTER TABLE clean_price_bars
            ADD COLUMN IF NOT EXISTS market_open BOOLEAN NOT NULL DEFAULT TRUE
        """)


# ── Database I/O ──────────────────────────────────────────────────────────────

def load_raw_bars(conn, asset: str,
                  start: str = None, end: str = None) -> pd.DataFrame:
    """Read raw_price_bars for one asset into a UTC-indexed DataFrame."""
    conditions = ["asset = %s"]
    params     = [asset]
    if start:
        conditions.append("ts >= %s")
        params.append(start)
    if end:
        conditions.append("ts < %s")
        params.append(end)
    sql = f"""
        SELECT ts AS timestamp, open, high, low, close, volume
        FROM   raw_price_bars
        WHERE  {' AND '.join(conditions)}
        ORDER  BY ts
    """
    with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
        cur.execute(sql, params)
        rows = cur.fetchall()
    if not rows:
        logger.warning(f"{asset}: no raw bars found in DB")
        return pd.DataFrame(columns=["timestamp", "open", "high", "low", "close", "volume"])
    df = pd.DataFrame(rows)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def upsert_clean_bars(conn, asset: str, df: pd.DataFrame) -> int:
    """Upsert 15-min bars (index = timestamp) into clean_price_bars."""
    if df.empty:
        return 0
    df = df.reset_index()
    records = [
        (asset,
         row.timestamp,
         float(row.open)   if pd.notna(row.open)        else None,
         float(row.high)   if pd.notna(row.high)        else None,
         float(row.low)    if pd.notna(row.low)         else None,
         float(row.close)  if pd.notna(row.close)       else None,
         float(row.volume) if pd.notna(row.volume)      else None,
         bool(row.market_open))
        for row in df.itertuples(index=False)
        if pd.notna(row.close)
    ]
    sql = """
        INSERT INTO clean_price_bars
               (asset, ts, open, high, low, close, volume, market_open)
        VALUES %s
        ON CONFLICT (asset, ts) DO UPDATE SET
            open        = EXCLUDED.open,
            high        = EXCLUDED.high,
            low         = EXCLUDED.low,
            close       = EXCLUDED.close,
            volume      = EXCLUDED.volume,
            market_open = EXCLUDED.market_open
    """
    with conn.cursor() as cur:
        psycopg2.extras.execute_values(cur, sql, records, page_size=500)
    return len(records)


# ── Transform ─────────────────────────────────────────────────────────────────

def resample_to_15min(df: pd.DataFrame) -> pd.DataFrame:
    """Set timestamp as index and resample to 15-min OHLCV bars."""
    if df.empty:
        return df
    df = df.set_index("timestamp")
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC")
    agg = {k: v for k, v in OHLCV_AGG.items() if k in df.columns}
    return df.resample(RESAMPLE_INTERVAL).agg(agg)


def apply_market_open_flag(df: pd.DataFrame, asset: str) -> pd.DataFrame:
    """
    Add market_open boolean column.

    - True  → bar came from real exchange data.
    - False → bar is synthetic (forward-filled close, off-market hours).

    For commodities the close is forward-filled so downstream models see a
    continuous price series; open/high/low/volume remain NaN for off-hours
    bars so models can distinguish real from synthetic bars.
    Crypto is 24/7; any NaN bar is a data error and gets dropped.
    """
    has_data = df["close"].notna()
    df = df.copy()
    df["market_open"] = has_data

    if asset in COMMODITY_ASSETS:
        df["close"] = df["close"].ffill()
        df = df.dropna(subset=["close"])          # drop leading pre-data rows
        filled = int((~has_data & df["close"].notna()).sum())
        if filled:
            logger.info(f"{asset}: forward-filled {filled} off-market bars")
    else:
        before = len(df)
        df = df.dropna(subset=["close"])
        if len(df) < before:
            logger.warning(f"{asset}: dropped {before - len(df)} null-close bars")

    return df


def align_to_common_grid(asset_dfs: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """
    Reindex every asset to the union of all asset timestamps.

    Bars added by the alignment step are synthetic:
    - close is forward-filled from the most recent real bar.
    - open / high / low / volume remain NaN.
    - market_open is set to False.
    """
    non_empty = [df for df in asset_dfs.values() if not df.empty]
    if len(non_empty) < 2:
        return asset_dfs

    common_idx = non_empty[0].index
    for df in non_empty[1:]:
        common_idx = common_idx.union(df.index)
    common_idx = common_idx.sort_values()

    aligned: dict[str, pd.DataFrame] = {}
    for asset, df in asset_dfs.items():
        if df.empty:
            aligned[asset] = df
            continue
        df_new = df.reindex(common_idx)
        df_new["close"]       = df_new["close"].ffill()
        df_new["market_open"] = df_new["market_open"].fillna(False).astype(bool)
        df_new = df_new.dropna(subset=["close"])
        added = len(df_new) - len(df)
        if added > 0:
            logger.debug(f"{asset}: +{added} alignment bars on common grid")
        aligned[asset] = df_new

    return aligned


def sanity_check(df: pd.DataFrame, asset: str) -> pd.DataFrame:
    """Remove structurally invalid bars (high < low)."""
    mask = df["high"].notna() & df["low"].notna() & (df["high"] < df["low"])
    bad  = int(mask.sum())
    if bad:
        logger.warning(f"{asset}: removed {bad} bars where high < low")
        df = df[~mask]
    return df


# ── Orchestration ─────────────────────────────────────────────────────────────

def run(assets: list = None, start: str = None, end: str = None) -> dict[str, int]:
    """Full Phase 3 pipeline: load → resample → ffill → align → save."""
    assets = assets or ALL_ASSETS

    with get_conn() as conn:
        ensure_table(conn)

    # ── Load & resample ───────────────────────────────────────────────────────
    asset_dfs: dict[str, pd.DataFrame] = {}
    for asset in assets:
        try:
            with get_conn() as conn:
                raw = load_raw_bars(conn, asset, start=start, end=end)
            resampled = resample_to_15min(raw)
            resampled = apply_market_open_flag(resampled, asset)
            resampled = sanity_check(resampled, asset)
            asset_dfs[asset] = resampled
            logger.info(f"{asset}: {len(raw)} raw bars → {len(resampled)} 15-min bars")
        except Exception as e:
            logger.error(f"{asset}: load/resample failed — {e}")
            log_ingestion("clean_align", asset, "error", error_msg=str(e))

    # ── Align to common 15-min grid ───────────────────────────────────────────
    if len(asset_dfs) > 1:
        asset_dfs = align_to_common_grid(asset_dfs)

    # ── Save ──────────────────────────────────────────────────────────────────
    results: dict[str, int] = {}
    for asset, df in asset_dfs.items():
        try:
            with get_conn() as conn:
                n = upsert_clean_bars(conn, asset, df)
            logger.success(f"{asset}: saved {n} clean bars")
            log_ingestion("clean_align", asset, "success", rows_saved=n)
            results[asset] = n
        except Exception as e:
            logger.error(f"{asset}: save failed — {e}")
            log_ingestion("clean_align", asset, "error", error_msg=str(e))
            results[asset] = 0

    return results


def main():
    parser = argparse.ArgumentParser(description="Phase 3: clean & align price bars")
    parser.add_argument("--asset", default=None,
                        help="BTC | ETH | GOLD | OIL  (default: all)")
    parser.add_argument("--start", default=None, help="YYYY-MM-DD inclusive")
    parser.add_argument("--end",   default=None, help="YYYY-MM-DD exclusive")
    args = parser.parse_args()

    assets  = [args.asset] if args.asset else ALL_ASSETS
    results = run(assets=assets, start=args.start, end=args.end)

    total = sum(results.values())
    logger.info(f"Done. Total clean bars saved: {total}")
    for asset, n in results.items():
        logger.info(f"  {asset}: {n}")


if __name__ == "__main__":
    main()
