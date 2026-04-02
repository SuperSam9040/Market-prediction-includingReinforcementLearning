"""
pipeline/targets.py
Phase 5 — Generate forward-looking prediction targets from the feature table.

Targets per bar (strictly no look-ahead leakage):
  ret_1h       — log return over next 4 bars  (1 hour  at 15-min cadence)
  ret_4h       — log return over next 16 bars (4 hours at 15-min cadence)
  direction_1h — 3-class label for ret_1h:  1 (>+0.5%), 0 (±0.5%), -1 (<-0.5%)
  direction_4h — same scheme for ret_4h

Usage:
    python -m pipeline.targets
    python -m pipeline.targets --asset BTC
    python -m pipeline.targets --start 2024-01-01 --end 2024-06-01
"""

import argparse, sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import numpy as np
import pandas as pd
import psycopg2.extras
from loguru import logger

from db.connection import get_conn, log_ingestion
from config import ALL_ASSETS

# 1 hour  = 4  bars at 15-min cadence
# 4 hours = 16 bars at 15-min cadence
HORIZON_1H  = 4
HORIZON_4H  = 16
THRESHOLD   = 0.005          # ±0.5 % boundary for neutral class

_CREATE_TABLE = """
CREATE TABLE IF NOT EXISTS targets (
    id           BIGSERIAL    PRIMARY KEY,
    asset        VARCHAR(10)  NOT NULL,
    ts           TIMESTAMPTZ  NOT NULL,
    ret_1h       NUMERIC(12,6),
    ret_4h       NUMERIC(12,6),
    direction_1h SMALLINT,
    direction_4h SMALLINT,
    inserted_at  TIMESTAMPTZ  NOT NULL DEFAULT NOW(),
    UNIQUE (asset, ts)
);
CREATE INDEX IF NOT EXISTS idx_targets_asset_ts ON targets (asset, ts DESC);
"""


# ── Schema ────────────────────────────────────────────────────────────────────

def ensure_table(conn) -> None:
    with conn.cursor() as cur:
        cur.execute(_CREATE_TABLE)


# ── Database I/O ──────────────────────────────────────────────────────────────

def load_close_series(conn, asset: str,
                      start: str = None, end: str = None) -> pd.Series:
    """
    Load close prices from the features table (already cleaned / aligned).
    Returns a UTC-indexed Series named 'close'.
    """
    conditions = ["asset = %s"]
    params     = [asset]
    if start:
        conditions.append("ts >= %s")
        params.append(start)
    if end:
        conditions.append("ts < %s")
        params.append(end)
    sql = f"""
        SELECT ts, close
        FROM   features
        WHERE  {' AND '.join(conditions)}
          AND  close IS NOT NULL
        ORDER  BY ts
    """
    with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
        cur.execute(sql, params)
        rows = cur.fetchall()
    if not rows:
        logger.warning(f"{asset}: no close prices in features table")
        return pd.Series(dtype=float, name="close")
    df = pd.DataFrame(rows)
    df["ts"] = pd.to_datetime(df["ts"], utc=True)
    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    return df.set_index("ts")["close"].sort_index()


def upsert_targets(conn, asset: str, df: pd.DataFrame) -> int:
    """Upsert target rows (index = ts) into the targets table."""
    if df.empty:
        return 0
    df = df.reset_index()

    def _f(v): return float(v) if pd.notna(v) else None
    def _i(v): return int(v)   if pd.notna(v) else None

    records = [
        (asset, row.ts,
         _f(row.ret_1h), _f(row.ret_4h),
         _i(row.direction_1h), _i(row.direction_4h))
        for row in df.itertuples(index=False)
    ]
    sql = """
        INSERT INTO targets (asset, ts, ret_1h, ret_4h, direction_1h, direction_4h)
        VALUES %s
        ON CONFLICT (asset, ts) DO UPDATE SET
            ret_1h       = EXCLUDED.ret_1h,
            ret_4h       = EXCLUDED.ret_4h,
            direction_1h = EXCLUDED.direction_1h,
            direction_4h = EXCLUDED.direction_4h
    """
    with conn.cursor() as cur:
        psycopg2.extras.execute_values(cur, sql, records, page_size=500)
    return len(records)


# ── Target construction ───────────────────────────────────────────────────────

def forward_log_return(close: pd.Series, horizon: int) -> pd.Series:
    """
    Compute forward log return over `horizon` bars.

    ret[t] = log( close[t + horizon] / close[t] )

    The last `horizon` bars have no future and are left as NaN.
    This is strictly leak-free: we only look forward, never backward.
    """
    future_close = close.shift(-horizon)
    return np.log(future_close / close)


def direction_label(ret: pd.Series, threshold: float = THRESHOLD) -> pd.Series:
    """
    Convert log return series into 3-class labels.

      1  →  strong up   ( ret >  threshold )
      0  →  neutral     ( |ret| <= threshold )
     -1  →  strong down ( ret < -threshold )

    NaN returns produce NaN labels.
    """
    labels = pd.Series(np.where(
        ret.isna(),         np.nan,
        np.where(ret >  threshold,  1,
        np.where(ret < -threshold, -1, 0))
    ), index=ret.index, dtype="Int64")
    return labels


def build_targets(close: pd.Series) -> pd.DataFrame:
    """Compute all targets from a close-price Series."""
    ret_1h = forward_log_return(close, HORIZON_1H)
    ret_4h = forward_log_return(close, HORIZON_4H)

    return pd.DataFrame({
        "ret_1h":       ret_1h,
        "ret_4h":       ret_4h,
        "direction_1h": direction_label(ret_1h),
        "direction_4h": direction_label(ret_4h),
    })


# ── Orchestration ─────────────────────────────────────────────────────────────

def run(assets: list = None, start: str = None, end: str = None) -> dict[str, int]:
    """Phase 5: build and save forward-looking targets for all assets."""
    assets = assets or ALL_ASSETS

    with get_conn() as conn:
        ensure_table(conn)

    results: dict[str, int] = {}
    for asset in assets:
        try:
            with get_conn() as conn:
                close = load_close_series(conn, asset, start=start, end=end)
            if close.empty:
                logger.warning(f"{asset}: empty close series — skipping")
                results[asset] = 0
                continue

            tgt = build_targets(close)

            # Only rows that have at least one non-null target are worth saving
            tgt = tgt.dropna(how="all")

            with get_conn() as conn:
                n = upsert_targets(conn, asset, tgt)

            logger.success(f"{asset}: saved {n} target rows")
            log_ingestion("targets", asset, "success", rows_saved=n)
            results[asset] = n

        except Exception as e:
            logger.error(f"{asset}: target build failed — {e}")
            log_ingestion("targets", asset, "error", error_msg=str(e))
            results[asset] = 0

    return results


def main():
    parser = argparse.ArgumentParser(description="Phase 5: build prediction targets")
    parser.add_argument("--asset", default=None, help="BTC|ETH|GOLD|OIL (default: all)")
    parser.add_argument("--start", default=None, help="YYYY-MM-DD inclusive")
    parser.add_argument("--end",   default=None, help="YYYY-MM-DD exclusive")
    args = parser.parse_args()

    assets  = [args.asset] if args.asset else ALL_ASSETS
    results = run(assets=assets, start=args.start, end=args.end)

    total = sum(results.values())
    logger.info(f"Done. Total target rows saved: {total}")
    for asset, n in results.items():
        logger.info(f"  {asset}: {n}")


if __name__ == "__main__":
    main()
