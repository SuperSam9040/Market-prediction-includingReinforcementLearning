"""
pipeline/features.py
Phase 4 — Build feature matrix from clean 15-min bars + news sentiment.

Reads clean_price_bars, computes:
  • Technical indicators  (RSI, MACD, Bollinger Bands, ATR, rolling vol)
  • Price features        (lagged returns, rolling stats, momentum)
  • Sentiment features    (VADER on raw_news titles, per 15-min window)
  • Cross-asset features  (BTC return lags → ETH; OIL vol → GOLD)

Saves to the features table in PostgreSQL.

Usage:
    python -m pipeline.features
    python -m pipeline.features --asset BTC
    python -m pipeline.features --start 2024-01-01 --end 2024-06-01
"""

import argparse, sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import numpy as np
import pandas as pd
import psycopg2.extras
from loguru import logger

from db.connection import get_conn, log_ingestion
from config import ALL_ASSETS

# ── Optional heavy imports (fail gracefully) ──────────────────────────────────
try:
    import ta
    _TA_AVAILABLE = True
except ImportError:
    logger.warning("'ta' library not found — technical indicators will be skipped. "
                   "Install with: pip install ta")
    _TA_AVAILABLE = False

try:
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    _VADER_AVAILABLE = True
    _vader = SentimentIntensityAnalyzer()
except ImportError:
    logger.warning("'vaderSentiment' not found — sentiment features will be zero. "
                   "Install with: pip install vaderSentiment")
    _VADER_AVAILABLE = False
    _vader = None

_CREATE_TABLE = """
CREATE TABLE IF NOT EXISTS features (
    id                 BIGSERIAL    PRIMARY KEY,
    asset              VARCHAR(10)  NOT NULL,
    ts                 TIMESTAMPTZ  NOT NULL,
    -- base price (reference, not used as raw features in models)
    close              NUMERIC(20,8),
    volume             NUMERIC(30,8),
    market_open        BOOLEAN,
    -- technical indicators
    rsi_14             NUMERIC(12,6),
    macd               NUMERIC(12,6),
    macd_signal        NUMERIC(12,6),
    macd_hist          NUMERIC(12,6),
    bb_upper           NUMERIC(20,8),
    bb_middle          NUMERIC(20,8),
    bb_lower           NUMERIC(20,8),
    bb_width           NUMERIC(12,6),
    bb_pct             NUMERIC(12,6),
    atr_14             NUMERIC(20,8),
    vol_20             NUMERIC(12,6),
    -- lagged log returns
    ret_1              NUMERIC(12,6),
    ret_4              NUMERIC(12,6),
    ret_8              NUMERIC(12,6),
    ret_16             NUMERIC(12,6),
    -- rolling close stats
    mean_4             NUMERIC(20,8),
    mean_8             NUMERIC(20,8),
    mean_16            NUMERIC(20,8),
    std_4              NUMERIC(12,6),
    std_8              NUMERIC(12,6),
    std_16             NUMERIC(12,6),
    -- momentum (close / close_N - 1)
    mom_4              NUMERIC(12,6),
    mom_16             NUMERIC(12,6),
    -- sentiment
    mean_sentiment     NUMERIC(8,4),
    article_count      SMALLINT,
    sentiment_velocity NUMERIC(8,4),
    -- cross-asset (populated only for relevant assets)
    btc_ret_lag_1      NUMERIC(12,6),
    btc_ret_lag_4      NUMERIC(12,6),
    oil_vol_lag_1      NUMERIC(12,6),
    inserted_at        TIMESTAMPTZ  NOT NULL DEFAULT NOW(),
    UNIQUE (asset, ts)
);
CREATE INDEX IF NOT EXISTS idx_features_asset_ts ON features (asset, ts DESC);
"""

_FEATURE_COLS = [
    "close", "volume", "market_open",
    "rsi_14", "macd", "macd_signal", "macd_hist",
    "bb_upper", "bb_middle", "bb_lower", "bb_width", "bb_pct",
    "atr_14", "vol_20",
    "ret_1", "ret_4", "ret_8", "ret_16",
    "mean_4", "mean_8", "mean_16",
    "std_4", "std_8", "std_16",
    "mom_4", "mom_16",
    "mean_sentiment", "article_count", "sentiment_velocity",
    "btc_ret_lag_1", "btc_ret_lag_4", "oil_vol_lag_1",
]


# ── Schema ────────────────────────────────────────────────────────────────────

def ensure_table(conn) -> None:
    with conn.cursor() as cur:
        cur.execute(_CREATE_TABLE)


# ── Database I/O ──────────────────────────────────────────────────────────────

def load_clean_bars(conn, asset: str,
                    start: str = None, end: str = None) -> pd.DataFrame:
    """Load clean_price_bars for one asset into a UTC DatetimeIndex DataFrame."""
    conditions = ["asset = %s"]
    params     = [asset]
    if start:
        conditions.append("ts >= %s")
        params.append(start)
    if end:
        conditions.append("ts < %s")
        params.append(end)
    sql = f"""
        SELECT ts, open, high, low, close, volume, market_open
        FROM   clean_price_bars
        WHERE  {' AND '.join(conditions)}
        ORDER  BY ts
    """
    with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
        cur.execute(sql, params)
        rows = cur.fetchall()
    if not rows:
        logger.warning(f"{asset}: no clean bars found")
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    df["ts"] = pd.to_datetime(df["ts"], utc=True)
    df = df.set_index("ts").sort_index()
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["market_open"] = df["market_open"].astype(bool)
    return df


def load_news(conn, start: str = None, end: str = None) -> pd.DataFrame:
    """Load raw_news titles with timestamps and asset_tags."""
    conditions: list[str] = []
    params: list = []
    if start:
        conditions.append("published_at >= %s")
        params.append(start)
    if end:
        conditions.append("published_at < %s")
        params.append(end)
    where = ("WHERE " + " AND ".join(conditions)) if conditions else ""
    sql = f"""
        SELECT published_at, asset_tags, title
        FROM   raw_news
        {where}
        ORDER  BY published_at
    """
    with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
        cur.execute(sql, params)
        rows = cur.fetchall()
    if not rows:
        return pd.DataFrame(columns=["published_at", "asset_tags", "title"])
    df = pd.DataFrame(rows)
    df["published_at"] = pd.to_datetime(df["published_at"], utc=True)
    return df


def upsert_features(conn, asset: str, df: pd.DataFrame) -> int:
    """Upsert feature rows (index = ts) into the features table."""
    if df.empty:
        return 0
    df = df.reset_index()

    def _f(val):
        return float(val) if pd.notna(val) else None

    def _i(val):
        return int(val) if pd.notna(val) else None

    def _b(val):
        return bool(val) if pd.notna(val) else None

    records = []
    for row in df.itertuples(index=False):
        records.append((
            asset, row.ts,
            _f(getattr(row, "close",              None)),
            _f(getattr(row, "volume",             None)),
            _b(getattr(row, "market_open",        None)),
            _f(getattr(row, "rsi_14",             None)),
            _f(getattr(row, "macd",               None)),
            _f(getattr(row, "macd_signal",        None)),
            _f(getattr(row, "macd_hist",          None)),
            _f(getattr(row, "bb_upper",           None)),
            _f(getattr(row, "bb_middle",          None)),
            _f(getattr(row, "bb_lower",           None)),
            _f(getattr(row, "bb_width",           None)),
            _f(getattr(row, "bb_pct",             None)),
            _f(getattr(row, "atr_14",             None)),
            _f(getattr(row, "vol_20",             None)),
            _f(getattr(row, "ret_1",              None)),
            _f(getattr(row, "ret_4",              None)),
            _f(getattr(row, "ret_8",              None)),
            _f(getattr(row, "ret_16",             None)),
            _f(getattr(row, "mean_4",             None)),
            _f(getattr(row, "mean_8",             None)),
            _f(getattr(row, "mean_16",            None)),
            _f(getattr(row, "std_4",              None)),
            _f(getattr(row, "std_8",              None)),
            _f(getattr(row, "std_16",             None)),
            _f(getattr(row, "mom_4",              None)),
            _f(getattr(row, "mom_16",             None)),
            _f(getattr(row, "mean_sentiment",     None)),
            _i(getattr(row, "article_count",      None)),
            _f(getattr(row, "sentiment_velocity", None)),
            _f(getattr(row, "btc_ret_lag_1",      None)),
            _f(getattr(row, "btc_ret_lag_4",      None)),
            _f(getattr(row, "oil_vol_lag_1",      None)),
        ))

    cols = ",".join([
        "asset", "ts",
        "close", "volume", "market_open",
        "rsi_14", "macd", "macd_signal", "macd_hist",
        "bb_upper", "bb_middle", "bb_lower", "bb_width", "bb_pct",
        "atr_14", "vol_20",
        "ret_1", "ret_4", "ret_8", "ret_16",
        "mean_4", "mean_8", "mean_16",
        "std_4", "std_8", "std_16",
        "mom_4", "mom_16",
        "mean_sentiment", "article_count", "sentiment_velocity",
        "btc_ret_lag_1", "btc_ret_lag_4", "oil_vol_lag_1",
    ])
    update_cols = [c for c in cols.split(",") if c not in ("asset", "ts")]
    update_set  = ", ".join(f"{c} = EXCLUDED.{c}" for c in update_cols)

    sql = f"""
        INSERT INTO features ({cols})
        VALUES %s
        ON CONFLICT (asset, ts) DO UPDATE SET {update_set}
    """
    with conn.cursor() as cur:
        psycopg2.extras.execute_values(cur, sql, records, page_size=500)
    return len(records)


# ── Technical Indicators ──────────────────────────────────────────────────────

def add_technical_indicators(df: pd.DataFrame, asset: str) -> pd.DataFrame:
    """Add RSI, MACD, Bollinger Bands, ATR, rolling volatility."""
    if not _TA_AVAILABLE:
        for col in ["rsi_14", "macd", "macd_signal", "macd_hist",
                    "bb_upper", "bb_middle", "bb_lower", "bb_width", "bb_pct",
                    "atr_14", "vol_20"]:
            df[col] = np.nan
        return df

    close = df["close"]
    high  = df["high"]  if "high"  in df.columns else close
    low   = df["low"]   if "low"   in df.columns else close

    try:
        df["rsi_14"] = ta.momentum.RSIIndicator(close=close, window=14).rsi()
    except Exception as e:
        logger.warning(f"{asset}: RSI failed — {e}")
        df["rsi_14"] = np.nan

    try:
        _macd = ta.trend.MACD(close=close, window_slow=26, window_fast=12, window_sign=9)
        df["macd"]        = _macd.macd()
        df["macd_signal"] = _macd.macd_signal()
        df["macd_hist"]   = _macd.macd_diff()
    except Exception as e:
        logger.warning(f"{asset}: MACD failed — {e}")
        df[["macd", "macd_signal", "macd_hist"]] = np.nan

    try:
        _bb = ta.volatility.BollingerBands(close=close, window=20)
        df["bb_upper"]  = _bb.bollinger_hband()
        df["bb_middle"] = _bb.bollinger_mavg()
        df["bb_lower"]  = _bb.bollinger_lband()
        df["bb_width"]  = _bb.bollinger_wband()
        df["bb_pct"]    = _bb.bollinger_pband()
    except Exception as e:
        logger.warning(f"{asset}: Bollinger Bands failed — {e}")
        df[["bb_upper", "bb_middle", "bb_lower", "bb_width", "bb_pct"]] = np.nan

    try:
        df["atr_14"] = ta.volatility.AverageTrueRange(
            high=high, low=low, close=close, window=14
        ).average_true_range()
    except Exception as e:
        logger.warning(f"{asset}: ATR failed — {e}")
        df["atr_14"] = np.nan

    log_ret    = np.log(close / close.shift(1))
    df["vol_20"] = log_ret.rolling(20).std()

    return df


# ── Price Features ────────────────────────────────────────────────────────────

def add_price_features(df: pd.DataFrame) -> pd.DataFrame:
    """Lagged log returns, rolling mean/std, and momentum."""
    log_ret = np.log(df["close"] / df["close"].shift(1))

    for lag in [1, 4, 8, 16]:
        df[f"ret_{lag}"] = log_ret.shift(lag - 1).rolling(lag).sum()

    for w in [4, 8, 16]:
        df[f"mean_{w}"] = df["close"].rolling(w).mean()
        df[f"std_{w}"]  = df["close"].rolling(w).std()

    df["mom_4"]  = df["close"] / df["close"].shift(4)  - 1
    df["mom_16"] = df["close"] / df["close"].shift(16) - 1

    return df


# ── Sentiment Features ────────────────────────────────────────────────────────

def score_sentiment(title: str) -> float:
    """Return VADER compound score for one headline."""
    if not _VADER_AVAILABLE or not isinstance(title, str) or not title.strip():
        return 0.0
    return _vader.polarity_scores(title)["compound"]


def build_sentiment_series(news_df: pd.DataFrame, asset: str,
                            time_index: pd.DatetimeIndex,
                            freq: str = "15min") -> pd.DataFrame:
    """
    Aggregate news sentiment for one asset onto the 15-min time grid.

    Returns a DataFrame with columns:
        mean_sentiment, article_count, sentiment_velocity
    indexed by the same DatetimeIndex as the feature matrix.
    """
    empty = pd.DataFrame(
        {"mean_sentiment": 0.0, "article_count": 0, "sentiment_velocity": 0.0},
        index=time_index,
    )
    if news_df.empty or not _VADER_AVAILABLE:
        return empty

    mask       = news_df["asset_tags"].apply(
        lambda tags: bool(tags) and asset in {t.upper() for t in tags}
    )
    asset_news = news_df[mask].copy()
    if asset_news.empty:
        return empty

    asset_news["score"] = asset_news["title"].apply(score_sentiment)
    asset_news = asset_news.set_index("published_at").sort_index()

    agg = asset_news["score"].resample(freq).agg(
        mean_sentiment="mean",
        article_count="count",
    )
    agg = agg.reindex(time_index).fillna({"mean_sentiment": 0.0, "article_count": 0})
    agg["sentiment_velocity"] = agg["mean_sentiment"].diff().fillna(0.0)
    return agg


# ── Cross-asset Features ──────────────────────────────────────────────────────

def add_cross_asset_features(
    asset_dfs: dict[str, pd.DataFrame],
) -> dict[str, pd.DataFrame]:
    """
    BTC return lags → ETH columns  (btc_ret_lag_1, btc_ret_lag_4)
    OIL volatility  → GOLD columns (oil_vol_lag_1)
    All other assets get NaN for these columns.
    """
    # Ensure columns exist on all assets first
    for asset, df in asset_dfs.items():
        for col in ["btc_ret_lag_1", "btc_ret_lag_4", "oil_vol_lag_1"]:
            if col not in df.columns:
                df[col] = np.nan

    btc_df = asset_dfs.get("BTC")
    oil_df = asset_dfs.get("OIL")

    if btc_df is not None and "ETH" in asset_dfs:
        btc_ret = np.log(btc_df["close"] / btc_df["close"].shift(1))
        eth_df  = asset_dfs["ETH"]
        eth_df["btc_ret_lag_1"] = btc_ret.shift(1).reindex(eth_df.index)
        eth_df["btc_ret_lag_4"] = btc_ret.shift(4).reindex(eth_df.index)
        asset_dfs["ETH"] = eth_df

    if oil_df is not None and "GOLD" in asset_dfs:
        oil_log_ret  = np.log(oil_df["close"] / oil_df["close"].shift(1))
        oil_vol      = oil_log_ret.rolling(20).std()
        gold_df      = asset_dfs["GOLD"]
        gold_df["oil_vol_lag_1"] = oil_vol.shift(1).reindex(gold_df.index)
        asset_dfs["GOLD"] = gold_df

    return asset_dfs


# ── Per-asset pipeline ────────────────────────────────────────────────────────

def build_features(df: pd.DataFrame, asset: str,
                   news_df: pd.DataFrame) -> pd.DataFrame:
    """Compute all features for one asset DataFrame (index = ts)."""
    df = df.copy()
    df = add_technical_indicators(df, asset)
    df = add_price_features(df)

    sent = build_sentiment_series(news_df, asset, df.index)
    df["mean_sentiment"]     = sent["mean_sentiment"]
    df["article_count"]      = sent["article_count"].astype("Int64")
    df["sentiment_velocity"] = sent["sentiment_velocity"]

    return df


# ── Orchestration ─────────────────────────────────────────────────────────────

def run(assets: list = None, start: str = None, end: str = None) -> dict[str, int]:
    """Phase 4 pipeline: load → compute features → cross-asset → save."""
    assets = assets or ALL_ASSETS

    with get_conn() as conn:
        ensure_table(conn)

    # Load news once (shared across all assets)
    with get_conn() as conn:
        news_df = load_news(conn, start=start, end=end)
    logger.info(f"Loaded {len(news_df)} news articles")

    # Build per-asset feature DataFrames
    asset_dfs: dict[str, pd.DataFrame] = {}
    for asset in assets:
        try:
            with get_conn() as conn:
                raw = load_clean_bars(conn, asset, start=start, end=end)
            if raw.empty:
                logger.warning(f"{asset}: no clean bars — skipping features")
                continue
            feat = build_features(raw, asset, news_df)
            asset_dfs[asset] = feat
            logger.info(f"{asset}: {len(feat)} feature rows computed")
        except Exception as e:
            logger.error(f"{asset}: feature build failed — {e}")
            log_ingestion("features", asset, "error", error_msg=str(e))

    # Cross-asset enrichment (needs all assets loaded)
    if len(asset_dfs) > 1:
        asset_dfs = add_cross_asset_features(asset_dfs)

    # Save
    results: dict[str, int] = {}
    for asset, df in asset_dfs.items():
        try:
            with get_conn() as conn:
                n = upsert_features(conn, asset, df)
            logger.success(f"{asset}: saved {n} feature rows")
            log_ingestion("features", asset, "success", rows_saved=n)
            results[asset] = n
        except Exception as e:
            logger.error(f"{asset}: feature save failed — {e}")
            log_ingestion("features", asset, "error", error_msg=str(e))
            results[asset] = 0

    return results


def main():
    parser = argparse.ArgumentParser(description="Phase 4: compute feature matrix")
    parser.add_argument("--asset", default=None, help="BTC|ETH|GOLD|OIL (default: all)")
    parser.add_argument("--start", default=None, help="YYYY-MM-DD inclusive")
    parser.add_argument("--end",   default=None, help="YYYY-MM-DD exclusive")
    args = parser.parse_args()

    assets  = [args.asset] if args.asset else ALL_ASSETS
    results = run(assets=assets, start=args.start, end=args.end)

    total = sum(results.values())
    logger.info(f"Done. Total feature rows saved: {total}")
    for asset, n in results.items():
        logger.info(f"  {asset}: {n}")


if __name__ == "__main__":
    main()
