-- ─────────────────────────────────────────────────────────────────────────────
-- market_predictor schema
-- Run once: psql -U <user> -d market_predictor -f schema.sql
-- ─────────────────────────────────────────────────────────────────────────────

-- Raw OHLCV bars (crypto + commodities)
CREATE TABLE IF NOT EXISTS raw_price_bars (
    id          BIGSERIAL PRIMARY KEY,
    asset       VARCHAR(10)   NOT NULL,           -- BTC, ETH, GOLD, OIL
    source      VARCHAR(30)   NOT NULL,           -- coingecko | alpha_vantage
    ts          TIMESTAMPTZ   NOT NULL,
    open        NUMERIC(20,8),
    high        NUMERIC(20,8),
    low         NUMERIC(20,8),
    close       NUMERIC(20,8) NOT NULL,
    volume      NUMERIC(30,8),
    inserted_at TIMESTAMPTZ   NOT NULL DEFAULT NOW(),
    UNIQUE (asset, ts)
);

CREATE INDEX IF NOT EXISTS idx_price_bars_asset_ts ON raw_price_bars (asset, ts DESC);

-- Raw news articles
CREATE TABLE IF NOT EXISTS raw_news (
    id          BIGSERIAL PRIMARY KEY,
    source      VARCHAR(30)   NOT NULL,           -- gdelt | ...
    asset_tags  TEXT[],                           -- ['BTC','ETH'] etc.
    published_at TIMESTAMPTZ  NOT NULL,
    title       TEXT,
    url         TEXT          UNIQUE,
    raw_json    JSONB,
    inserted_at TIMESTAMPTZ   NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_news_published ON raw_news (published_at DESC);
CREATE INDEX IF NOT EXISTS idx_news_tags      ON raw_news USING GIN (asset_tags);

-- Raw social posts
CREATE TABLE IF NOT EXISTS raw_social (
    id          BIGSERIAL PRIMARY KEY,
    source      VARCHAR(30)   NOT NULL,           -- stocktwits | reddit
    asset_tag   VARCHAR(10)   NOT NULL,
    post_id     VARCHAR(80)   UNIQUE,
    created_at  TIMESTAMPTZ   NOT NULL,
    body        TEXT,
    sentiment   VARCHAR(10),                      -- Bullish / Bearish / NULL
    raw_json    JSONB,
    inserted_at TIMESTAMPTZ   NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_social_asset_ts ON raw_social (asset_tag, created_at DESC);

-- Cleaned 15-minute OHLCV bars (output of pipeline/clean_align.py)
CREATE TABLE IF NOT EXISTS clean_price_bars (
    id          BIGSERIAL PRIMARY KEY,
    asset       VARCHAR(10)   NOT NULL,           -- BTC, ETH, GOLD, OIL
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

-- Feature matrix (output of pipeline/features.py)
CREATE TABLE IF NOT EXISTS features (
    id                 BIGSERIAL    PRIMARY KEY,
    asset              VARCHAR(10)  NOT NULL,
    ts                 TIMESTAMPTZ  NOT NULL,
    close              NUMERIC(20,8),
    volume             NUMERIC(30,8),
    market_open        BOOLEAN,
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
    ret_1              NUMERIC(12,6),
    ret_4              NUMERIC(12,6),
    ret_8              NUMERIC(12,6),
    ret_16             NUMERIC(12,6),
    mean_4             NUMERIC(20,8),
    mean_8             NUMERIC(20,8),
    mean_16            NUMERIC(20,8),
    std_4              NUMERIC(12,6),
    std_8              NUMERIC(12,6),
    std_16             NUMERIC(12,6),
    mom_4              NUMERIC(12,6),
    mom_16             NUMERIC(12,6),
    mean_sentiment     NUMERIC(8,4),
    article_count      SMALLINT,
    sentiment_velocity NUMERIC(8,4),
    btc_ret_lag_1      NUMERIC(12,6),
    btc_ret_lag_4      NUMERIC(12,6),
    oil_vol_lag_1      NUMERIC(12,6),
    inserted_at        TIMESTAMPTZ  NOT NULL DEFAULT NOW(),
    UNIQUE (asset, ts)
);

CREATE INDEX IF NOT EXISTS idx_features_asset_ts ON features (asset, ts DESC);

-- Prediction targets (output of pipeline/targets.py)
CREATE TABLE IF NOT EXISTS targets (
    id           BIGSERIAL    PRIMARY KEY,
    asset        VARCHAR(10)  NOT NULL,
    ts           TIMESTAMPTZ  NOT NULL,
    ret_1h       NUMERIC(12,6),
    ret_4h       NUMERIC(12,6),
    direction_1h SMALLINT,                        -- 1=up, 0=neutral, -1=down
    direction_4h SMALLINT,
    inserted_at  TIMESTAMPTZ  NOT NULL DEFAULT NOW(),
    UNIQUE (asset, ts)
);

CREATE INDEX IF NOT EXISTS idx_targets_asset_ts ON targets (asset, ts DESC);

-- Ingestion log (track every run)
CREATE TABLE IF NOT EXISTS ingestion_log (
    id          BIGSERIAL PRIMARY KEY,
    source      VARCHAR(30)   NOT NULL,
    asset       VARCHAR(10),
    status      VARCHAR(10)   NOT NULL,           -- success | error
    rows_saved  INTEGER       DEFAULT 0,
    error_msg   TEXT,
    ran_at      TIMESTAMPTZ   NOT NULL DEFAULT NOW()
);
