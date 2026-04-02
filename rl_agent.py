"""
models/rl_agent.py
Phase 7b — Train and evaluate a PPO reinforcement-learning trading agent.

Workflow:
  1. Load feature + close data from PostgreSQL.
  2. Train PPO on BTC first (single-asset warm-up).
  3. Evaluate on held-out test set: Sharpe, cumulative return, win rate,
     max drawdown.
  4. Compare RL agent vs. buy-and-hold benchmark.
  5. Save trained agent to models/saved/.
  6. Repeat for all four assets.

Usage:
    python -m models.rl_agent
    python -m models.rl_agent --asset BTC
    python -m models.rl_agent --timesteps 500000
"""

import argparse, sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import numpy as np
import pandas as pd
import psycopg2.extras
from loguru import logger
from pathlib import Path

from db.connection import get_conn
from config import ALL_ASSETS
from models.rl_env import TradingEnv, FEATURE_COLS, INITIAL_CASH
from models.xgboost_model import chronological_split

try:
    from stable_baselines3 import PPO
    from stable_baselines3.common.env_util   import make_vec_env
    from stable_baselines3.common.callbacks  import EvalCallback, StopTrainingOnNoModelImprovement
    from stable_baselines3.common.monitor    import Monitor
    _SB3 = True
except ImportError:
    logger.error("stable-baselines3 not found: pip install stable-baselines3")
    _SB3 = False

SAVED_DIR      = Path(__file__).parent / "saved"
SAVED_DIR.mkdir(exist_ok=True)
DEFAULT_STEPS  = 200_000


# ── Data loading ──────────────────────────────────────────────────────────────

def load_features(conn, asset: str) -> pd.DataFrame:
    """
    Load feature matrix + close price for one asset.
    Returns a DatetimeIndex DataFrame, chronologically ordered.
    """
    feat_sel = ", ".join(f"f.{c}" for c in FEATURE_COLS if c != "article_count")
    sql = f"""
        SELECT f.ts, f.close, f.article_count,
               {feat_sel}
        FROM   features f
        WHERE  f.asset = %s
          AND  f.close IS NOT NULL
          AND  f.market_open = TRUE
        ORDER  BY f.ts
    """
    with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
        cur.execute(sql, (asset,))
        rows = cur.fetchall()
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    df["ts"] = pd.to_datetime(df["ts"], utc=True)
    df = df.set_index("ts").sort_index()
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df



# ── Evaluation metrics ────────────────────────────────────────────────────────

def evaluate_agent(model, env: TradingEnv) -> dict:
    """
    Run a single deterministic episode and compute performance metrics.

    Returns
    -------
    dict with keys:
        cumulative_return, sharpe_ratio, win_rate, max_drawdown, n_trades
    """
    obs, _ = env.reset()
    done   = False

    portfolio_values = [INITIAL_CASH]
    step_returns     = []
    trades           = 0
    wins             = 0

    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(int(action))
        done = terminated or truncated

        val = info["total_value"]
        portfolio_values.append(val)

        if len(portfolio_values) >= 2:
            r = (portfolio_values[-1] - portfolio_values[-2]) / portfolio_values[-2]
            step_returns.append(r)
            if r != 0:
                trades += 1
                if r > 0:
                    wins  += 1

    vals  = np.array(portfolio_values, dtype=float)
    rets  = np.array(step_returns,     dtype=float)

    cum_return  = (vals[-1] - vals[0]) / vals[0]
    sharpe      = _sharpe(rets)
    max_dd      = _max_drawdown(vals)
    win_rate    = wins / trades if trades > 0 else 0.0

    return {
        "cumulative_return": float(cum_return),
        "sharpe_ratio":      float(sharpe),
        "win_rate":          float(win_rate),
        "max_drawdown":      float(max_dd),
        "n_trades":          trades,
        "final_value":       float(vals[-1]),
    }


def buy_and_hold(df: pd.DataFrame) -> dict:
    """Buy-and-hold benchmark on the given price series."""
    prices      = df["close"].dropna().values
    if len(prices) < 2:
        return {}
    # Invest all cash in first bar, sell at last bar
    n_units     = INITIAL_CASH / prices[0]
    values      = n_units * prices
    rets        = np.diff(values) / values[:-1]
    cum_return  = (values[-1] - values[0]) / values[0]
    return {
        "cumulative_return": float(cum_return),
        "sharpe_ratio":      float(_sharpe(rets)),
        "max_drawdown":      float(_max_drawdown(values)),
    }


# ── Finance helpers ───────────────────────────────────────────────────────────

def _sharpe(returns: np.ndarray, periods_per_year: int = 365 * 96) -> float:
    """
    Annualised Sharpe ratio (risk-free = 0).
    periods_per_year = 365 days × 96 bars/day (15-min bars).
    """
    if len(returns) == 0 or returns.std() == 0:
        return 0.0
    return float(returns.mean() / returns.std() * np.sqrt(periods_per_year))


def _max_drawdown(values: np.ndarray) -> float:
    """Maximum peak-to-trough drawdown as a positive fraction."""
    peak = np.maximum.accumulate(values)
    dd   = (values - peak) / np.where(peak == 0, 1.0, peak)
    return float(-dd.min())


# ── Training ──────────────────────────────────────────────────────────────────

def train_asset(asset: str, df_train: pd.DataFrame, df_val: pd.DataFrame,
                total_timesteps: int = DEFAULT_STEPS) -> "PPO | None":
    """
    Train a PPO agent on one asset's training split.

    Returns the trained PPO model, or None on failure.
    """
    if not _SB3:
        return None

    try:
        train_env = Monitor(TradingEnv(df_train))
        eval_env  = Monitor(TradingEnv(df_val))
    except Exception as e:
        logger.error(f"{asset}: environment creation failed — {e}")
        return None

    stop_cb = StopTrainingOnNoModelImprovement(
        max_no_improvement_evals=10, min_evals=20, verbose=0
    )
    eval_cb = EvalCallback(
        eval_env,
        best_model_save_path=str(SAVED_DIR),
        log_path=str(SAVED_DIR),
        eval_freq=max(1, total_timesteps // 20),
        n_eval_episodes=3,
        deterministic=True,
        callback_after_eval=stop_cb,
        verbose=0,
    )

    model = PPO(
        "MlpPolicy", train_env,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,
        verbose=0,
    )

    logger.info(f"{asset}: training PPO for {total_timesteps:,} steps …")
    try:
        model.learn(total_timesteps=total_timesteps, callback=eval_cb,
                    progress_bar=False)
    except Exception as e:
        logger.error(f"{asset}: PPO training failed — {e}")
        return None

    save_path = SAVED_DIR / f"ppo_{asset.lower()}"
    model.save(str(save_path))
    logger.success(f"{asset}: PPO agent saved → {save_path}.zip")
    return model


# ── Per-asset pipeline ────────────────────────────────────────────────────────

def run_asset(asset: str, total_timesteps: int = DEFAULT_STEPS) -> dict:
    """Full Phase 7 pipeline for one asset."""
    with get_conn() as conn:
        df = load_features(conn, asset)

    if df.empty or len(df) < 500:
        logger.warning(f"{asset}: not enough data ({len(df)} rows) — skipping")
        return {}

    df_train, df_val, df_test = chronological_split(df)
    logger.info(
        f"{asset}: {len(df_train)} train / {len(df_val)} val / {len(df_test)} test bars"
    )

    model = train_asset(asset, df_train, df_val, total_timesteps)
    if model is None:
        return {}

    # Evaluate on test set
    try:
        test_env     = TradingEnv(df_test)
        rl_metrics   = evaluate_agent(model, test_env)
        bnh_metrics  = buy_and_hold(df_test)
    except Exception as e:
        logger.error(f"{asset}: evaluation failed — {e}")
        return {}

    # Log comparison
    logger.info(f"\n{'─'*55}")
    logger.info(f"{asset} — RL agent vs. Buy-and-Hold (test set)")
    logger.info(f"{'─'*55}")
    _log_comparison(rl_metrics, bnh_metrics)

    return {"rl": rl_metrics, "buy_and_hold": bnh_metrics}


def _log_comparison(rl: dict, bnh: dict) -> None:
    rows = [
        ("Cumulative return", rl.get("cumulative_return"), bnh.get("cumulative_return"), ".2%"),
        ("Sharpe ratio",      rl.get("sharpe_ratio"),      bnh.get("sharpe_ratio"),      ".3f"),
        ("Max drawdown",      rl.get("max_drawdown"),      bnh.get("max_drawdown"),      ".2%"),
        ("Win rate",          rl.get("win_rate"),           None,                         ".2%"),
        ("# Trades",          rl.get("n_trades"),           None,                         "d"),
    ]
    for name, rl_val, bnh_val, fmt in rows:
        rl_str  = format(rl_val,  fmt) if rl_val  is not None else "—"
        bnh_str = format(bnh_val, fmt) if bnh_val is not None else "—"
        logger.info(f"  {name:<22}  RL: {rl_str:>10}   B&H: {bnh_str:>10}")


# ── Orchestration ─────────────────────────────────────────────────────────────

def run(assets: list = None, total_timesteps: int = DEFAULT_STEPS) -> dict[str, dict]:
    """
    Run Phase 7 for all assets.

    BTC is trained first so its warm-started weights can inform other crypto
    assets in future transfer-learning extensions.
    """
    assets = assets or ALL_ASSETS
    # Ensure BTC runs first when training all
    ordered = (["BTC"] + [a for a in assets if a != "BTC"]
               if "BTC" in assets else assets)

    results: dict[str, dict] = {}
    for asset in ordered:
        try:
            results[asset] = run_asset(asset, total_timesteps=total_timesteps)
        except Exception as e:
            logger.error(f"{asset}: RL pipeline failed — {e}")
    return results


def main():
    parser = argparse.ArgumentParser(description="Phase 7: PPO RL trading agent")
    parser.add_argument("--asset",      default=None,
                        help="BTC|ETH|GOLD|OIL (default: all, BTC first)")
    parser.add_argument("--timesteps",  type=int, default=DEFAULT_STEPS,
                        help=f"PPO training steps (default: {DEFAULT_STEPS:,})")
    args = parser.parse_args()

    assets  = [args.asset] if args.asset else ALL_ASSETS
    results = run(assets=assets, total_timesteps=args.timesteps)

    logger.info("\nFinal summary:")
    for asset, res in results.items():
        rl = res.get("rl", {})
        if rl:
            logger.info(
                f"  {asset}: ret={rl.get('cumulative_return', float('nan')):.2%}  "
                f"sharpe={rl.get('sharpe_ratio', float('nan')):.3f}  "
                f"dd={rl.get('max_drawdown', float('nan')):.2%}"
            )


if __name__ == "__main__":
    main()
