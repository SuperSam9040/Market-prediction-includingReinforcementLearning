"""
models/rl_env.py
Phase 7a — Custom Gymnasium trading environment for MarketInsight AI.

State   : normalized feature vector at the current bar.
Actions : 0 = HOLD, 1 = BUY (go long 1 unit), 2 = SELL (close / go short).
Reward  : realized PnL of the step, minus a 0.1 % transaction cost on any
          position change.
Episode : one full asset time series (one pass through the feature matrix).

Portfolio tracking:
  cash          — current cash balance (starts at INITIAL_CASH).
  position      — current holding in units of the asset (±1 or 0).
  total_value   — cash + position * current_price.
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import numpy as np
import pandas as pd
from loguru import logger

try:
    import gymnasium as gym
    from gymnasium import spaces
    _GYM = True
except ImportError:
    try:
        import gym
        from gym import spaces
        _GYM = True
        logger.warning("Using legacy 'gym'; consider upgrading to 'gymnasium'.")
    except ImportError:
        _GYM = False
        logger.error("Neither 'gymnasium' nor 'gym' found: pip install gymnasium")
        # Provide stub so the rest of the module is still importable
        class gym:           # type: ignore
            class Env: pass
        class spaces:        # type: ignore
            @staticmethod
            def Box(*a, **kw): return None
            @staticmethod
            def Discrete(*a, **kw): return None

INITIAL_CASH    = 10_000.0
TRANSACTION_COST = 0.001       # 0.1 % of trade value

# Feature columns consumed by the environment (must match features table order)
FEATURE_COLS = [
    "ret_1", "ret_4", "ret_8", "ret_16",
    "mean_4", "mean_8", "mean_16",
    "std_4", "std_8", "std_16",
    "mom_4", "mom_16",
    "vol_20",
    "rsi_14", "macd", "macd_signal", "macd_hist",
    "bb_width", "bb_pct", "atr_14",
    "mean_sentiment", "article_count", "sentiment_velocity",
    "btc_ret_lag_1", "btc_ret_lag_4", "oil_vol_lag_1",
]

# Extra state dimensions appended to the feature vector:
#   [position, cash_ratio]
_EXTRA_DIM = 2


class TradingEnv(gym.Env):
    """
    Single-asset trading environment.

    Parameters
    ----------
    df : pd.DataFrame
        Feature matrix with a 'close' column, indexed by timestamp.
        Rows must be chronologically ordered.
    feature_cols : list[str]
        Feature columns to include in the observation.
    initial_cash : float
        Starting cash balance.
    transaction_cost : float
        Fraction of trade value charged per position change.
    """

    metadata = {"render_modes": ["human"]}

    def __init__(self,
                 df: pd.DataFrame,
                 feature_cols: list[str] = None,
                 initial_cash: float  = INITIAL_CASH,
                 transaction_cost: float = TRANSACTION_COST):
        super().__init__()

        self.feature_cols     = feature_cols or FEATURE_COLS
        self.initial_cash     = initial_cash
        self.transaction_cost = transaction_cost

        # Keep rows that have a valid close price; median-impute feature NaNs
        cols_needed = self.feature_cols + ["close"]
        self.df = df[[c for c in cols_needed if c in df.columns]].copy()
        self.df = self.df.dropna(subset=["close"])
        feat_cols_present = [c for c in self.feature_cols if c in self.df.columns]
        self.df[feat_cols_present] = self.df[feat_cols_present].fillna(
            self.df[feat_cols_present].median()
        )

        if self.df.empty:
            raise ValueError("TradingEnv: DataFrame is empty after dropping NaN rows.")

        self._prices   = self.df["close"].values.astype(np.float32)
        self._features = self._normalise(
            self.df[self.feature_cols].values.astype(np.float32)
        )
        self.n_steps  = len(self.df)
        obs_dim       = len(self.feature_cols) + _EXTRA_DIM

        self.action_space      = spaces.Discrete(3)          # 0=HOLD,1=BUY,2=SELL
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf,
            shape=(obs_dim,), dtype=np.float32,
        )

        # State (reset on each episode)
        self._step      = 0
        self._cash      = initial_cash
        self._position  = 0          # units held: -1, 0, or +1
        self._prev_val  = initial_cash

    # ── Gym interface ─────────────────────────────────────────────────────────

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._step     = 0
        self._cash     = self.initial_cash
        self._position = 0
        self._prev_val = self.initial_cash
        return self._obs(), {}

    def step(self, action: int):
        price = float(self._prices[self._step])

        # Execute trade
        reward, cost = self._execute(action, price)

        self._step += 1
        terminated = self._step >= self.n_steps - 1
        truncated  = False

        obs  = self._obs()
        info = {
            "price":       price,
            "position":    self._position,
            "cash":        self._cash,
            "total_value": self._total_value(price),
            "cost":        cost,
        }
        return obs, reward, terminated, truncated, info

    def render(self, mode: str = "human") -> None:
        price = float(self._prices[min(self._step, self.n_steps - 1)])
        print(
            f"step={self._step:5d}  price={price:10.2f}  "
            f"pos={self._position:+d}  cash={self._cash:10.2f}  "
            f"value={self._total_value(price):10.2f}"
        )

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _execute(self, action: int, price: float) -> tuple[float, float]:
        """
        Apply action, compute step reward and transaction cost.

        Returns (reward, cost).
        """
        prev_pos   = self._position
        cost       = 0.0

        if action == 1 and self._position <= 0:     # BUY
            # Close short if any, then open long
            if self._position < 0:
                self._cash    -= price            # buy back shorted unit
                cost           = price * self.transaction_cost
                self._cash    -= cost
            self._cash        -= price            # buy one unit
            cost              += price * self.transaction_cost
            self._cash        -= price * self.transaction_cost
            self._position     = 1

        elif action == 2 and self._position >= 0:   # SELL
            # Close long if any, then open short
            if self._position > 0:
                self._cash    += price            # sell held unit
                cost           = price * self.transaction_cost
                self._cash    -= cost
            self._cash        += price            # short one unit (receive proceeds)
            cost              += price * self.transaction_cost
            self._cash        -= price * self.transaction_cost
            self._position     = -1

        # HOLD: no trade, no cost

        current_val  = self._total_value(price)
        reward       = (current_val - self._prev_val) / self.initial_cash
        self._prev_val = current_val
        return float(reward), float(cost)

    def _total_value(self, price: float) -> float:
        return self._cash + self._position * price

    def _obs(self) -> np.ndarray:
        idx         = min(self._step, self.n_steps - 1)
        feat        = self._features[idx].copy()
        price       = float(self._prices[idx])
        cash_ratio  = self._cash / self.initial_cash
        extra       = np.array([float(self._position), cash_ratio], dtype=np.float32)
        return np.concatenate([feat, extra])

    @staticmethod
    def _normalise(X: np.ndarray) -> np.ndarray:
        """
        Z-score normalise each feature column using the full-series stats.
        NaN values are replaced with 0 (mean after normalisation).
        """
        mean = np.nanmean(X, axis=0)
        std  = np.nanstd(X, axis=0)
        std  = np.where(std == 0, 1.0, std)       # avoid division by zero
        X    = (X - mean) / std
        return np.nan_to_num(X, nan=0.0)


# ── Convenience factory ───────────────────────────────────────────────────────

def make_env(df: pd.DataFrame, **kwargs) -> TradingEnv:
    """Wrap TradingEnv construction; safe to call from rl_agent.py."""
    return TradingEnv(df, **kwargs)


# ── Smoke test ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys, os
    sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
    import psycopg2.extras
    from db.connection import get_conn

    asset = "BTC"
    sql = """
        SELECT ts, close,
               ret_1, ret_4, ret_8, ret_16,
               mean_4, mean_8, mean_16,
               std_4, std_8, std_16,
               mom_4, mom_16, vol_20,
               rsi_14, macd, macd_signal, macd_hist,
               bb_width, bb_pct, atr_14,
               mean_sentiment, article_count, sentiment_velocity,
               btc_ret_lag_1, btc_ret_lag_4, oil_vol_lag_1
        FROM   features
        WHERE  asset = %s
        ORDER  BY ts
    """
    with get_conn() as conn:
        with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            cur.execute(sql, (asset,))
            rows = cur.fetchall()

    df = pd.DataFrame(rows)
    df["ts"] = pd.to_datetime(df["ts"], utc=True)
    df = df.set_index("ts")
    for c in df.columns:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    env  = TradingEnv(df)
    obs, _ = env.reset()
    logger.info(f"obs shape: {obs.shape}")

    total_reward = 0.0
    done = False
    while not done:
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        done = terminated or truncated

    logger.info(f"Episode done — total reward: {total_reward:.4f}  "
                f"final value: {info['total_value']:.2f}")
