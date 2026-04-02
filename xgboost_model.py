"""
models/xgboost_model.py
Phase 6 — Train Ridge regression baseline + XGBoost direction classifier.

Pipeline:
  1. Load features + targets from PostgreSQL, join on (asset, ts).
  2. Chronological 70 / 15 / 15 train / val / test split.
  3. Walk-forward validation on val set.
  4. Ridge regression baseline  — price features only, predicts ret_1h.
  5. XGBoost classifier          — all features,       predicts direction_1h.
  6. Evaluate: accuracy, F1-macro, directional accuracy, MAE.
  7. Save models to models/saved/.
  8. SHAP explainability — top-10 features per asset, save summary plot.

Usage:
    python -m models.xgboost_model
    python -m models.xgboost_model --asset BTC
    python -m models.xgboost_model --no-shap
"""

import argparse, sys, os, warnings
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
warnings.filterwarnings("ignore", category=UserWarning)

import joblib
import numpy as np
import pandas as pd
import psycopg2.extras
from loguru import logger
from pathlib import Path

from db.connection import get_conn
from config import ALL_ASSETS

# ── Optional imports ──────────────────────────────────────────────────────────
try:
    from sklearn.linear_model   import Ridge
    from sklearn.preprocessing  import StandardScaler
    from sklearn.metrics        import (accuracy_score, f1_score,
                                        mean_absolute_error)
    _SKLEARN = True
except ImportError:
    logger.error("scikit-learn not found: pip install scikit-learn")
    _SKLEARN = False

try:
    import xgboost as xgb
    _XGB = True
except ImportError:
    logger.error("xgboost not found: pip install xgboost")
    _XGB = False

try:
    import shap
    _SHAP = True
except ImportError:
    logger.warning("shap not found — SHAP analysis disabled: pip install shap")
    _SHAP = False

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _MPL = True
except ImportError:
    _MPL = False

SAVED_DIR = Path(__file__).parent / "saved"
SAVED_DIR.mkdir(exist_ok=True)

# XGBoost hyperparameters — shared between walk-forward and final training
_XGB_PARAMS = dict(
    n_estimators=400, max_depth=6, learning_rate=0.03,
    subsample=0.8, colsample_bytree=0.7, min_child_weight=5,
    gamma=0.1, reg_alpha=0.1, reg_lambda=1.0,
    use_label_encoder=False, eval_metric="mlogloss",
    random_state=42, verbosity=0,
    early_stopping_rounds=30,
)

# Features used by the Ridge baseline (price-derived only)
PRICE_FEATURES = [
    "ret_1", "ret_4", "ret_8", "ret_16",
    "mean_4", "mean_8", "mean_16",
    "std_4", "std_8", "std_16",
    "mom_4", "mom_16",
    "vol_20",
]

# All features used by XGBoost (superset of PRICE_FEATURES)
ALL_FEATURES = PRICE_FEATURES + [
    "rsi_14", "macd", "macd_signal", "macd_hist",
    "bb_width", "bb_pct", "atr_14",
    "mean_sentiment", "article_count", "sentiment_velocity",
    "btc_ret_lag_1", "btc_ret_lag_4", "oil_vol_lag_1",
]


# ── Database I/O ──────────────────────────────────────────────────────────────

def load_dataset(conn, asset: str) -> pd.DataFrame:
    """
    Join features and targets on (asset, ts).
    Returns a DataFrame indexed by ts, sorted chronologically.
    """
    sql = """
        SELECT f.ts,
               f.close, f.volume, f.market_open,
               f.rsi_14, f.macd, f.macd_signal, f.macd_hist,
               f.bb_upper, f.bb_middle, f.bb_lower, f.bb_width, f.bb_pct,
               f.atr_14, f.vol_20,
               f.ret_1, f.ret_4, f.ret_8, f.ret_16,
               f.mean_4, f.mean_8, f.mean_16,
               f.std_4, f.std_8, f.std_16,
               f.mom_4, f.mom_16,
               f.mean_sentiment, f.article_count, f.sentiment_velocity,
               f.btc_ret_lag_1, f.btc_ret_lag_4, f.oil_vol_lag_1,
               t.ret_1h, t.ret_4h, t.direction_1h, t.direction_4h
        FROM   features f
        JOIN   targets  t USING (asset, ts)
        WHERE  f.asset = %s
          AND  f.market_open = TRUE
          AND  t.direction_1h IS NOT NULL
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
        if col not in ("direction_1h", "direction_4h"):
            df[col] = pd.to_numeric(df[col], errors="coerce")
        else:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("Int64")
    return df


# ── Splits ────────────────────────────────────────────────────────────────────

def chronological_split(df: pd.DataFrame,
                        train_frac: float = 0.70,
                        val_frac:   float = 0.15,
                        ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """70 / 15 / 15 chronological split — no shuffling, no leakage."""
    n       = len(df)
    n_train = int(n * train_frac)
    n_val   = int(n * val_frac)
    train = df.iloc[:n_train]
    val   = df.iloc[n_train : n_train + n_val]
    test  = df.iloc[n_train + n_val :]
    return train, val, test


# ── Walk-forward validation ───────────────────────────────────────────────────

def walk_forward_val(df_train: pd.DataFrame, df_val: pd.DataFrame,
                     feature_cols: list[str],
                     n_splits: int = 5) -> list[dict]:
    """
    Walk-forward validation on the val set.

    At each fold the model is retrained on all available history up to that
    point and evaluated on the next chunk of the val set.
    Returns a list of per-fold metric dicts.
    """
    if not _XGB:
        return []
    chunk_size = max(1, len(df_val) // n_splits)
    full_train = df_train.copy()
    fold_results = []

    for i in range(n_splits):
        val_chunk = df_val.iloc[i * chunk_size : (i + 1) * chunk_size]
        if val_chunk.empty:
            break

        X_tr, y_tr = _prepare(full_train, feature_cols, "direction_1h", cast_target_int=True)
        X_vl, y_vl = _prepare(val_chunk,  feature_cols, "direction_1h", cast_target_int=True,
                               medians=X_tr.median())

        if X_tr.empty or X_vl.empty:
            continue

        # Walk-forward uses lighter params (no early stopping — no eval set)
        wf_params = {k: v for k, v in _XGB_PARAMS.items()
                     if k != "early_stopping_rounds"}
        wf_params.update(n_estimators=200, max_depth=5, learning_rate=0.05)
        model = xgb.XGBClassifier(**wf_params)
        model.fit(X_tr, y_tr + 1)          # shift labels to 0/1/2 for XGB
        preds = model.predict(X_vl) - 1    # shift back to -1/0/1

        acc = accuracy_score(y_vl, preds)
        f1  = f1_score(y_vl, preds, average="macro", zero_division=0)
        fold_results.append({"fold": i + 1, "accuracy": acc, "f1_macro": f1,
                              "n_train": len(X_tr), "n_val": len(X_vl)})

        # Extend train with this val chunk for the next fold
        full_train = pd.concat([full_train, val_chunk])

    return fold_results


# ── Helpers ───────────────────────────────────────────────────────────────────

def _prepare(df: pd.DataFrame, feature_cols: list[str],
             target_col: str,
             cast_target_int: bool = False,
             medians: "pd.Series | None" = None,
             ) -> tuple[pd.DataFrame, pd.Series]:
    """
    Return X, y.

    On the TRAINING split (medians=None):
      1. Drop columns that are entirely NaN for this asset.
      2. Drop rows where the target is NaN.
      3. Median-impute remaining feature NaNs using the training medians.

    On VAL/TEST splits (pass medians=train_medians):
      - Use the same column set as train (no column dropping).
      - Fill NaN with training medians so feature dimensions match exactly.
    """
    if medians is not None:
        # Transform mode: fixed column set from train, impute with train medians
        cols = [c for c in medians.index if c in df.columns]
        sub  = df[cols + [target_col]].copy()
        sub  = sub.dropna(subset=[target_col])
        for c in cols:
            if sub[c].isna().any():
                sub[c] = sub[c].fillna(medians[c])
        y = sub[target_col].astype(int) if cast_target_int else sub[target_col].astype(float)
        return sub[cols], y

    # Fit mode: discover effective columns from training data
    cols = [c for c in feature_cols if c in df.columns]
    sub  = df[cols + [target_col]].copy()
    # Drop columns that are entirely null for this asset
    all_null = [c for c in cols if sub[c].isna().all()]
    if all_null:
        sub  = sub.drop(columns=all_null)
        cols = [c for c in cols if c not in all_null]
    sub = sub.dropna(subset=[target_col])
    # Median-impute partial NaNs
    for c in cols:
        if c in sub.columns and sub[c].isna().any():
            sub[c] = sub[c].fillna(sub[c].median())
    y = sub[target_col].astype(int) if cast_target_int else sub[target_col].astype(float)
    return sub[cols], y


def directional_accuracy(y_true: pd.Series, y_pred_ret: np.ndarray,
                          ret_true: pd.Series) -> float:
    """
    Directional accuracy of a return-magnitude model:
    fraction of bars where predicted and actual return have the same sign.
    """
    mask = ret_true.notna()
    if mask.sum() == 0:
        return float("nan")
    pred_dir   = np.sign(y_pred_ret[mask])
    actual_dir = np.sign(ret_true[mask])
    return float((pred_dir == actual_dir).mean())


# ── Model training ────────────────────────────────────────────────────────────

def train_ridge(train: pd.DataFrame, val: pd.DataFrame,
                test: pd.DataFrame, asset: str) -> dict:
    """Train Ridge regression on price features → ret_1h magnitude."""
    if not _SKLEARN:
        return {}

    target  = "ret_1h"
    X_tr, y_tr = _prepare(train, PRICE_FEATURES, target, cast_target_int=False)
    tr_med     = X_tr.median()
    X_vl, y_vl = _prepare(val,  PRICE_FEATURES, target, cast_target_int=False, medians=tr_med)
    X_te, y_te = _prepare(test, PRICE_FEATURES, target, cast_target_int=False, medians=tr_med)

    if X_tr.empty:
        logger.warning(f"{asset} Ridge: insufficient training data")
        return {}

    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_vl_s = scaler.transform(X_vl) if not X_vl.empty else np.empty((0, X_tr_s.shape[1]))
    X_te_s = scaler.transform(X_te) if not X_te.empty else np.empty((0, X_tr_s.shape[1]))

    model = Ridge(alpha=1.0)
    model.fit(X_tr_s, y_tr)

    metrics: dict = {}
    for split_name, X_s, y_s in [("val", X_vl_s, y_vl), ("test", X_te_s, y_te)]:
        if len(X_s) == 0:
            continue
        preds = model.predict(X_s)
        mae   = mean_absolute_error(y_s, preds)
        da    = directional_accuracy(y_s, preds, y_s)
        metrics[split_name] = {"mae": mae, "directional_accuracy": da}
        logger.info(f"{asset} Ridge [{split_name}] MAE={mae:.6f}  DirAcc={da:.3f}")

    # Save
    joblib.dump({"model": model, "scaler": scaler, "features": PRICE_FEATURES},
                SAVED_DIR / f"ridge_{asset.lower()}.pkl")
    logger.success(f"{asset}: Ridge model saved")
    return metrics


def train_xgboost(train: pd.DataFrame, val: pd.DataFrame,
                  test: pd.DataFrame, asset: str,
                  run_shap: bool = True) -> dict:
    """Train XGBoost 3-class direction classifier on all features."""
    if not _XGB or not _SKLEARN:
        return {}

    target = "direction_1h"
    X_tr, y_tr = _prepare(train, ALL_FEATURES, target, cast_target_int=True)
    tr_med     = X_tr.median()
    X_vl, y_vl = _prepare(val,  ALL_FEATURES, target, cast_target_int=True, medians=tr_med)
    X_te, y_te = _prepare(test, ALL_FEATURES, target, cast_target_int=True, medians=tr_med)

    if X_tr.empty:
        logger.warning(f"{asset} XGB: insufficient training data")
        return {}

    feat_cols = X_tr.columns.tolist()

    model = xgb.XGBClassifier(**_XGB_PARAMS)

    eval_set = [(X_tr, y_tr + 1)]
    if not X_vl.empty:
        eval_set.append((X_vl, y_vl + 1))

    model.fit(X_tr, y_tr + 1, eval_set=eval_set, verbose=False)

    metrics: dict = {}
    for split_name, X_s, y_s in [("val", X_vl, y_vl), ("test", X_te, y_te)]:
        if len(X_s) == 0:
            continue
        preds_shifted = model.predict(X_s)
        preds         = preds_shifted - 1
        proba         = model.predict_proba(X_s)
        confidence    = proba.max(axis=1).mean()
        acc  = accuracy_score(y_s, preds)
        f1   = f1_score(y_s, preds, average="macro", zero_division=0)
        da   = float((np.sign(preds) == np.sign(y_s.values)).mean())
        metrics[split_name] = {
            "accuracy": acc, "f1_macro": f1,
            "directional_accuracy": da, "mean_confidence": confidence,
        }
        logger.info(
            f"{asset} XGB [{split_name}] "
            f"Acc={acc:.3f}  F1={f1:.3f}  DirAcc={da:.3f}  Conf={confidence:.3f}"
        )

    # Save
    joblib.dump({"model": model, "features": feat_cols},
                SAVED_DIR / f"xgb_{asset.lower()}.pkl")
    logger.success(f"{asset}: XGBoost model saved")

    # SHAP
    if run_shap and _SHAP and _MPL and not X_te.empty:
        _run_shap(model, X_te, feat_cols, asset)

    return metrics


# ── SHAP ──────────────────────────────────────────────────────────────────────

def _run_shap(model, X_test: pd.DataFrame, feat_cols: list[str],
              asset: str) -> None:
    """Compute SHAP values and save summary plot for top-10 features."""
    try:
        explainer  = shap.TreeExplainer(model)
        shap_vals  = explainer.shap_values(X_test)

        # shap_vals may be list[2D array] (old SHAP) or a single 3D array (new SHAP)
        if isinstance(shap_vals, np.ndarray) and shap_vals.ndim == 3:
            # shape: (n_samples, n_features, n_classes) — average abs over classes
            mean_abs = np.abs(shap_vals).mean(axis=2)
        elif isinstance(shap_vals, list):
            mean_abs = np.mean([np.abs(sv) for sv in shap_vals], axis=0)
        else:
            mean_abs = np.abs(shap_vals)

        importance = pd.Series(mean_abs.mean(axis=0), index=feat_cols)
        top10      = importance.nlargest(10).index.tolist()

        plt.figure(figsize=(8, 5))
        top10_idx = [feat_cols.index(f) for f in top10]
        shap.summary_plot(
            mean_abs[:, top10_idx],
            X_test[top10],
            feature_names=top10,
            plot_type="bar",
            show=False,
        )
        plot_path = SAVED_DIR / f"shap_{asset.lower()}.png"
        plt.tight_layout()
        plt.savefig(plot_path, dpi=120)
        plt.close("all")
        logger.success(f"{asset}: SHAP summary saved → {plot_path}")

        logger.info(f"{asset} top-10 SHAP features: {top10}")
    except Exception as e:
        logger.warning(f"{asset}: SHAP failed — {e}")


# ── Orchestration ─────────────────────────────────────────────────────────────

def run_asset(asset: str, run_shap: bool = True) -> dict:
    """Full Phase 6 pipeline for one asset."""
    with get_conn() as conn:
        df = load_dataset(conn, asset)

    if df.empty or len(df) < 200:
        logger.warning(f"{asset}: not enough data ({len(df)} rows) — skipping")
        return {}

    train, val, test = chronological_split(df)
    logger.info(
        f"{asset}: {len(train)} train / {len(val)} val / {len(test)} test rows"
    )

    # Walk-forward validation
    wf_results = walk_forward_val(train, val, ALL_FEATURES)
    if wf_results:
        wf_accs = [r["accuracy"] for r in wf_results]
        logger.info(
            f"{asset} walk-forward acc: "
            f"{np.mean(wf_accs):.3f} ± {np.std(wf_accs):.3f} "
            f"over {len(wf_results)} folds"
        )

    results = {
        "ridge":        train_ridge(train, val, test, asset),
        "xgboost":      train_xgboost(train, val, test, asset, run_shap=run_shap),
        "walk_forward": wf_results,
    }
    return results


def run(assets: list = None, run_shap: bool = True) -> dict[str, dict]:
    assets = assets or ALL_ASSETS
    all_results: dict[str, dict] = {}
    for asset in assets:
        try:
            all_results[asset] = run_asset(asset, run_shap=run_shap)
        except Exception as e:
            logger.error(f"{asset}: model training failed — {e}")
    return all_results


def main():
    parser = argparse.ArgumentParser(description="Phase 6: train Ridge + XGBoost")
    parser.add_argument("--asset",   default=None, help="BTC|ETH|GOLD|OIL (default: all)")
    parser.add_argument("--no-shap", action="store_true", help="Skip SHAP analysis")
    args = parser.parse_args()

    assets  = [args.asset] if args.asset else ALL_ASSETS
    results = run(assets=assets, run_shap=not args.no_shap)

    for asset, res in results.items():
        if not res:
            continue
        xgb_test = res.get("xgboost", {}).get("test", {})
        if xgb_test:
            logger.info(
                f"{asset} final test → "
                f"Acc={xgb_test.get('accuracy', float('nan')):.3f}  "
                f"F1={xgb_test.get('f1_macro', float('nan')):.3f}  "
                f"DirAcc={xgb_test.get('directional_accuracy', float('nan')):.3f}"
            )


if __name__ == "__main__":
    main()
