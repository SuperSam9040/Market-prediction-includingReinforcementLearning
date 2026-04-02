"""
run_pipeline.py
MarketInsight AI — end-to-end pipeline runner.

Runs every phase in order and prints a final summary.

Usage:
    python run_pipeline.py              # full run
    python run_pipeline.py --from 3    # start from Phase 3
    python run_pipeline.py --only 6    # run only Phase 6
    python run_pipeline.py --no-rl     # skip Phase 7 (RL is slow)
"""

import argparse, sys, os, time
sys.path.insert(0, os.path.dirname(__file__))

from loguru import logger

# ── helpers ───────────────────────────────────────────────────────────────────

def _banner(phase: int, title: str) -> None:
    logger.info("")
    logger.info("=" * 60)
    logger.info(f"  PHASE {phase} — {title}")
    logger.info("=" * 60)


def _elapsed(t0: float) -> str:
    s = time.time() - t0
    return f"{int(s // 60)}m {int(s % 60)}s"


# ── phases ────────────────────────────────────────────────────────────────────

def phase3() -> dict:
    _banner(3, "Clean & Align price bars")
    from pipeline.clean_align import run
    t0 = time.time()
    results = run()
    total = sum(results.values())
    logger.success(f"Phase 3 done in {_elapsed(t0)} — {total:,} clean bars saved")
    return results


def phase4() -> dict:
    _banner(4, "Feature engineering")
    from pipeline.features import run
    t0 = time.time()
    results = run()
    total = sum(results.values())
    logger.success(f"Phase 4 done in {_elapsed(t0)} — {total:,} feature rows saved")
    return results


def phase5() -> dict:
    _banner(5, "Build prediction targets")
    from pipeline.targets import run
    t0 = time.time()
    results = run()
    total = sum(results.values())
    logger.success(f"Phase 5 done in {_elapsed(t0)} — {total:,} target rows saved")
    return results


def phase6() -> dict:
    _banner(6, "Train Ridge + XGBoost")
    from models.xgboost_model import run
    t0 = time.time()
    results = run()
    logger.success(f"Phase 6 done in {_elapsed(t0)}")
    return results


def phase7(timesteps: int = 200_000) -> dict:
    _banner(7, f"Train PPO RL agents ({timesteps:,} steps each)")
    from models.rl_agent import run
    t0 = time.time()
    results = run(total_timesteps=timesteps)
    logger.success(f"Phase 7 done in {_elapsed(t0)}")
    return results


# ── summary ───────────────────────────────────────────────────────────────────

def print_summary(p6: dict, p7: dict) -> None:
    logger.info("")
    logger.info("=" * 60)
    logger.info("  FINAL SUMMARY")
    logger.info("=" * 60)

    if p6:
        logger.info("")
        logger.info("XGBoost — test set results:")
        header = f"  {'Asset':<6}  {'Accuracy':>9}  {'F1-macro':>9}  {'DirAcc':>8}"
        logger.info(header)
        logger.info("  " + "-" * (len(header) - 2))
        for asset, res in p6.items():
            xgb = res.get("xgboost", {}).get("test", {})
            if xgb:
                logger.info(
                    f"  {asset:<6}  "
                    f"{xgb.get('accuracy', float('nan')):>9.3f}  "
                    f"{xgb.get('f1_macro', float('nan')):>9.3f}  "
                    f"{xgb.get('directional_accuracy', float('nan')):>8.3f}"
                )

    if p7:
        logger.info("")
        logger.info("PPO RL agent vs Buy-and-Hold (test set):")
        header = f"  {'Asset':<6}  {'RL Return':>10}  {'RL Sharpe':>10}  {'B&H Return':>11}  {'B&H Sharpe':>11}"
        logger.info(header)
        logger.info("  " + "-" * (len(header) - 2))
        for asset, res in p7.items():
            rl  = res.get("rl",           {})
            bnh = res.get("buy_and_hold", {})
            if rl:
                logger.info(
                    f"  {asset:<6}  "
                    f"{rl.get('cumulative_return', float('nan')):>+10.2%}  "
                    f"{rl.get('sharpe_ratio',      float('nan')):>10.3f}  "
                    f"{bnh.get('cumulative_return', float('nan')):>+11.2%}  "
                    f"{bnh.get('sharpe_ratio',      float('nan')):>11.3f}"
                )

    logger.info("")
    logger.info("Saved artefacts:")
    from pathlib import Path
    saved = Path(__file__).parent / "models" / "saved"
    for f in sorted(saved.iterdir()):
        logger.info(f"  {f.name}")
    logger.info("=" * 60)


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="MarketInsight AI pipeline runner")
    parser.add_argument("--from",   dest="from_phase", type=int, default=3,
                        help="Start from this phase (3–7, default 3)")
    parser.add_argument("--only",   dest="only_phase", type=int, default=None,
                        help="Run only this phase")
    parser.add_argument("--no-rl",  action="store_true",
                        help="Skip Phase 7 (RL training)")
    parser.add_argument("--timesteps", type=int, default=200_000,
                        help="PPO timesteps per asset (default 200,000)")
    args = parser.parse_args()

    start_phase = args.from_phase
    if args.only_phase:
        start_phase = args.only_phase

    def should_run(n: int) -> bool:
        if args.only_phase:
            return n == args.only_phase
        return n >= start_phase

    t_total = time.time()
    p6, p7  = {}, {}

    try:
        if should_run(3):
            phase3()
        if should_run(4):
            phase4()
        if should_run(5):
            phase5()
        if should_run(6):
            p6 = phase6()
        if should_run(7) and not args.no_rl:
            p7 = phase7(timesteps=args.timesteps)
    except KeyboardInterrupt:
        logger.warning("Interrupted by user")

    print_summary(p6, p7)
    logger.info(f"Total time: {_elapsed(t_total)}")


if __name__ == "__main__":
    main()
