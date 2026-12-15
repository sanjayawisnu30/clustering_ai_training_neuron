"""Antarmuka baris perintah: ``btclstm build | tune | eda | evaluate | forecast | ...``."""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence

import pandas as pd

from btclstm import eda
from btclstm.artifacts import load_report
from btclstm.config import ModelConfig, Paths
from btclstm.data import load_prices, update_csv

logger = logging.getLogger("btclstm")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="btclstm", description="Prediksi harga Bitcoin dengan LSTM kuantil"
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="tampilkan log rinci")
    parser.add_argument(
        "--quick",
        action="store_true",
        help="mode cepat (beberapa menit: sedikit epoch, seed, dan trial); bukan untuk hasil akhir",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("eda", help="ringkasan kualitas data dan statistik return")
    sub.add_parser("build", help="walk-forward + holdout + ensemble akhir, simpan artifact")

    tune = sub.add_parser("tune", help="tuning hyperparameter (Optuna), simpan best_params.json")
    tune.add_argument("--trials", type=int, default=None, help="jumlah trial (bawaan dari config)")

    sub.add_parser("evaluate", help="tabel evaluasi walk-forward dan holdout (dari artifact)")
    sub.add_parser("forecast", help="prediksi 1..7 hari ke depan (dari artifact)")

    backtest = sub.add_parser("backtest", help="backtest strategi vs buy and hold (dari artifact)")
    backtest.add_argument("--tau", type=float, default=0.5, help="ambang P(naik) untuk membeli")
    backtest.add_argument("--fee", type=float, default=None, help="biaya per perubahan posisi")

    update = sub.add_parser("update", help="tambahkan data terbaru dari yfinance ke CSV")
    update.add_argument("--end", default=None, help="tanggal akhir YYYY-MM-DD (bawaan: hari ini)")
    return parser


def _section(title: str) -> str:
    return f"\n=== {title} ==="


def _progress(message: str) -> None:
    print(message, flush=True)


def main(
    argv: Sequence[str] | None = None,
    paths: Paths | None = None,
    cfg: ModelConfig | None = None,
) -> int:
    """Titik masuk CLI. ``paths`` dan ``cfg`` bisa disuplai (mis. untuk uji)."""
    args = build_parser().parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    paths = paths or Paths()
    cfg = cfg or ModelConfig()
    if args.quick:
        cfg = cfg.quick()
    try:
        return _run(args, paths, cfg)
    except (FileNotFoundError, KeyError, ValueError, RuntimeError) as err:
        message = err.args[0] if isinstance(err, KeyError) and err.args else err
        print(f"Error: {message}", file=sys.stderr)
        return 1


def _run(args: argparse.Namespace, paths: Paths, cfg: ModelConfig) -> int:
    if args.command == "eda":
        prices = load_prices(paths)
        print(eda.quality_report(prices).to_string())
        print(_section("Statistik log-return harian"))
        print(eda.return_stats(prices).round(4).to_string())
        print(_section("Hari paling ekstrem"))
        print(eda.extreme_days(prices).to_string(index=False, float_format="{:.4f}".format))
        return 0

    if args.command == "update":
        merged = update_csv(paths, args.end)
        print(f"Data tersimpan: {paths.prices_csv} ({len(merged)} baris)")
        return 0

    if args.command == "tune":
        from btclstm.pipeline import tune_and_save  # impor TensorFlow hanya saat dibutuhkan

        if args.trials is not None:
            cfg = ModelConfig.from_dict({**cfg.as_dict(), "n_trials": args.trials})
        best, trials = tune_and_save(paths, cfg, _progress)
        print(_section("Trial terbaik"))
        print(trials.sort_values("value").head(8).round(4).to_string(index=False))
        print(f"\nParameter terbaik: {best.as_dict()}")
        print(f"Tersimpan: {paths.best_params_file}")
        return 0

    if args.command == "build":
        from btclstm.pipeline import build_and_save, load_best_params

        params = load_best_params(paths)
        print(f"Hyperparameter: {params.as_dict()}")
        report = build_and_save(paths, cfg, params, _progress)
        print(f"Artifact tersimpan: {paths.report_file}")
        print(f"{report.metadata['n_rows']} baris data, {report.metadata['seconds']} detik")
        return 0

    report = load_report(paths.report_file)
    if args.command == "evaluate":
        print(_section("Ringkasan walk-forward dan holdout"))
        print(report.summary_table().round(3).to_string())
        print(_section("Per horizon (holdout, ensemble)"))
        print(report.horizon_table("Holdout").round(3).to_string())
    elif args.command == "forecast":
        fc = report.forecast
        print(f"Harga terakhir ({fc.last_date.date()}): {fc.last_close:,.2f} USD")
        with pd.option_context("display.float_format", "{:,.2f}".format):
            print(report.forecast_frame().to_string())
    elif args.command == "backtest":
        print(f"Strategi: beli bila P(naik) > {args.tau}, selain itu tunai")
        print(report.backtest_table(args.tau, args.fee).round(2).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
