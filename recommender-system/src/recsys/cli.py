"""Antarmuka baris perintah: ``recsys build | evaluate | recommend``."""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence

import pandas as pd

from recsys.artifacts import load_recommender
from recsys.config import COMPONENT_LABELS, COMPONENTS, EvalConfig, ModelConfig, Paths
from recsys.evaluation import METRICS, EvaluationResult, run_evaluation
from recsys.pipeline import build_and_save, prepare_data, save_tuning

logger = logging.getLogger("recsys")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="recsys", description="Hybrid recommender game Steam")
    parser.add_argument("-v", "--verbose", action="store_true", help="tampilkan log rinci")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("build", help="bangun artifact dari dataset (memakai tuning.json bila ada)")

    evaluate = sub.add_parser("evaluate", help="evaluasi offline dan tuning bobot")
    evaluate.add_argument("--no-save", action="store_true", help="jangan simpan tuning.json")

    rec = sub.add_parser("recommend", help="rekomendasi dari artifact")
    group = rec.add_mutually_exclusive_group(required=True)
    group.add_argument("--user", type=int, help="id user yang ada di data")
    group.add_argument("--games", nargs="+", metavar="NAMA", help="game favorit (user baru)")
    rec.add_argument("--top", type=int, default=10, help="jumlah rekomendasi (bawaan 10)")
    return parser


def _format_report(result: EvaluationResult, cfg: EvalConfig) -> str:
    lines = [
        f"User eval: {result.n_eval_users} (validation {result.n_val}, test {result.n_test})",
        f"Tetangga terbaik: {result.best_neighbors}",
        "Bobot terpilih: "
        + ", ".join(
            f"{COMPONENT_LABELS[n]} {w / sum(result.weights_balanced):.1f}"
            for n, w in zip(COMPONENTS, result.weights_balanced, strict=True)
        ),
    ]
    for k in cfg.report_ks:
        table = pd.DataFrame(
            {
                f"{m}@{k}": result.report.apply(
                    lambda r, m=m, k=k: f"{r[f'{m}@{k}']:.4f} +/- {r[f'{m}@{k}_ci']:.4f}", axis=1
                )
                for m in METRICS
            }
        )
        table[f"Coverage@{k}"] = result.report[f"Coverage@{k}"].map("{:.1%}".format)
        lines += [
            "",
            f"=== K = {k} (data test; +/- = setengah lebar CI 95%) ===",
            table.to_string(),
        ]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None, paths: Paths | None = None) -> int:
    """Titik masuk CLI. ``paths`` bisa disuplai (mis. untuk uji) agar tidak memakai bawaan."""
    args = build_parser().parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")  # nama game berisi simbol, jangan sampai crash
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    paths = paths or Paths()

    if args.command == "build":
        recommender = build_and_save(paths, ModelConfig())
        print(f"Artifact tersimpan: {paths.artifact_file}")
        print(f"Bobot {recommender.weights}, tetangga {recommender.neighbors}")
        return 0

    if args.command == "evaluate":
        cfg = EvalConfig()
        result = run_evaluation(prepare_data(paths), cfg, ModelConfig())
        print(_format_report(result, cfg))
        if not args.no_save:
            save_tuning(paths.tuning_file, result.tuning_dict())
            print(f"\nTuning tersimpan: {paths.tuning_file}")
            print("Jalankan `recsys build` untuk menerapkannya ke artifact.")
        return 0

    try:
        recommender = load_recommender(paths.artifact_file)
        if args.user is not None:
            if not recommender.has_user(args.user):
                raise KeyError(f"user {args.user} tidak ada di data; pakai --games untuk user baru")
            print(f"User {args.user} sering memainkan: {recommender.played_games(args.user)}")
            frame = recommender.recommend(args.user, args.top)
        else:
            frame = recommender.recommend_from_games(args.games, args.top)
    except (FileNotFoundError, KeyError, ValueError) as err:
        message = err.args[0] if isinstance(err, KeyError) and err.args else err
        print(f"Error: {message}", file=sys.stderr)
        return 1
    print(frame.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
