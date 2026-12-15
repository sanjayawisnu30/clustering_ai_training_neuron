"""Antarmuka baris perintah: ``eplcluster build | evaluate | profile | similar | ...``."""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence

from eplcluster.analysis import cluster_by_position, compare_imputation, sensitivity_analysis
from eplcluster.artifacts import load_model
from eplcluster.config import ModelConfig, Paths
from eplcluster.data import load_raw
from eplcluster.pipeline import build_and_save, fit_model, load_players

logger = logging.getLogger("eplcluster")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="eplcluster", description="Clustering gaya bermain pemain Premier League"
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="tampilkan log rinci")
    parser.add_argument(
        "--no-advanced-stats",
        action="store_true",
        help="buang statistik lanjutan (duel, udara, dst.) yang kosong untuk ~96%% penyerang",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("build", help="latih model dari dataset dan simpan artifact + CSV hasil")
    sub.add_parser(
        "evaluate", help="evaluasi k (silhouette, DBI, stabilitas, dst.) tanpa menyimpan"
    )

    profile = sub.add_parser("profile", help="ringkasan tiap cluster (dari artifact)")
    profile.add_argument(
        "--raw", action="store_true", help="tampilkan median fitur asli per cluster"
    )

    similar = sub.add_parser("similar", help="pemain dengan gaya bermain paling mirip")
    similar.add_argument("--player", required=True, help="nama pemain (tanpa aksen pun boleh)")
    similar.add_argument("--top", type=int, default=10, help="jumlah hasil (bawaan 10)")
    similar.add_argument("--same-cluster", action="store_true", help="hanya dari cluster yang sama")

    hybrid = sub.add_parser("hybrid", help="pemain berperan hibrida (keanggotaan cluster ambigu)")
    hybrid.add_argument("--threshold", type=float, default=None, help="batas peluang tertinggi")
    hybrid.add_argument("--top", type=int, default=15, help="jumlah hasil (bawaan 15)")

    sub.add_parser("sensitivity", help="uji sensitivitas keputusan dan dampak imputasi")
    sub.add_parser("by-position", help="clustering terpisah untuk tiap posisi")
    return parser


def _section(title: str) -> str:
    return f"\n=== {title} ==="


def main(argv: Sequence[str] | None = None, paths: Paths | None = None) -> int:
    """Titik masuk CLI. ``paths`` bisa disuplai (mis. untuk uji) agar tidak memakai bawaan."""
    args = build_parser().parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")  # nama pemain berisi aksen
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    paths = paths or Paths()
    cfg = ModelConfig(use_advanced_stats=not args.no_advanced_stats)

    try:
        return _run(args, paths, cfg)
    except (FileNotFoundError, KeyError, ValueError) as err:
        message = err.args[0] if isinstance(err, KeyError) and err.args else err
        print(f"Error: {message}", file=sys.stderr)
        return 1


def _run(args: argparse.Namespace, paths: Paths, cfg: ModelConfig) -> int:
    if args.command == "build":
        model = build_and_save(paths, cfg)
        print(f"Artifact tersimpan: {paths.artifact_file}")
        print(f"Hasil CSV: {paths.clusters_csv}")
        sil = model.quality()["silhouette"]
        print(f"{model.n_players} pemain, k = {model.k}, silhouette {sil:.3f}")
        return 0

    if args.command == "evaluate":
        model = fit_model(load_players(paths), cfg)
        print(
            f"Pemain: {model.n_players} | fitur: {model.features.shape[1]} | "
            f"komponen PCA: {model.z.shape[1]} ({model.explained_variance.sum():.0%} variance)"
        )
        print(_section("Fitur redundan yang dibuang"))
        print(model.prune_log.to_string(index=False) if len(model.prune_log) else "(tidak ada)")
        print(_section("Metrik per k"))
        print(model.eval_df.round(3).to_string(index=False))
        print(_section(f"Peringkat kandidat k = {cfg.k_min}..{cfg.k_max}"))
        print(model.ranks.round(2).to_string())
        print(f"\nk terpilih: {model.k}")
        return 0

    if args.command == "sensitivity":
        players = load_players(paths)
        print(_section("Sensitivitas terhadap pilihan konfigurasi"))
        print(sensitivity_analysis(players, cfg).round(3).to_string(index=False))
        print(_section("Dampak imputasi (model dasar vs hanya pemain berdata lengkap)"))
        comparison = compare_imputation(load_raw(paths.players_csv), cfg)
        print(comparison.as_frame().to_string(header=False))
        print("\nPorsi pemain terimputasi per cluster (model dasar):")
        print(comparison.imputed_share.round(2).to_string())
        return 0

    if args.command == "by-position":
        for position, model in cluster_by_position(load_players(paths), cfg).items():
            print(_section(f"{position}: k = {model.k} ({model.n_players} pemain)"))
            print(model.summary().to_string())
        return 0

    model = load_model(paths.artifact_file)
    if args.command == "profile":
        sil = model.quality()["silhouette"]
        print(f"k = {model.k}, {model.n_players} pemain, silhouette {sil:.3f}")
        print(model.summary().to_string())
        if args.raw:
            print(_section("Median per penampilan (satuan asli)"))
            print(model.profile().T.round(3).to_string())
    elif args.command == "similar":
        name = model.resolve(args.player)
        print(f"{name} berada di cluster {model.cluster_of(name)}")
        frame = model.similar_players(name, args.top, same_cluster=args.same_cluster)
        print(frame.round(3).to_string(index=False))
    elif args.command == "hybrid":
        frame = model.hybrid_players(args.threshold, args.top)
        if frame.empty:
            print("Tidak ada pemain di bawah batas peluang tersebut.")
        else:
            print(frame.round(2).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
