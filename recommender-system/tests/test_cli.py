from __future__ import annotations

import pytest

from recsys.cli import build_parser


def test_parser_accepts_each_command() -> None:
    parser = build_parser()
    assert parser.parse_args(["build"]).command == "build"
    assert parser.parse_args(["evaluate", "--no-save"]).no_save is True
    args = parser.parse_args(["recommend", "--user", "7", "--top", "3"])
    assert (args.user, args.top, args.games) == (7, 3, None)
    args = parser.parse_args(["recommend", "--games", "Dota 2", "Portal 2"])
    assert args.games == ["Dota 2", "Portal 2"]


def test_recommend_requires_user_or_games() -> None:
    with pytest.raises(SystemExit):
        build_parser().parse_args(["recommend"])
    with pytest.raises(SystemExit):
        build_parser().parse_args(["recommend", "--user", "1", "--games", "x"])


def _install_artifact(recommender, tmp_path):
    from recsys.artifacts import save_recommender
    from recsys.config import Paths

    paths = Paths(root=tmp_path)
    save_recommender(recommender, paths.artifact_file)
    return paths


def test_recommend_user_prints_table_and_returns_zero(recommender, tmp_path, capsys) -> None:
    from recsys.cli import main

    paths = _install_artifact(recommender, tmp_path)
    assert main(["recommend", "--user", "100", "--top", "3"], paths=paths) == 0
    out = capsys.readouterr().out
    assert "sering memainkan" in out
    assert "Gamma Racer" in out


def test_recommend_games_reports_unknown_names(recommender, tmp_path, capsys) -> None:
    from recsys.cli import main

    paths = _install_artifact(recommender, tmp_path)
    assert main(["recommend", "--games", "Alpha Quest", "Tidak Ada"], paths=paths) == 0
    assert "skor" in capsys.readouterr().out


def test_unknown_user_gives_clear_error_and_exit_code_one(recommender, tmp_path, capsys) -> None:
    from recsys.cli import main

    paths = _install_artifact(recommender, tmp_path)
    assert main(["recommend", "--user", "424242"], paths=paths) == 1
    err = capsys.readouterr().err
    assert "424242" in err
    assert "--games" in err


def test_missing_artifact_suggests_build(tmp_path, capsys) -> None:
    from recsys.cli import main
    from recsys.config import Paths

    assert main(["recommend", "--user", "1"], paths=Paths(root=tmp_path)) == 1
    assert "recsys build" in capsys.readouterr().err
