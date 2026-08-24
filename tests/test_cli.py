import json

from flab.cli import main


def test_matrix_runs(capsys):
    assert main(["matrix"]) == 0
    out = capsys.readouterr().out
    assert "robust (median)" in out
    assert "ZERO privacy" in out


def test_matrix_json_shows_robust_leak(capsys):
    assert main(["matrix", "--json"]) == 0
    rows = json.loads(capsys.readouterr().out)
    median = next(r for r in rows if r["defense"] == "robust (median)")
    assert median["privacy_leakage"] > 0.99


def test_decompose_runs(capsys):
    assert main(["decompose"]) == 0
    out = capsys.readouterr().out
    assert "clip-only" in out and "noise-only" in out


def test_leak_runs(capsys):
    assert main(["leak"]) == 0
    out = capsys.readouterr().out
    assert "batch size" in out
    assert "1.00" in out  # batch=1 full leak
