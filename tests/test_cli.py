"""Command-line parsing and a run against an unreachable Ollama server."""
import pytest

from hivepuddle.cli import main


@pytest.mark.parametrize("args", [
    ["--agents", "6", "--max-agents", "5"],
    ["--rounds", "0"],
    ["--num-ctx", "100"],
    ["--verify", "maybe"],
])
def test_invalid_arguments(args):
    with pytest.raises(SystemExit):
        main(args)


def test_run_without_ollama_finishes_cleanly(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("OLLAMA_HOST", "http://127.0.0.1:9")   # nothing listens here
    main(["--rounds", "1", "--agents", "2", "--seed", "3", "--verify", "off",
          "--out", str(tmp_path)])
    out = capsys.readouterr().out
    assert "model_error" in out and "Goal completed: no" in out
    run_dir = next(tmp_path.iterdir())
    assert (run_dir / "events.jsonl").is_file() and (run_dir / "workspace").is_dir()
