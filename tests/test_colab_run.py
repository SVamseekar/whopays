"""Colab launcher: the token never reaches a command line, and a failed run keeps its VM."""
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("colab_run", ROOT / "scripts" / "colab_run.py")
colab_run = importlib.util.module_from_spec(spec)
spec.loader.exec_module(colab_run)


@pytest.fixture
def calls(tmp_path, monkeypatch):
    login = tmp_path / "token"
    login.write_text("hf_secret")
    monkeypatch.setattr(colab_run, "HF_LOGIN", login)
    monkeypatch.setattr(colab_run, "STAGING", tmp_path / "build")
    monkeypatch.setattr(colab_run, "RUNS", tmp_path / "runs")
    seen, codes = [], {}
    monkeypatch.setattr(colab_run, "_colab",
                        lambda *a: seen.append(a) or codes.get(a[0], 0))
    return seen, codes, tmp_path


def test_run_pins_the_commit_and_releases_the_vm(calls):
    seen, _, tmp = calls
    assert colab_run.run("10_exactness_margins", "abc123", "T4") == 0
    assert [c[0] for c in seen] == ["new", "upload", "exec", "log", "log", "stop"]
    text = (tmp / "build" / "10_exactness_margins.ipynb").read_text()
    assert "abc123" in text and "hf_secret" not in text
    assert "hf_secret" not in repr(seen)


def test_failed_run_keeps_the_vm(calls):
    seen, codes, _ = calls
    codes["exec"] = 1
    assert colab_run.run("10_exactness_margins", "abc123", "T4") == 1
    assert "stop" not in [c[0] for c in seen]


def test_failed_upload_releases_the_vm(calls):
    seen, codes, _ = calls
    codes["upload"] = 1
    with pytest.raises(SystemExit):
        colab_run.run("10_exactness_margins", "abc123", "T4")
    assert [c[0] for c in seen] == ["new", "upload", "stop"]


def test_setup_cell_reads_and_deletes_the_uploaded_token():
    setup = (ROOT / "notebooks" / "src" / "_setup.py").read_text()
    assert colab_run.REMOTE_TOKEN in setup and "os.remove(_upload)" in setup
