"""Run a WhoPays notebook on a free Colab T4 from the M1, through Google's Colab CLI.

    python scripts/colab_run.py run 10_exactness_margins   # allocate, run, save log, release
    python scripts/colab_run.py sessions                   # what is live
    python scripts/colab_run.py stop                       # release the VM

Needs `uv tool install google-colab-cli` and one browser sign-in (`colab usage`, run by the
owner). The notebook installs the repo at a commit that must already be on GitHub.

`run` uploads the cached Hugging Face login (`hf auth login`) to the VM as a file, because Colab
Secrets need a browser tab. The setup cell reads the file once and deletes it; the token is
never in a command line, the notebook or the log.

Keep jobs under about 3 h and the Mac awake: the CLI streams output over a live connection. On a
failure the VM is left up for inspection, so call `stop` afterwards.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from kaggle_run import _head_on_origin  # noqa: E402

SESSION = "whopays"
STAGING = ROOT / "build" / "colab"
RUNS = ROOT / "runs" / "colab"
REMOTE_TOKEN = "/content/whopays_hf_token"  # read and deleted by notebooks/src/_setup.py
HF_LOGIN = Path.home() / ".cache" / "huggingface" / "token"


def _colab(*args: str) -> int:
    return subprocess.run(["colab", *args]).returncode


def run(notebook: str, ref: str | None, gpu: str) -> int:
    from build_notebooks import SRC, build

    source = SRC / f"{notebook}.py"
    if not source.exists():
        raise SystemExit(f"no notebook source {source.relative_to(ROOT)}")
    if not HF_LOGIN.is_file():
        raise SystemExit("no cached Hugging Face login; run `hf auth login` first")
    ref = ref or _head_on_origin()
    STAGING.mkdir(parents=True, exist_ok=True)
    staged = STAGING / f"{notebook}.ipynb"
    staged.write_text(build(source, ref))
    if _colab("new", "-s", SESSION, "--gpu", gpu):
        raise SystemExit(f"Colab gave no {gpu} session; see the message above")
    if _colab("upload", "-s", SESSION, str(HF_LOGIN), REMOTE_TOKEN):
        _colab("stop", "-s", SESSION)
        raise SystemExit("token upload failed; session released")
    code = _colab("exec", "-s", SESSION, "-f", str(staged), "--timeout", "0")
    dest = RUNS / notebook / datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    dest.mkdir(parents=True, exist_ok=True)
    _colab("log", "-s", SESSION, "-o", str(dest / "session.ipynb"))
    _colab("log", "-s", SESSION, "-o", str(dest / "session.txt"))
    print(f"{notebook} at {ref[:12]}: exit {code}; log in {dest}")
    if code:
        print("Session left up: the job may still be running if only the connection dropped. "
              "Release it with `python scripts/colab_run.py stop`.")
    else:
        _colab("stop", "-s", SESSION)
    return code


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("notebook")
    p.add_argument("--ref", help="commit to install (default: HEAD, must be on origin)")
    p.add_argument("--gpu", default="T4")
    sub.add_parser("sessions")
    sub.add_parser("stop")
    args = parser.parse_args()
    if args.cmd == "run":
        return run(args.notebook, args.ref, args.gpu)
    return _colab("sessions") if args.cmd == "sessions" else _colab("stop", "-s", SESSION)


if __name__ == "__main__":
    sys.exit(main())
