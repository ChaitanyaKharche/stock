"""Upload huggingface_space/ to the public Space, with the gate and the exclusions enforced.

    set PYTHONUTF8=1
    venv\\Scripts\\python.exe huggingface_space\\tools\\upload_space.py            # dry run: lists files
    venv\\Scripts\\python.exe huggingface_space\\tools\\upload_space.py --push     # uploads

A change to a few files of the app itself does not need the whole folder (61 files, the
model weights among them) or a checkout that has the git-ignored weights:

    python huggingface_space/tools/upload_space.py --only streamlit_app.py lab_feed.py two_weeks_tab.py README.md
    python huggingface_space/tools/upload_space.py --only streamlit_app.py lab_feed.py two_weeks_tab.py README.md --push

`--only` sends exactly those files as one commit and skips the shared-copy gate, so it
REFUSES any file that gate guards. In a cloud session whose environment holds the Hugging
Face key as a network secret, HF_TOKEN may be any placeholder: the proxy supplies the real one.

The token is read from the HF_TOKEN environment variable only. It is never a file in this
repo, never an argument, never printed. Set it once per machine from the clipboard without
it ever appearing on screen:

    [Environment]::SetEnvironmentVariable("HF_TOKEN", (Get-Clipboard), "User")

then open a NEW PowerShell window.

Order of operations, each one a hard stop:
  1. `sync_shared.py` must exit 0 (the shared copies are current and the folder is deployable).
  2. The exclusion list below (same as .dockerignore) is applied; a `.env` in the folder is a
     hard error, not a skipped file.
  3. Upload with huggingface_hub, as one commit to the Space.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

SPACE_ID = "ckharche/ProfitBook"
HERE = Path(__file__).resolve().parents[1]          # huggingface_space/
REPO = HERE.parent
IGNORE = [".env", ".env.*", "*.pem", "*.key", "creds*", "__pycache__/*", "*.pyc",
          ".pytest_cache/*", "*_test.py", "verify_fix.py", ".dockerignore"]
# What sync_shared.py guards. `--only` skips that gate, so it may not touch any of these.
GUARDED = ("local_data/", "trained_models/", "trade_analysis/lab_indicators.py",
           "trade_analysis/trading_days.py", "trade_analysis/indicators_pandas.py")


def pick_only(names: list[str], here: Path = HERE) -> list[Path]:
    """The files `--only` may send, or ValueError saying which one it may not and why."""
    out = []
    for name in names:
        rel = Path(name).as_posix()                 # "./x" is already "x"; never strip dots
        p = (here / rel).resolve()
        if here.resolve() not in p.parents:
            raise ValueError(f"{name}: outside huggingface_space/")
        if not p.is_file():
            raise ValueError(f"{name}: no such file in huggingface_space/")
        if any(rel == g or rel.startswith(g) for g in GUARDED):
            raise ValueError(f"{name}: a shared copy; it goes up with the whole folder, through the gate")
        if any(p.match(pat) for pat in IGNORE):
            raise ValueError(f"{name}: on the never-upload list")
        out.append(p)
    return out


def open_api():
    """-> an authenticated HfApi, or None after saying plainly why the token was refused.

    2026-12-07: the first few-files upload died in a 40-line traceback ending in
    "Repository Not Found ... Invalid username or password". The repository was fine. The
    laptop still held the token that has been dead since October. So the token is checked
    FIRST, with one call that changes nothing, and a refusal is said in words.
    """
    token = (os.environ.get("HF_TOKEN") or "").strip()      # a clipboard often adds a newline
    if not token:
        print("REFUSING: HF_TOKEN is not set in this shell (see the docstring)")
        return None
    from huggingface_hub import HfApi
    api = HfApi(token=token)
    try:
        who = api.whoami()
    except Exception as exc:                                 # noqa: BLE001
        code = getattr(getattr(exc, "response", None), "status_code", None)
        print("REFUSING: Hugging Face did not accept HF_TOKEN" + (f" (HTTP {code})" if code else "") + ".\n"
              "  The variable is set in this window, but the token in it is not valid: expired,\n"
              "  revoked, or still the old one. Nothing was uploaded.\n"
              "  Create a new token with write access to this Space, copy it, then in THIS window:\n"
              "      $env:HF_TOKEN = (Get-Clipboard -Raw).Trim()\n"
              "  and run the same command again.")
        return None
    print(f"token accepted; it belongs to {who.get('name') if isinstance(who, dict) else '?'}")
    return api


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--push", action="store_true", help="actually upload; default is a dry run")
    ap.add_argument("--only", nargs="+", metavar="FILE",
                    help="send just these files (paths inside huggingface_space/) as one commit")
    a = ap.parse_args(argv)

    secrets = [p for p in HERE.rglob("*") if p.name == ".env" or p.name.startswith(".env.")
               or p.name.startswith("creds") or p.suffix in (".pem", ".key")]
    if secrets:
        print("REFUSING: secret-looking files inside huggingface_space/:",
              *[str(p.relative_to(REPO)) for p in secrets], sep="\n  ")
        return 2

    if a.only:
        try:
            only = pick_only(a.only)
        except ValueError as exc:
            print(f"REFUSING: {exc}")
            return 2
        print(f"{len(only)} file(s) would be uploaded to {SPACE_ID}:")
        for p in only:
            print("  ", p.relative_to(HERE).as_posix(), f"({p.stat().st_size:,} bytes)")
        if not a.push:
            print("dry run; add --push to upload")
            return 0
        api = open_api()
        if api is None:
            return 2
        from huggingface_hub import CommitOperationAdd
        api.create_commit(
            repo_id=SPACE_ID, repo_type="space",
            operations=[CommitOperationAdd(path_in_repo=p.relative_to(HERE).as_posix(), path_or_fileobj=str(p))
                        for p in only],
            commit_message="Update " + ", ".join(p.name for p in only))
        print(f"uploaded to https://huggingface.co/spaces/{SPACE_ID}")
        return 0

    gate = subprocess.run([sys.executable, str(HERE / "sync_shared.py")], cwd=str(REPO))
    if gate.returncode != 0:
        print(f"REFUSING: sync_shared.py exited {gate.returncode}; fix the drift first")
        return gate.returncode

    files = [p for p in HERE.rglob("*") if p.is_file()
             and not any(p.match(pat) for pat in IGNORE)
             and "__pycache__" not in p.parts and ".pytest_cache" not in p.parts]
    print(f"{len(files)} files would be uploaded to {SPACE_ID}")
    if not a.push:
        for p in sorted(files)[:40]:
            print("  ", p.relative_to(HERE))
        if len(files) > 40:
            print(f"   ... and {len(files) - 40} more")
        print("dry run; add --push to upload")
        return 0

    api = open_api()
    if api is None:
        return 2
    api.upload_folder(folder_path=str(HERE), repo_id=SPACE_ID, repo_type="space",
                      ignore_patterns=IGNORE,
                      commit_message="Upload rebuilt Space (research showcase + labelled demo)")
    print(f"uploaded to https://huggingface.co/spaces/{SPACE_ID}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
