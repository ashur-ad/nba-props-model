"""Encrypt / decrypt the line logger's data so it can live on a public repo's branch.

Sportsbook and pick'em odds can't be redistributed, but the cloud logger needs
somewhere to keep its data between runs. Each day's files are packed into
vault/DAY.tar.enc (AES-256, key derived from ODDS_API_KEY, so only someone with
the key can read them) on the `lines-data` branch.

Usage:
  python src/lines_vault.py pack [DAY ...]   # data/lines -> vault/ (default: today and yesterday, ET)
  python src/lines_vault.py unpack           # vault/ -> data/lines
  python src/lines_vault.py pull             # fetch lines-data from GitHub and unpack (run on the Mac)
"""
import hashlib
import io
import os
import subprocess
import sys
import tarfile
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from line_logger import ET, OUT  # noqa: E402
from pull_odds import api_key  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
VAULT = ROOT / "vault"
BRANCH = "lines-data"


def _env():
    return {**os.environ, "LINES_PASS": hashlib.sha256(("nba-lines:" + api_key()).encode()).hexdigest()}


def _ssl(args, data):
    r = subprocess.run(["openssl", "enc", *args, "-aes-256-cbc", "-pbkdf2", "-pass", "env:LINES_PASS"],
                       input=data, capture_output=True, env=_env())
    if r.returncode:
        raise SystemExit(f"openssl failed: {r.stderr.decode()[:200]}")
    return r.stdout


def pack(days):
    VAULT.mkdir(exist_ok=True)
    for day in days:
        files = sorted(OUT.glob(f"*_{day}.parquet"))
        if not files:
            continue
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:gz") as tar:
            for f in files:
                tar.add(f, arcname=f.name)
        (VAULT / f"{day}.tar.enc").write_bytes(_ssl(["-salt"], buf.getvalue()))
        print(f"packed {day} ({len(files)} files)")


def unpack():
    OUT.mkdir(parents=True, exist_ok=True)
    n = 0
    for f in sorted(VAULT.glob("*.tar.enc")):
        with tarfile.open(fileobj=io.BytesIO(_ssl(["-d"], f.read_bytes())), mode="r:gz") as tar:
            for m in tar.getmembers():
                if m.isfile() and "/" not in m.name and m.name.endswith(".parquet"):
                    (OUT / m.name).write_bytes(tar.extractfile(m).read())
                    n += 1
    print(f"unpacked {n} files into {OUT.relative_to(ROOT)}")


def pull():
    subprocess.run(["git", "fetch", "-q", "--depth=1", "origin", BRANCH], cwd=ROOT, check=True)
    arc = subprocess.run(["git", "archive", "FETCH_HEAD", "vault"], cwd=ROOT, capture_output=True, check=True).stdout
    with tarfile.open(fileobj=io.BytesIO(arc)) as tar:
        for m in tar.getmembers():
            if m.isfile() and m.name.startswith("vault/") and m.name.endswith(".tar.enc"):
                VAULT.mkdir(exist_ok=True)
                (VAULT / Path(m.name).name).write_bytes(tar.extractfile(m).read())
    unpack()


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "unpack"
    if mode == "pack":
        today = datetime.now(ET).date()
        pack(sys.argv[2:] or [str(today - timedelta(days=1)), str(today)])
    elif mode == "unpack":
        unpack()
    elif mode == "pull":
        pull()
