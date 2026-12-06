"""Run portable.py against a built wheel outside its source checkout."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path


def check(wheel, out, budget, forbidden_tokens, excluded_paths):
    root = Path(__file__).resolve().parents[2]
    with zipfile.ZipFile(wheel) as package:
        members = package.namelist()
        for name in members:
            if not (name.startswith("pysr/") or ".dist-info/" in name):
                raise ValueError(f"unexpected wheel member: {name}")
            data = package.read(name).lower()
            if any(
                t.lower().encode() in data or t.lower() in name.lower()
                for t in forbidden_tokens
            ):
                raise ValueError(f"excluded workload reference in {name}")
    out = out.resolve()
    if out.exists():
        raise FileExistsError(out)
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp)
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "--no-deps",
                "--target",
                str(stage / "site"),
                str(wheel.resolve()),
            ],
            check=True,
            cwd=stage,
        )
        shutil.copyfile(Path(__file__).with_name("portable.py"), stage / "portable.py")
        # Exclude the source tree even when the host has an editable install.
        launcher = """
import os,runpy,sys
from pathlib import Path
excluded=[Path(p).resolve() for p in sys.argv[1].split(os.pathsep)]
def excluded_path(value):
    if not isinstance(value,(str,bytes)): return False
    path=Path(os.fsdecode(value)).resolve()
    return any(path.is_relative_to(root) for root in excluded)
sys.path=[p for p in sys.path if not excluded_path(p)]
def guard(event,args):
    if event in ('open','os.listdir','os.scandir') and args and excluded_path(args[0]):
        raise PermissionError(f'excluded workload or checkout access: {args[0]}')
sys.addaudithook(guard)
site=Path.cwd()/'site'
sys.path.insert(0,str(site))
import pysr
assert Path(pysr.__file__).resolve().is_relative_to(site)
sys.argv=['portable.py',*sys.argv[2:]]
runpy.run_path(str(Path.cwd()/'portable.py'),run_name='__main__')
"""
        # Keep output outside the denied checkout until the subprocess exits.
        subprocess.run(
            [
                sys.executable,
                "-I",
                "-c",
                launcher,
                os.pathsep.join(map(str, [root, *excluded_paths])),
                "--out",
                str(stage / "run"),
                "--budget",
                str(budget),
            ],
            cwd=stage,
            check=True,
        )
        shutil.copytree(stage / "run", out)
    (out / "wheel-audit.json").write_text(
        json.dumps(
            {
                "wheel": wheel.name,
                "sha256": hashlib.sha256(wheel.read_bytes()).hexdigest(),
                "members_checked": len(members),
                "excluded_content_tokens": forbidden_tokens,
                "source_checkout_excluded": True,
                "additional_excluded_paths": list(map(str, excluded_paths)),
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--wheel", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--budget", type=int, default=36)
    p.add_argument("--exclude-token", action="append", default=[])
    p.add_argument("--exclude-path", action="append", type=Path, default=[])
    args = p.parse_args()
    check(args.wheel, args.out, args.budget, args.exclude_token, args.exclude_path)
