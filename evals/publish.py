"""Copy a finished evaluation report from runs/ (local) into results/ (in git).

Evaluations write to runs/<tag>/evaluation/, which git ignores, so unfinished work never shows up on
GitHub by itself. Run this only when a report is final, then review the diff.

    python -m evals.publish --version v2.4                                   # runs/current/evaluation
    python -m evals.publish --version v3.5 --from runs/cand/evaluation_v3
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from prospects import config

RESULTS_DIR = config.REPO_ROOT / "results"


def _repo_relative(path: str) -> str:
    """Drop the machine-specific prefix: C:\\...\\repo\\runs\\x -> runs/x."""
    p = path.replace("\\", "/")
    root = config.REPO_ROOT.as_posix() + "/"
    return p[len(root):] if p.lower().startswith(root.lower()) else p


def publish(src: Path, version: str, results_dir: Path = RESULTS_DIR) -> list[Path]:
    """Copy the CSV, Markdown and headline files; return the paths written."""
    if not (src / "headline.json").exists():
        raise FileNotFoundError(f"{src} has no headline.json; run evals.run first")
    dst = results_dir / version
    dst.mkdir(parents=True, exist_ok=True)
    written = []
    for f in sorted([*src.glob("*.csv"), *src.glob("*.md")]):
        shutil.copyfile(f, dst / f.name)
        written.append(dst / f.name)
    head = json.loads((src / "headline.json").read_text(encoding="utf-8"))
    for key in ("model", "val_long"):
        if key in head:
            head[key] = _repo_relative(head[key])
    (dst / "headline.json").write_text(json.dumps(head, indent=2) + "\n", encoding="utf-8")
    return written + [dst / "headline.json"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", required=True, help="Folder under results/, e.g. v3.5.")
    ap.add_argument("--from", dest="src", default=str(config.run().evaluation),
                    help="Report directory to publish (default: runs/current/evaluation).")
    args = ap.parse_args()
    written = publish(Path(args.src), args.version)
    print(f"Published {len(written)} files to {written[-1].parent}")


if __name__ == "__main__":
    main()
