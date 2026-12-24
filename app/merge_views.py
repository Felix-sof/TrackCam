"""
Merge views of one camera that are really the same picture -- e.g. a
camera that made separate "night", "dawn" and "day" views before views
learned to follow the light.

    python app/merge_views.py --scene scenes --camera dublin --views 0 1 2

Stop the camera first. The views folder is copied to views_backup_<time>
before anything changes; the merged model takes the first index given and
the remaining views are renumbered.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.scene_model import SceneModel, merge_models  # noqa: E402


def merge_views(views_dir: Path, indices: list[int]) -> Path:
    files = sorted(p for p in views_dir.glob("view_*.npz") if not p.name.endswith(".tmp.npz"))
    models = [SceneModel.load(p) for p in files]
    if len(set(indices)) < 2 or any(i < 0 or i >= len(models) for i in indices):
        raise ValueError(f"need two or more of the {len(models)} views (0..{len(models) - 1})")
    backup = views_dir.with_name(f"views_backup_{datetime.now():%Y%m%d-%H%M%S}")
    shutil.copytree(views_dir, backup)
    keep = sorted(set(indices))
    merged = merge_models([models[i] for i in keep])
    result = [merged if i == keep[0] else m for i, m in enumerate(models) if i not in keep[1:]]
    for p in files:
        p.unlink()
    for i, m in enumerate(result):
        m.save(views_dir / f"view_{i:02d}.npz")
    return backup


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scene", default="scenes")
    ap.add_argument("--camera", required=True)
    ap.add_argument("--views", type=int, nargs="+", required=True)
    args = ap.parse_args()
    views_dir = Path(args.scene) / args.camera / "views"
    backup = merge_views(views_dir, args.views)
    left = len(list(views_dir.glob("view_*.npz")))
    print(f"merged views {sorted(set(args.views))} of '{args.camera}'; {left} view(s) now. "
          f"Backup: {backup}")


if __name__ == "__main__":
    main()
