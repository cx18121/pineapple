from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from PIL import Image

from pineapple.protocol import compute_dirty_tiles


HF_TRAJ_BASE = "https://huggingface.co/datasets/Hcompany/trajectories/resolve/main"


def pull_hcompany_trajectory(traj_id: str, out_dir: Path) -> Path:
    traj_dir = out_dir / traj_id
    traj_dir.mkdir(parents=True, exist_ok=True)
    with httpx.Client(follow_redirects=True, timeout=60.0) as client:
        meta_resp = client.get(f"{HF_TRAJ_BASE}/data/t/{traj_id}.json")
        meta_resp.raise_for_status()
        meta = meta_resp.json()

        manifest_steps: list[dict[str, Any]] = []
        img_idx = 0
        for step in meta.get("steps", []):
            img_rel = step.get("image")
            if not img_rel:
                continue
            dst = traj_dir / f"step_{img_idx:03d}.jpg"
            if not dst.exists():
                img_resp = client.get(f"{HF_TRAJ_BASE}/{img_rel}")
                img_resp.raise_for_status()
                tmp = traj_dir / f"_tmp_{img_idx:03d}"
                tmp.write_bytes(img_resp.content)
                Image.open(tmp).convert("RGB").save(dst, format="JPEG", quality=90)
                tmp.unlink()

            calls = step.get("calls") or []
            action_name = calls[0].get("name", "none") if calls else "none"
            manifest_steps.append(
                {
                    "step_idx": img_idx,
                    "file": dst.name,
                    "action": action_name,
                    "calls": calls,
                }
            )
            img_idx += 1

    manifest = {
        "id": traj_id,
        "task": meta.get("task"),
        "instruction": meta.get("instruction"),
        "model": meta.get("model"),
        "score": meta.get("score"),
        "steps": manifest_steps,
    }
    (traj_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return traj_dir


def analyze_trajectory(traj_dir: Path, tile: int = 32) -> dict[str, Any]:
    manifest_path = traj_dir / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        entries = manifest["steps"]
    else:
        files = sorted(
            p for p in traj_dir.iterdir()
            if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
        )
        entries = [{"step_idx": i, "file": p.name, "action": "unknown"} for i, p in enumerate(files)]

    ratios: list[float] = []
    by_prev_action: dict[str, list[float]] = defaultdict(list)
    sizes_kb: list[float] = []
    prev_rgb: np.ndarray | None = None
    prev_action = "none"
    shape = (0, 0)

    for entry in entries:
        path = traj_dir / entry["file"]
        sizes_kb.append(path.stat().st_size / 1024.0)
        rgb = np.asarray(Image.open(path).convert("RGB"))
        shape = (rgb.shape[1], rgb.shape[0])
        if prev_rgb is not None:
            if rgb.shape != prev_rgb.shape:
                raise ValueError(f"Resolution mismatch at {path}: {rgb.shape} vs {prev_rgb.shape}")
            _, _, r = compute_dirty_tiles(prev_rgb, rgb, tile_size=tile, mean_threshold=3.0)
            ratios.append(r)
            by_prev_action[prev_action].append(r)
        prev_rgb = rgb
        prev_action = entry.get("action", "unknown")

    arr = np.array(ratios, dtype=np.float64)
    action_breakdown = {
        act: {
            "count": len(vals),
            "p50": round(float(np.median(vals)), 4),
            "mean": round(float(np.mean(vals)), 4),
            "max": round(float(np.max(vals)), 4),
        }
        for act, vals in sorted(by_prev_action.items(), key=lambda kv: -len(kv[1]))
    }
    return {
        "trajectory": traj_dir.name,
        "frames": len(entries),
        "transitions": len(ratios),
        "resolution": f"{shape[0]}x{shape[1]}",
        "tile_size": tile,
        "mean_jpeg_kb": round(float(np.mean(sizes_kb)), 1),
        "dirty_p50": round(float(np.median(arr)), 4),
        "dirty_p90": round(float(np.percentile(arr, 90)), 4),
        "dirty_mean": round(float(arr.mean()), 4),
        "dirty_max": round(float(arr.max()), 4),
        "under_10pct": int((arr < 0.10).sum()),
        "under_25pct": int((arr < 0.25).sum()),
        "over_50pct": int((arr >= 0.50).sum()),
        "by_prev_action": action_breakdown,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=Path("traces"))
    parser.add_argument("--pull", nargs="*", default=[])
    parser.add_argument("--analyze", nargs="*", type=Path, default=[])
    parser.add_argument("--tile", type=int, default=32)
    args = parser.parse_args()

    dirs: list[Path] = list(args.analyze)
    for tid in args.pull:
        dirs.append(pull_hcompany_trajectory(tid, args.out_dir))

    reports = [analyze_trajectory(d, tile=args.tile) for d in dirs]
    print(json.dumps(reports, indent=2))


if __name__ == "__main__":
    main()
