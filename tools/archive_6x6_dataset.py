#!/usr/bin/env python3
"""Archive the first verified 6 x 6 best-model dataset.

Copies the original training run, greedy evaluation run and saved policy into
``data/datasets/epuck_maze_6x6_qlearning/`` without modifying the source runs.
Writes a manifest with SHA-256 checksums, row counts and the verified summary,
plus a README for the archived dataset.

Usage:
    python tools/archive_6x6_dataset.py
    python tools/archive_6x6_dataset.py --force
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TRAIN = PROJECT_ROOT / "data" / "runs" / "train_qlearning"
DEFAULT_EVAL = PROJECT_ROOT / "data" / "runs" / "eval_demo"
DEFAULT_POLICY_DIR = PROJECT_ROOT / "data" / "policies"
DEFAULT_OUT = PROJECT_ROOT / "data" / "datasets" / "epuck_maze_6x6_qlearning"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def count_csv_rows(path: Path) -> tuple[int, list[str]]:
    """Return (data row count, header columns) without loading the file."""
    with open(path, "r", encoding="utf-8", newline="") as handle:
        header_line = handle.readline().rstrip("\r\n")
        header = header_line.split(",") if header_line else []
        rows = 0
        for line in handle:
            if line.strip():
                rows += 1
    return rows, header


def read_episode_counts(path: Path) -> dict:
    counts = {"train": 0, "post_eval": 0, "eval": 0}
    successes = {"train": 0, "post_eval": 0, "eval": 0}
    gt_successes = {"train": 0, "post_eval": 0, "eval": 0}
    with open(path, "r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            phase = row["episode_phase"]
            if phase not in counts:
                continue
            counts[phase] += 1
            successes[phase] += int(float(row["success"]))
            gt_successes[phase] += int(float(row["success_gt"]))
    return {"episodes": counts, "successes": successes, "successes_gt": gt_successes}


def read_eval_episode(path: Path) -> dict:
    with open(path, "r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["episode_phase"] != "eval":
                continue
            return {
                "macro_steps": int(float(row["macro_steps"])),
                "collisions": int(float(row["collisions"])),
                "ticks": int(float(row["ticks"])),
                "sim_duration_s": float(row["duration_sim_s"]),
                "success_gt": int(float(row["success_gt"])),
            }
    raise RuntimeError(f"No eval episode row found in {path}")


def copy_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def render_readme(manifest: dict) -> str:
    s = manifest["summary"]
    files = manifest["files"]
    total_mb = sum(f["size_bytes"] for f in files) / (1024 * 1024)
    lines = [
        "# Archived dataset: first best 6 x 6 tabular Q-learning model",
        "",
        "This folder is a self-contained, read-only archive of the original",
        "verified 6 x 6 run (`worlds/epuck_maze.wbt`). It preserves the full",
        "training dataset, greedy evaluation dataset and saved best Q-table",
        "before the controller moved to training-first multi-world defaults.",
        "",
        "## Contents",
        "",
        "| Folder | What it contains |",
        "| --- | --- |",
        "| `train/` | Complete `data/runs/train_qlearning` run: 55 training episodes + 3 greedy post-eval episodes, all telemetry ticks, transitions, episode rows, per-episode Q snapshots, final Q-table and run metadata |",
        "| `eval/` | Complete `data/runs/eval_demo` run: 1 dedicated greedy evaluation episode loading the saved best policy |",
        "| `policy/` | Saved best policy archive: `.npz` table, `.csv`, manifest, training config, calibration and notes |",
        "| `manifest.json` | Checksums, row counts, verified results and source paths for every archived file |",
        "",
        "## Dataset files that matter most",
        "",
        "- `train/transitions.csv` - one row per macro action / Q-learning transition "
        f"({manifest['rows']['train_transitions']:,} rows).",
        "- `train/telemetry.csv` - dense 32 ms sensor/motor/pose telemetry "
        f"({manifest['rows']['train_telemetry']:,} rows).",
        "- `train/episodes.csv` - one row per training episode "
        f"({manifest['rows']['train_episodes']} rows).",
        "- `train/q_table.npz` / `train/q_table.csv` - final learned 114-state Q-table.",
        "- `train/q_snapshots/q_ep_*.npz` - one Q-table checkpoint after every training episode.",
        "- `eval/transitions.csv`, `eval/telemetry.csv`, `eval/episodes.csv` - the greedy "
        "evaluation of the saved policy.",
        "- `policy/epuck_maze_6x6_qlearning_best.npz` - canonical archived best table.",
        "",
        "## Verified result (from the archived runs)",
        "",
        f"- Training: {s['training']['successes_gt']} / {s['training']['episodes']} training episodes "
        f"reached the ground-truth goal; first success at episode {s['training']['first_success_episode']}; "
        f"last 10 episodes: {s['training']['last10_successes_gt']} / 10.",
        f"- Post-training greedy eval inside the training run: {s['training']['post_eval_successes_gt']} / "
        f"{s['training']['post_eval_episodes']} solved; macro steps {s['training']['post_eval_macro_steps']}.",
        f"- Dedicated greedy eval: goal reached = **{'YES' if s['eval']['success_gt'] else 'NO'}**, "
        f"{s['eval']['macro_steps']} macro steps, {s['eval']['collisions']} collisions, "
        f"{s['eval']['ticks']} control ticks ({s['eval']['sim_duration_s']:.1f} s simulated).",
        f"- Q-table: {s['q_table']['n_states']} states, {s['q_table']['states_visited_total']} stored visits, "
        f"{s['q_table']['total_q_updates']} tabular Q-updates, gamma {s['q_table']['gamma']}.",
        f"- Archive size: {total_mb:.1f} MiB across {len(files)} files.",
        "",
        "## Loading it",
        "",
        "```python",
        "import numpy as np",
        "from pathlib import Path",
        "",
        "root = Path('data/datasets/epuck_maze_6x6_qlearning')",
        "data = np.load(root / 'policy/epuck_maze_6x6_qlearning_best.npz')",
        "states = data['states']       # (N, 6): cx, cy, heading, vision_band, light_band, side_context",
        "q_values = data['q_values']   # (N, 4): forward, left, right, back",
        "```",
        "",
        "To evaluate the archived table in Webots on the original 6 x 6 world:",
        "",
        "```powershell",
        "cd C:\\Users\\HP\\Documents\\Webots\\epuck-maze",
        "$env:EPUCK_MAZE_MODE = \"eval\"",
        "$env:EPUCK_MAZE_RUN_TAG = \"eval_archived_best\"",
        "$env:EPUCK_MAZE_POLICY_PATH = \"data\\datasets\\epuck_maze_6x6_qlearning\\policy\\epuck_maze_6x6_qlearning_best.npz\"",
        "webots --batch --mode=fast --no-rendering --minimize worlds\\epuck_maze.wbt",
        "```",
        "",
        "The archived `.npz` and the original `data/policies/` copy have the same",
        "SHA-256; this dataset is a preserved copy and does not replace the active",
        "`data/runs/` or `data/policies/` folders.",
        "",
        "## Integrity",
        "",
        "`manifest.json` lists every archived file with its size and SHA-256.",
        "`python tools/archive_6x6_dataset.py --verify-only` re-checks them.",
        "",
    ]
    return "\n".join(lines)


def build_archive(train_dir: Path, eval_dir: Path, policy_dir: Path, out_dir: Path) -> dict:
    if out_dir.exists():
        raise FileExistsError(
            f"Archive already exists: {out_dir}. Use --force to rebuild it or --verify-only to check it."
        )
    for required in (
        train_dir / "episodes.csv",
        train_dir / "transitions.csv",
        train_dir / "telemetry.csv",
        train_dir / "done.json",
        eval_dir / "episodes.csv",
        eval_dir / "transitions.csv",
        eval_dir / "telemetry.csv",
        eval_dir / "done.json",
        policy_dir / "epuck_maze_6x6_qlearning_best.npz",
    ):
        if not required.is_file():
            raise FileNotFoundError(f"Required source artifact missing: {required}")

    tmp_dir = out_dir.with_name(out_dir.name + ".tmp")
    if tmp_dir.exists():
        raise FileExistsError(f"Temporary archive folder already exists: {tmp_dir}")

    file_sources: dict[str, Path] = {}
    try:
        for sub, src_dir in (("train", train_dir), ("eval", eval_dir)):
            for src in sorted(src_dir.rglob("*")):
                if src.is_file():
                    rel = Path(sub) / src.relative_to(src_dir)
                    copy_file(src, tmp_dir / rel)
                    file_sources[rel.as_posix()] = src
        for src in sorted(policy_dir.iterdir()):
            if src.is_file() and src.name != "README.md":
                rel = Path("policy") / src.name
                copy_file(src, tmp_dir / rel)
                file_sources[rel.as_posix()] = src

        files = []
        for rel in sorted(file_sources):
            dst = tmp_dir / rel
            src = file_sources[rel]
            src_sha = sha256_file(src)
            dst_sha = sha256_file(dst)
            if src_sha != dst_sha or src.stat().st_size != dst.stat().st_size:
                raise RuntimeError(f"Copy mismatch for {rel}")
            files.append(
                {
                    "path": rel,
                    "size_bytes": dst.stat().st_size,
                    "sha256": dst_sha,
                    "source": src.relative_to(PROJECT_ROOT).as_posix()
                    if src.is_relative_to(PROJECT_ROOT)
                    else str(src),
                }
            )

        train_done = json.loads((tmp_dir / "train" / "done.json").read_text(encoding="utf-8"))
        eval_done = json.loads((tmp_dir / "eval" / "done.json").read_text(encoding="utf-8"))
        policy_manifest = json.loads(
            (tmp_dir / "policy" / "epuck_maze_6x6_qlearning_best.json").read_text(encoding="utf-8")
        )
        with np.load(tmp_dir / "policy" / "epuck_maze_6x6_qlearning_best.npz") as npz:
            n_states = int(len(npz["states"]))
            n_actions = int(npz["q_values"].shape[1])
            states_visited_total = int(npz["state_visits"].sum())
            state_updates_total = int(npz["state_updates"].sum())
            gamma = float(npz["gamma"])
        train_ep_counts = read_episode_counts(tmp_dir / "train" / "episodes.csv")
        eval_ep_counts = read_episode_counts(tmp_dir / "eval" / "episodes.csv")
        eval_episode = read_eval_episode(tmp_dir / "eval" / "episodes.csv")

        rows = {}
        columns = {}
        for name, path in (
            ("train_transitions", tmp_dir / "train" / "transitions.csv"),
            ("train_telemetry", tmp_dir / "train" / "telemetry.csv"),
            ("train_episodes", tmp_dir / "train" / "episodes.csv"),
            ("eval_transitions", tmp_dir / "eval" / "transitions.csv"),
            ("eval_telemetry", tmp_dir / "eval" / "telemetry.csv"),
            ("eval_episodes", tmp_dir / "eval" / "episodes.csv"),
        ):
            rows[name], columns[name] = count_csv_rows(path)

        if train_ep_counts["episodes"]["train"] != int(train_done["training_episodes"]):
            raise RuntimeError("Training episodes.csv count does not match train done.json")
        if train_ep_counts["successes_gt"]["train"] != int(train_done["training_successes_gt"]):
            raise RuntimeError("Training success_gt count does not match train done.json")
        if eval_ep_counts["episodes"]["eval"] != int(eval_done["eval_episodes"]):
            raise RuntimeError("Eval episodes.csv count does not match eval done.json")
        if int(eval_ep_counts["successes_gt"]["eval"]) != int(eval_done["eval_successes_gt"]):
            raise RuntimeError("Eval success_gt count does not match eval done.json")

        manifest = {
            "schema": "epuck_maze_dataset_v1",
            "name": "epuck_maze_6x6_qlearning_first_best",
            "created_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()),
            "description": (
                "Archived dataset for the first verified best 6 x 6 tabular Q-learning model. "
                "Contains the complete training run, dedicated greedy eval run and saved best policy. "
                "Tabular Q-learning / Q-table only; no neural network."
            ),
            "world": policy_manifest.get("maze", {}),
            "model": {
                "policy_npz": "policy/epuck_maze_6x6_qlearning_best.npz",
                "policy_sha256": sha256_file(tmp_dir / "policy" / "epuck_maze_6x6_qlearning_best.npz"),
                "q_table": policy_manifest.get("q_table", {}),
                "state_tuple": policy_manifest.get("q_table", {}).get("state_tuple", []),
                "action_short": policy_manifest.get("q_table", {}).get("action_short", []),
            },
            "rows": rows,
            "columns": {k: v for k, v in columns.items()},
            "summary": {
                "training": {
                    "episodes": int(train_done["training_episodes"]),
                    "successes_gt": int(train_done["training_successes_gt"]),
                    "first_success_episode": policy_manifest.get("training_results", {}).get("first_success_episode"),
                    "last10_successes_gt": int(train_done["last10_training_successes"]),
                    "post_eval_episodes": int(train_done["post_eval_episodes"]),
                    "post_eval_successes_gt": int(train_done["post_eval_successes_gt"]),
                    "post_eval_macro_steps": [int(v) for v in train_done["post_eval_macro_steps"]],
                },
                "eval": {
                    "episodes": int(eval_done["eval_episodes"]),
                    "success_gt": int(eval_episode["success_gt"]),
                    "macro_steps": int(eval_episode["macro_steps"]),
                    "collisions": int(eval_episode["collisions"]),
                    "ticks": int(eval_episode["ticks"]),
                    "sim_duration_s": float(eval_episode["sim_duration_s"]),
                },
                "q_table": {
                    "n_states": n_states,
                    "n_actions": n_actions,
                    "states_visited_total": states_visited_total,
                    "state_updates_total": state_updates_total,
                    "total_q_updates": int(train_done["total_q_updates"]),
                    "gamma": gamma,
                },
            },
            "episode_checks": {"train": train_ep_counts, "eval": eval_ep_counts},
            "source": {
                "train_run": train_dir.relative_to(PROJECT_ROOT).as_posix()
                if train_dir.is_relative_to(PROJECT_ROOT)
                else str(train_dir),
                "eval_run": eval_dir.relative_to(PROJECT_ROOT).as_posix()
                if eval_dir.is_relative_to(PROJECT_ROOT)
                else str(eval_dir),
                "policy_dir": policy_dir.relative_to(PROJECT_ROOT).as_posix()
                if policy_dir.is_relative_to(PROJECT_ROOT)
                else str(policy_dir),
            },
            "files": files,
        }

        (tmp_dir / "README.md").write_text(render_readme(manifest), encoding="utf-8", newline="\n")
        manifest["readme_sha256"] = sha256_file(tmp_dir / "README.md")
        (tmp_dir / "manifest.json").write_text(
            json.dumps(manifest, indent=2, default=str) + "\n", encoding="utf-8", newline="\n"
        )
        tmp_dir.rename(out_dir)
        return manifest
    except Exception:
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)
        raise


def verify_archive(out_dir: Path) -> dict:
    manifest_path = out_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Archive manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    bad = []
    for item in manifest["files"]:
        path = out_dir / item["path"]
        if not path.is_file():
            bad.append(f"missing: {item['path']}")
            continue
        if path.stat().st_size != item["size_bytes"]:
            bad.append(f"size mismatch: {item['path']}")
            continue
        if sha256_file(path) != item["sha256"]:
            bad.append(f"sha256 mismatch: {item['path']}")
    readme = out_dir / "README.md"
    if not readme.is_file() or sha256_file(readme) != manifest.get("readme_sha256"):
        bad.append("README.md mismatch")
    if bad:
        raise RuntimeError("Archive verification failed:\n  " + "\n  ".join(bad))
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train", default=str(DEFAULT_TRAIN))
    parser.add_argument("--eval", default=str(DEFAULT_EVAL))
    parser.add_argument("--policy-dir", default=str(DEFAULT_POLICY_DIR))
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--force", action="store_true", help="replace an existing archive under --out")
    parser.add_argument("--verify-only", action="store_true", help="verify checksums of an existing archive")
    args = parser.parse_args()

    out_dir = Path(args.out)
    if args.verify_only:
        manifest = verify_archive(out_dir)
        print(
            f"archive verified: {out_dir} ({len(manifest['files'])} files, "
            f"{sum(f['size_bytes'] for f in manifest['files']) / (1024 * 1024):.1f} MiB)"
        )
        return 0

    if out_dir.exists():
        if not args.force:
            print(f"Archive exists (verify skipped unless --verify-only): {out_dir}")
            return 1
        # --force only removes the archive directory explicitly selected by --out.
        shutil.rmtree(out_dir)

    manifest = build_archive(
        Path(args.train), Path(args.eval), Path(args.policy_dir), out_dir
    )
    verify_archive(out_dir)
    s = manifest["summary"]
    print(
        f"archived {len(manifest['files'])} files to {out_dir} "
        f"({sum(f['size_bytes'] for f in manifest['files']) / (1024 * 1024):.1f} MiB)"
    )
    print(
        f"rows: train transitions={manifest['rows']['train_transitions']:,}, "
        f"telemetry={manifest['rows']['train_telemetry']:,}, episodes={manifest['rows']['train_episodes']}; "
        f"eval transitions={manifest['rows']['eval_transitions']:,}, telemetry={manifest['rows']['eval_telemetry']:,}"
    )
    print(
        f"verified: train success_gt={s['training']['successes_gt']}/{s['training']['episodes']}, "
        f"eval success_gt={s['eval']['success_gt']} in {s['eval']['macro_steps']} macros, "
        f"q_states={s['q_table']['n_states']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
