"""Upload a structured ViCLIP-OT-next run directory to Hugging Face Hub."""

from __future__ import annotations

import argparse
from pathlib import Path

from huggingface_hub import HfApi

DEFAULT_REPO_ID = "minhnguyent546/ViCLIP-OT-next-artifacts"


def find_latest_run_dir(group_dir: Path, run_name: str) -> Path:
    candidates = sorted(
        path
        for path in group_dir.iterdir()
        if path.is_dir() and path.name.endswith(f"-{run_name}")
    )
    if len(candidates) == 0:
        raise FileNotFoundError(
            f"No checkpoint directory ending with '-{run_name}' found under {group_dir}"
        )
    return candidates[-1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Upload ViCLIP-OT-next run artifacts to HF Hub.")
    parser.add_argument("--repo_id", type=str, default=DEFAULT_REPO_ID)
    parser.add_argument("--exp_group", type=str, required=True)
    parser.add_argument("--run_name", type=str, required=True)
    parser.add_argument(
        "--checkpoints_root", type=Path, default=Path("./checkpoints/viclip_ot_next")
    )
    parser.add_argument("--run_dir", type=Path, default=None)
    parser.add_argument("--commit_message", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.run_dir is not None:
        source_dir = args.run_dir
    else:
        group_dir = args.checkpoints_root / args.exp_group
        source_dir = find_latest_run_dir(group_dir=group_dir, run_name=args.run_name)

    path_in_repo = f"runs/{args.exp_group}/{source_dir.name}"
    commit_message = (
        args.commit_message
        if args.commit_message is not None
        else f"upload({args.exp_group}): {source_dir.name}"
    )

    api = HfApi()
    api.upload_folder(
        folder_path=str(source_dir),
        path_in_repo=path_in_repo,
        repo_id=args.repo_id,
        repo_type="model",
        commit_message=commit_message,
    )
    print(
        f"Uploaded {source_dir} -> https://huggingface.co/{args.repo_id}/tree/main/{path_in_repo}"
    )


if __name__ == "__main__":
    main()
