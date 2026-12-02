"""Upload a ViCLIP-OT-next run directory to Hugging Face Hub."""

import argparse
import os
import re

from huggingface_hub import HfApi


def upload_artifact(args: argparse.Namespace) -> None:
    if args.run_dir is not None:
        run_dir = os.path.normpath(args.run_dir)
        if not os.path.isdir(run_dir):
            raise NotADirectoryError(f"Run directory not found: {run_dir}")
    else:
        group_dir = os.path.join(args.checkpoints_root, args.exp_group)
        if not os.path.isdir(group_dir):
            raise NotADirectoryError(f"Experiment group directory not found: {group_dir}")

        # Matches `viclip_ot/train.py` run directory names: "%Y-%m-%d_%H-%M-%S-<wandb_name>".
        # The zero-padded timestamp makes the last sorted match the latest run.
        run_dir_name_pattern = re.compile(
            r"\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}-" + re.escape(args.run_name)
        )
        candidates = sorted(
            entry.path
            for entry in os.scandir(group_dir)
            if entry.is_dir() and run_dir_name_pattern.fullmatch(entry.name) is not None
        )
        if len(candidates) == 0:
            raise FileNotFoundError(
                f"No run directory named '<timestamp>-{args.run_name}' found under {group_dir}"
            )
        run_dir = candidates[-1]

    run_dir_name = os.path.basename(run_dir)
    path_in_repo = f"runs/{args.exp_group}/{run_dir_name}"
    commit_message = args.commit_message
    if commit_message is None:
        commit_message = f"upload({args.exp_group}): {run_dir_name}"

    HfApi().upload_folder(
        folder_path=run_dir,
        path_in_repo=path_in_repo,
        repo_id=args.repo_id,
        repo_type="model",
        commit_message=commit_message,
    )
    print(f"Uploaded {run_dir} -> https://huggingface.co/{args.repo_id}/tree/main/{path_in_repo}")


def add_opts(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--repo_id",
        type=str,
        help="Hugging Face Hub repository to upload to",
        default="minhnguyent546/ViCLIP-OT-next-artifacts",
    )
    parser.add_argument(
        "--exp_group",
        type=str,
        required=True,
        help="Experiment group; the run is uploaded under runs/<exp_group>/ in the repo",
    )
    parser.add_argument(
        "--checkpoints_root",
        type=str,
        help="Root directory containing <exp_group>/ run directories (used with --run_name)",
        default="./checkpoints/viclip_ot_next",
    )
    run_source_group = parser.add_mutually_exclusive_group(required=True)
    run_source_group.add_argument(
        "--run_name",
        type=str,
        help="W&B run name; uploads the latest "
        "<checkpoints_root>/<exp_group>/<timestamp>-<run_name> directory",
        default=None,
    )
    run_source_group.add_argument(
        "--run_dir",
        type=str,
        help="Run directory to upload",
        default=None,
    )
    parser.add_argument(
        "--commit_message",
        type=str,
        help="Hub commit message (unset = 'upload(<exp_group>): <run directory name>')",
        default=None,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Upload a ViCLIP-OT-next run directory to Hugging Face Hub.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    add_opts(parser)
    args = parser.parse_args()

    upload_artifact(args)


if __name__ == "__main__":
    main()
