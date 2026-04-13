#!/usr/bin/env python3
"""
Auto-detect and merge sharded checkpoints (FSDP / Megatron) into a HuggingFace
compatible model directory. This is a lightweight wrapper that calls the
existing `legacy_model_merger.py` script so we don't duplicate merging logic.

Usage:
  python auto_merge_checkpoints.py --ckpt_dir /path/to/checkpoint_dir --target_dir /path/to/output
"""
import argparse
import os
import re
import subprocess
import sys
from pathlib import Path


def detect_backend(ckpt_dir: str) -> str:
    # If huggingface dir already exists, no merge needed
    if (Path(ckpt_dir) / "huggingface").exists() or (Path(ckpt_dir) / "huggingface_merged").exists():
        return "already_hf"

    # FSDP: look for files like model_world_size_<N>_rank_0.pt
    for f in os.listdir(ckpt_dir):
        if re.match(r"model_world_size_\d+_rank_0\.pt", f):
            return "fsdp"

    # Megatron: check for sharded directories containing model.pt and mp_rank in name
    for entry in os.listdir(ckpt_dir):
        p = Path(ckpt_dir) / entry
        if p.is_dir():
            files = [x.name for x in p.iterdir() if x.is_file()]
            if "model.pt" in files and re.search(r"mp_rank_", entry):
                return "megatron"

    return "unknown"


def run_merger(backend: str, ckpt_dir: str, target_dir: str, extra_args: list[str]):
    # legacy_model_merger.py is expected to live in code/verl/scripts
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "legacy_model_merger.py"
    # If not found in the expected place, fallback to relative path
    if not script_path.exists():
        script_path = Path(__file__).resolve().parents[2] / "scripts" / "legacy_model_merger.py"

    if not script_path.exists():
        print(f"legacy_model_merger.py not found at {script_path}. Cannot merge.")
        sys.exit(2)

    cmd = [sys.executable, str(script_path), "merge", "--backend", backend, "--local_dir", ckpt_dir, "--target_dir", target_dir]
    cmd += extra_args
    print("Running:", " ".join(cmd))
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    print(res.stdout)
    if res.returncode != 0:
        print(f"Merger failed with return code {res.returncode}")
        sys.exit(res.returncode)


def main():
    parser = argparse.ArgumentParser(description="Auto merge sharded checkpoints to HF format")
    parser.add_argument("--ckpt_dir", required=True, help="Checkpoint directory to inspect")
    parser.add_argument("--target_dir", required=False, help="Directory to save merged HF model (defaults to ckpt_dir/huggingface)")
    parser.add_argument("--tie-word-embedding", action="store_true", help="Pass through to megatron merger")
    parser.add_argument("--is-value-model", action="store_true", help="Pass through to megatron merger")
    args = parser.parse_args()

    ckpt_dir = args.ckpt_dir
    target_dir = args.target_dir or str(Path(ckpt_dir) / "huggingface_merged")

    backend = detect_backend(ckpt_dir)
    if backend == "already_hf":
        print(f"HuggingFace dir already present in {ckpt_dir}, nothing to do.")
        return

    if backend == "unknown":
        print(f"Could not detect sharded checkpoint format in {ckpt_dir}. Trying to search one level deeper...")
        # try one-level-deep search: many checkpoints keep shards under an "actor" subdir
        for entry in sorted(os.listdir(ckpt_dir)):
            child = Path(ckpt_dir) / entry
            if child.is_dir():
                print(f"Checking subdir: {child}")
                backend = detect_backend(str(child))
                if backend != "unknown":
                    print(f"Detected backend {backend} in subdir {child}. Will attempt merge there.")
                    ckpt_dir = str(child)
                    break

    if backend == "unknown":
        print(f"Still could not detect sharded checkpoint format in {ckpt_dir} or its immediate subdirs.")
        print("Looked for 'model_world_size_*_rank_0.pt' (FSDP) or 'mp_rank_*' directories (Megatron).")
        sys.exit(1)

    extra = []
    if args.tie_word_embedding:
        extra.append("--tie-word-embedding")
    if args.is_value_model:
        extra.append("--is-value-model")

    os.makedirs(target_dir, exist_ok=True)
    run_merger(backend, ckpt_dir, target_dir, extra)


if __name__ == "__main__":
    main()
