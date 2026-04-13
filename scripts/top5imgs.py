"""
Add top-K image matches for each query using jina-embeddings-v4.

Supports:
- Single dataset mode: --json_path + --img_dir
- Batch mode: --datasets_root + --datasets (comma-separated)

For batch mode, each dataset directory is expected to have:
- img/ with jpg images
- a json file named after the dataset, e.g.:
  docbench_pdf_document -> docbench.json
  mmlongbench_pdf_document -> mmlongbench.json
  slidevqa_pdf_document -> slidevqa.json
"""
# python DFAR/scripts/top5imgs.py \
#   --json_path DFAR/Dataset/vidoseek_pdf_document/vidoseek.json \
#   --img_dir DFAR/Dataset/vidoseek_pdf_document/img \
#   --model_path DFAR/models/jina-embeddings-v4 \
#   --device cuda:4

import argparse
import json
import os
from typing import Dict, List, Tuple

import numpy as np
import torch
from PIL import Image
from transformers import AutoModel


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Add top-K image matches to dataset JSON")

    # Single dataset mode
    parser.add_argument("--json_path", type=str, help="Path to the dataset JSON file")
    parser.add_argument("--img_dir", type=str, help="Directory containing images")

    # Batch mode
    parser.add_argument(
        "--datasets_root",
        type=str,
        help="Root directory containing dataset folders",
    )
    parser.add_argument(
        "--datasets",
        type=str,
        help="Comma-separated dataset folder names (e.g., docbench_pdf_document,mmlongbench_pdf_document)",
    )

    parser.add_argument(
        "--model_path",
        type=str,
        required=True,
        help="Local path to jina-embeddings-v4 model",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="mps",
        help="Device for inference (e.g., mps, cpu, cuda)",
    )
    parser.add_argument(
        "--top_k",
        type=int,
        default=5,
        help="Number of top images to store",
    )
    parser.add_argument(
        "--image_batch_size",
        type=int,
        default=1,
        help="Batch size for image encoding",
    )
    parser.add_argument(
        "--text_batch_size",
        type=int,
        default=32,
        help="Batch size for text encoding",
    )
    parser.add_argument(
        "--prompt_name",
        type=str,
        default="passage",
        help="Prompt name for text encoding",
    )
    parser.add_argument(
        "--max_image_side",
        type=int,
        default=1024,
        help="Resize images so longest side <= this value (0 to disable)",
    )
    return parser.parse_args()


def load_json_list(json_path: str) -> Tuple[List[dict], str]:
    with open(json_path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    if isinstance(raw, list):
        return raw, ""
    if isinstance(raw, dict) and isinstance(raw.get("examples"), list):
        return raw["examples"], "examples"
    raise ValueError("Unsupported JSON structure: expected list or dict with 'examples' list")


def save_json_list(json_path: str, data: List[dict], container_key: str) -> None:
    with open(json_path, "w", encoding="utf-8") as f:
        if container_key:
            json.dump({container_key: data}, f, ensure_ascii=False, indent=2)
        else:
            json.dump(data, f, ensure_ascii=False, indent=2)


def list_jpg_images(img_dir: str) -> Dict[str, List[str]]:
    """Return mapping: file_stem -> list of image file paths."""
    mapping: Dict[str, List[str]] = {}
    for name in os.listdir(img_dir):
        if not name.lower().endswith(".jpg"):
            continue
        # expected pattern: STEM_1.jpg
        stem = name.rsplit("_", 1)[0]
        mapping.setdefault(stem, []).append(os.path.join(img_dir, name))
    # keep a stable order
    for k in mapping:
        mapping[k].sort()
    return mapping


def normalize_embeddings(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True) + 1e-12
    return x / norms


def encode_texts(model, texts: List[str], task: str, prompt_name: str, batch_size: int) -> np.ndarray:
    embeddings: List[np.ndarray] = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            batch_emb = model.encode_text(texts=batch, task=task, prompt_name=prompt_name)
            batch_emb = torch.stack(batch_emb).to("cpu").numpy().astype("float32")
            embeddings.append(batch_emb)
    return np.vstack(embeddings) if embeddings else np.zeros((0, 0), dtype="float32")


def encode_images(
    model, image_paths: List[str], task: str, batch_size: int, max_image_side: int
) -> np.ndarray:
    embeddings: List[np.ndarray] = []
    with torch.no_grad():
        for i in range(0, len(image_paths), batch_size):
            batch_paths = image_paths[i : i + batch_size]
            images = []
            for p in batch_paths:
                img = Image.open(p).convert("RGB")
                if max_image_side and max(img.size) > max_image_side:
                    img.thumbnail((max_image_side, max_image_side), Image.BICUBIC)
                images.append(img)
            batch_emb = model.encode_image(images=images, task=task)
            batch_emb = torch.stack(batch_emb).to("cpu").numpy().astype("float32")
            embeddings.append(batch_emb)
    return np.vstack(embeddings) if embeddings else np.zeros((0, 0), dtype="float32")


def derive_json_path(dataset_dir: str) -> str:
    base = os.path.basename(dataset_dir)
    if base.endswith("_pdf_document"):
        json_name = base.replace("_pdf_document", "") + ".json"
    elif base.endswith("_document"):
        json_name = base.replace("_document", "") + ".json"
    else:
        json_name = base + ".json"
    return os.path.join(dataset_dir, json_name)


def process_single_dataset(
    model,
    json_path: str,
    img_dir: str,
    top_k: int,
    image_batch_size: int,
    text_batch_size: int,
    prompt_name: str,
    max_image_side: int,
) -> None:
    print(f"Loading dataset: {json_path}")
    data, container_key = load_json_list(json_path)

    print(f"Scanning images in: {img_dir}")
    stem_to_images = list_jpg_images(img_dir)

    # Pre-collect queries and stems
    queries: List[str] = []
    stems: List[str] = []
    for item in data:
        query = item.get("query", "")
        file_name = item.get("meta_info", {}).get("file_name", "")
        stem = os.path.splitext(os.path.basename(file_name))[0]
        queries.append(query)
        stems.append(stem)

    print("Encoding queries...")
    text_embs = encode_texts(
        model,
        texts=queries,
        task="retrieval",
        prompt_name=prompt_name,
        batch_size=text_batch_size,
    )
    text_embs = normalize_embeddings(text_embs)

    # Cache image embeddings per stem
    image_cache: Dict[str, Tuple[List[str], np.ndarray]] = {}

    print("Matching top images for each query...")
    for idx, item in enumerate(data):
        stem = stems[idx]
        image_paths = stem_to_images.get(stem, [])
        if not image_paths:
            item["top5_images"] = []
            continue

        if stem not in image_cache:
            img_embs = encode_images(
                model,
                image_paths=image_paths,
                task="retrieval",
                batch_size=image_batch_size,
                max_image_side=max_image_side,
            )
            img_embs = normalize_embeddings(img_embs)
            image_cache[stem] = (image_paths, img_embs)

        cached_paths, cached_embs = image_cache[stem]
        q_emb = text_embs[idx : idx + 1]
        sims = (q_emb @ cached_embs.T).squeeze(0)
        k = min(top_k, sims.shape[0])
        top_idx = np.argsort(-sims)[:k]

        # store file names (not full paths)
        top_images = [os.path.basename(cached_paths[i]) for i in top_idx]
        item["top5_images"] = top_images

    print("Saving updated JSON...")
    save_json_list(json_path, data, container_key)
    print("Done.")


def main() -> None:
    args = parse_args()

    if not args.json_path and not args.datasets_root:
        raise ValueError("Provide either --json_path/--img_dir or --datasets_root/--datasets")

    print(f"Loading model from {args.model_path} ...")
    model = AutoModel.from_pretrained(
        args.model_path,
        trust_remote_code=True,
        device_map=args.device,
    )
    model.eval()

    if args.json_path:
        if not args.img_dir:
            raise ValueError("--img_dir is required when using --json_path")
        process_single_dataset(
            model,
            json_path=args.json_path,
            img_dir=args.img_dir,
            top_k=args.top_k,
            image_batch_size=args.image_batch_size,
            text_batch_size=args.text_batch_size,
            prompt_name=args.prompt_name,
            max_image_side=args.max_image_side,
        )
        return

    dataset_names = [d.strip() for d in (args.datasets or "").split(",") if d.strip()]
    if not dataset_names:
        raise ValueError("--datasets must be provided in batch mode")

    for name in dataset_names:
        dataset_dir = os.path.join(args.datasets_root, name)
        json_path = derive_json_path(dataset_dir)
        img_dir = os.path.join(dataset_dir, "img")

        print("\n" + "=" * 60)
        print(f"Dataset: {name}")
        print(f"JSON:    {json_path}")
        print(f"IMG:     {img_dir}")
        print("=" * 60)

        process_single_dataset(
            model,
            json_path=json_path,
            img_dir=img_dir,
            top_k=args.top_k,
            image_batch_size=args.image_batch_size,
            text_batch_size=args.text_batch_size,
            prompt_name=args.prompt_name,
            max_image_side=args.max_image_side,
        )


if __name__ == "__main__":
    main()
