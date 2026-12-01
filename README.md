# DFAR: Demonstration-Free Agentic Reinforcement Learning with Curriculum Reward for Visually-Rich Document Question Answering

<div align="center">

**Code and Data Supplement**

</div>

DFAR is a demonstration-free reinforcement-learning framework for visually rich document question answering. It trains a vision-language model to coordinate page retrieval, local visual inspection, OCR, and answer generation without expert action trajectories or action-level supervised fine-tuning.

The framework combines:

- an evidence-gated multi-turn document agent with `search`, `crop`, `ocr`, and `answer` actions;
- decomposed trajectory rewards for format validity, retrieval quality, evidence use, interaction efficiency, and answer correctness;
- a dependency-aware curriculum that smoothly changes reward weights during GRPO training; and
- a page-level Jina Embeddings v4 retriever for long and visually dense documents.

DFAR is evaluated on [SlideVQA](https://huggingface.co/datasets/NTT-hil-insight/SlideVQA), [ViDoSeek](https://huggingface.co/datasets/autumncc/ViDoSeek), and [MMLongBench-Doc](https://huggingface.co/datasets/yubo2333/MMLongBench-Doc).

> The paper, trained checkpoints, and complete processed annotations will be released separately. Raw benchmark documents are governed by their original licenses and are not redistributed in this repository.

## Contents

- [Overview](#overview)
- [Repository Structure](#repository-structure)
- [Installation](#installation)
- [Model Preparation](#model-preparation)
- [Dataset Preparation](#dataset-preparation)
- [Retriever Index and Search Service](#retriever-index-and-search-service)
- [Training](#training)
- [Evaluation](#evaluation)
- [Ablation Studies](#ablation-studies)
- [Outputs and Metrics](#outputs-and-metrics)
- [Tests](#tests)
- [Reproduction Notes](#reproduction-notes)
- [Troubleshooting](#troubleshooting)
- [License](#license)
- [Acknowledgements](#acknowledgements)
- [Citation](#citation)

## Overview

[![DFAR framework](assets/framework.png)](assets/framework.pdf)

DFAR follows a retrieve-perceive-answer interaction loop. The first observation contains a bounded set of retrieved page images. The policy can then inspect available evidence directly, crop a region, call OCR for exact text, issue a refined page search, or terminate with an answer.

The policy emits exactly one JSON object at every step:

```json
{
  "think": "A brief high-level plan.",
  "action": "search",
  "arguments": {"query": "A specific retrieval query"},
  "answer": null
}
```
Valid actions are:

| Action | Arguments | Purpose |
|---|---|---|
| `search` | `{"query": "..."}` | Retrieve additional pages from the current document. |
| `crop` | `{"image_id": "...", "region": [x1, y1, x2, y2]}` | Inspect a normalized image region. |
| `ocr` | `{"image_id": "...", "region": [x1, y1, x2, y2]}` | Extract exact text from a normalized image region. |
| `answer` | `{}` | Return the final answer and terminate. |

Local actions are evidence gated: `crop` and `ocr` may only reference images that have already appeared in the agent context. This prevents unsupported tool calls and keeps trajectories grounded in observed document evidence.

The main implementation is split across:

- `dfar_agent/generation.py`: multi-turn generation, action parsing, tool execution, observation construction, and termination;
- `verl/verl/workers/reward_manager/rm.py`: decomposed rewards and curriculum scheduling;
- `verl/verl/trainer/main_ppo_dfar.py`: DFAR-specific GRPO training entry point;
- `search_engine/`: page embedding, indexing, and file-limited retrieval; and
- `eval/eval_agent_full.py`: multi-turn prediction export, exact-match diagnostics, and retrieval/tool statistics.

The paper figures used to describe the method are available as PDF assets:

- [Framework](assets/framework.pdf)
- [Motivating example](assets/example.pdf)
- [Introduction figure](assets/intro.pdf)

## Repository Structure

```text
DFAR/
|-- assets/                         # Paper figures
|-- data/                           # Unified JSON and converted Parquet files
|-- dfar_agent/
|   |-- generation.py              # Multi-turn DFAR rollout manager
|   `-- tensor_helper.py            # Tensor and padding utilities
|-- eval/
|   `-- eval_agent_full.py          # End-to-end agent evaluation
|-- examples/
|   |-- train_grpo_qwen3_vl_8b.sh  # GRPO training launcher
|   `-- eval_agent.sh               # Evaluation launcher
|-- scripts/
|   |-- hf_dataset_convert.py       # Unified JSON to Parquet conversion
|   `-- top5imgs.py                 # Initial top-K page retrieval
|-- search_engine/
|   |-- ingestion_jina.py           # Jina page-embedding ingestion
|   |-- search_slidevqa.py          # File-limited search implementation
|   `-- search_slidevqa_api.py       # FastAPI retrieval service
|-- tests/                          # Multimodal integration tests
|-- verl/                           # Customized verl training framework
|-- requirements.txt
|-- LICENSE
`-- README.md
```

## Installation

### Requirements

The reported experiments use:

- Linux;
- Python 3.10;
- CUDA-capable NVIDIA GPUs;
- eight NVIDIA A800 GPUs for the full training configuration;
- PyTorch, Ray, vLLM, Transformers, and verl; and
- sufficient CPU memory to host the reward model when `LOCAL_RM_DEVICE=cpu`.

The repository contains a frozen `requirements.txt` from the experiment environment. CUDA, PyTorch, FlashAttention, vLLM, and Apex compatibility is hardware dependent, so a clean CUDA environment is recommended.

### Create the Environment

Run all commands from the repository root unless noted otherwise.

```bash
conda create -n dfar python=3.10 -y
conda activate dfar

python -m pip install --upgrade pip setuptools wheel
pip install -r requirements.txt
pip install -e ./verl
```

If the full frozen environment cannot be installed directly, install the customized verl package with its vLLM dependencies first, then install the remaining packages required by the retriever and evaluation code:

```bash
pip install -e "./verl[vllm]"
pip install datasets transformers accelerate fastapi uvicorn \
  llama-index pillow numpy pandas pyarrow pytest
```

Install `flash-attn` only after PyTorch and the CUDA toolchain are correctly configured:

```bash
pip install flash-attn --no-build-isolation
```

Verify the basic imports:

```bash
python -c "import torch, ray, transformers, vllm; print(torch.cuda.is_available())"
```

## Model Preparation

Place the required models under `models/` or update the paths in the launchers.

```text
models/
|-- Qwen3-VL-8B-Thinking/
|-- Skywork-Reward-V2-Llama-3.2-3B/
`-- jina-embeddings-v4/
```

The experiments use the following model families:

| Component | Model |
|---|---|
| Policy backbone | `Qwen/Qwen3-VL-8B-Thinking` |
| Training-only answer reward model | `Skywork/Skywork-Reward-V2-Llama-3.2-3B` |
| Page/query retriever | `jinaai/jina-embeddings-v4` |

Example downloads with the Hugging Face CLI:

```bash
huggingface-cli download Qwen/Qwen3-VL-8B-Thinking \
  --local-dir models/Qwen3-VL-8B-Thinking

huggingface-cli download Skywork/Skywork-Reward-V2-Llama-3.2-3B \
  --local-dir models/Skywork-Reward-V2-Llama-3.2-3B

huggingface-cli download jinaai/jina-embeddings-v4 \
  --local-dir models/jina-embeddings-v4
```

Jina Embeddings v4 requires `trust_remote_code=True`, which is already enabled in the preprocessing and ingestion scripts.

## Dataset Preparation

### Download the Benchmarks

Download each benchmark from its official source and comply with its license:

- SlideVQA: NTT Software Evaluation License, for non-commercial academic research and evaluation;
- ViDoSeek: Apache License 2.0; and
- MMLongBench-Doc: Apache License 2.0.

DFAR trains only on the SlideVQA training split. For each source sample, twelve stochastic candidates are generated and samples for which all candidates are correct are removed. The resulting filtered training file contains approximately 6.9K samples. ViDoSeek and MMLongBench-Doc are used only as unseen evaluation benchmarks.

### Unified JSON Format

Convert every benchmark to a JSON object with an `examples` list. Each example must contain:

```json
{
  "uid": "17",
  "query": "What is the title of the presentation?",
  "reference_answer": "AT THE SPEED OF IDEAS",
  "meta_info": {
    "file_name": "example_document.pdf",
    "reference_page": [1],
    "query_type": "single_hop",
    "source_type": "single_span"
  }
}
```

Use the following directory layout:

```text
Dataset/
|-- slidevqa_pdf_document/
|   |-- slidevqa.json
|   `-- img/
|-- vidoseek_pdf_document/
|   |-- vidoseek.json
|   `-- img/
`-- mmlongbench_pdf_document/
    |-- mmlongbench.json
    `-- img/
```

Page images must be named with a document stem and one-based page number:

```text
DOCUMENT_1.jpg
DOCUMENT_2.jpg
...
```

The document stem must match `meta_info.file_name` after removing the `.pdf` extension.

### Compute Initial Top-K Pages

`scripts/top5imgs.py` encodes questions and page images with Jina Embeddings v4, ranks pages by cosine similarity, and stores the selected page names in `top5_images`.

Process all three datasets:

```bash
python scripts/top5imgs.py \
  --datasets_root Dataset \
  --datasets slidevqa_pdf_document,vidoseek_pdf_document,mmlongbench_pdf_document \
  --model_path models/jina-embeddings-v4 \
  --device cuda:0 \
  --top_k 5 \
  --image_batch_size 1 \
  --text_batch_size 32 \
  --max_image_side 1024
```

Process a single dataset:

```bash
python scripts/top5imgs.py \
  --json_path Dataset/slidevqa_pdf_document/slidevqa.json \
  --img_dir Dataset/slidevqa_pdf_document/img \
  --model_path models/jina-embeddings-v4 \
  --device cuda:0 \
  --top_k 5
```

### Convert JSON to Parquet

Copy or link the unified evaluation JSON files into `data/`. Keep the SlideVQA training split under a distinct filename so it cannot be confused with the 2,020-query evaluation set:

```bash
cp Dataset/slidevqa_pdf_document/slidevqa.json data/slidevqa_refined.json
cp Dataset/slidevqa_pdf_document/slidevqa_train.json data/slidevqa_train.json
cp Dataset/vidoseek_pdf_document/vidoseek.json data/vidoseek.json
cp Dataset/mmlongbench_pdf_document/mmlongbench.json data/MMLongDoc.json
```

Convert the evaluation datasets with the public conversion function. The SlideVQA training split must be filtered first as described below; the 2,020-query evaluation file in this repository is not the approximately 6.9K-example training set.

```bash
python - <<'PY'
from scripts.hf_dataset_convert import USER_PROMPT, convert_dataset

jobs = [
    ("data/vidoseek.json", "vidoseek", "vidoseek"),
    ("data/MMLongDoc.json", "mmlongdoc", "mmlongdoc"),
]

for source_file, source_name, output_name in jobs:
    convert_dataset(
        USER_PROMPT,
        [source_file],
        [source_name],
        output_name,
    )
PY
```

Generate twelve stochastic candidate judgments for every example in the SlideVQA training split, then remove only examples whose twelve candidates are all correct:

```bash
python scripts/filter_slidevqa_training.py \
  --source Dataset/slidevqa_pdf_document/slidevqa_train.json \
  --candidate_judgments outputs/slidevqa_train_candidates.jsonl \
  --output data/slidevqa_filtered.json

python scripts/hf_dataset_convert.py \
  --input data/slidevqa_filtered.json \
  --source slidevqa \
  --output data/slidevqa_filtered.parquet
```

The candidate file format and filtering guarantees are documented by `python scripts/filter_slidevqa_training.py --help`. The script requires exactly twelve judgments per source example and never manufactures examples to reach the approximately 6.9K count.

The resulting files are:

```text
data/slidevqa_filtered.parquet
data/vidoseek.parquet
data/mmlongdoc.parquet
```

Each Parquet row contains the prompt, reward-model ground truth, document metadata, reference pages, reasoning type, and evidence-content type used by training or evaluation.

## Retriever Index and Search Service

DFAR uses a file-limited search service: each query searches only pages belonging to its associated document.

### Prepare the Corpus

Create a corpus directory for each benchmark:

```text
search_engine/
|-- corpus_slidevqa/
|   `-- img/
|-- corpus_vidoseek/
|   `-- img/
`-- corpus_mmlongdoc/
    `-- img/
```

Copy or link the corresponding page images into each `img/` directory.

### Build Jina Page Embeddings

Set the following values near the bottom of `search_engine/ingestion_jina.py`:

```python
dataset_dir = "./search_engine/corpus_slidevqa"
model_path = "./models/jina-embeddings-v4"
device = "cuda:0"
workers = 5
```

Then build the index:

```bash
python search_engine/ingestion_jina.py
```

The script creates one `.node` file per page under:

```text
search_engine/corpus_slidevqa/jina_ingestion/
```

Repeat the command after changing `dataset_dir` for ViDoSeek and MMLongBench-Doc.

### Start the Search API

Set the corpus, model, device, and port in `search_engine/search_slidevqa_api.py`:

```python
dataset_dir = "./search_engine/corpus_slidevqa"
model_path = "./models/jina-embeddings-v4"
```

The training launcher currently expects port `8005`, while the evaluation launcher defaults to port `8001`. Either launch separate services or make `search_url`/`SEARCH_URL` consistent.

```bash
python search_engine/search_slidevqa_api.py
```

Verify the service:

```bash
curl http://127.0.0.1:8005/health
```

## Training

### Configure Repository-Relative Paths

The launchers were preserved from the experiment environment and contain several `DFAR/...` path prefixes. Because the launcher changes its working directory to the repository root, update these paths before running a fresh clone:

```text
DFAR/models/...  -> models/...
DFAR/data/...    -> data/...
```

In `examples/train_grpo_qwen3_vl_8b.sh`, verify at least:

```bash
model_path=models/Qwen3-VL-8B-Thinking
LOCAL_RM_PATH=models/Skywork-Reward-V2-Llama-3.2-3B
TOOLS_EMBED_MODEL_PATH=models/jina-embeddings-v4
search_url=http://0.0.0.0:8005/search_limited
```

The launcher automatically adds both the repository and `verl/` to `PYTHONPATH`.

### Paper Configuration

The paper configuration uses:

| Parameter | Value |
|---|---:|
| Policy model | Qwen3-VL-8B-Thinking |
| Training data | Approximately 6.9K filtered SlideVQA training samples |
| GPUs | 8 x NVIDIA A800 |
| Global batch size | 8 |
| GRPO trajectories per question | 5 |
| Maximum turns | 12 |
| Tensor parallel size | 8 |
| Temperature | 0.7 |
| Top-p | 0.9 |
| Actor learning rate | `1e-6` |
| KL loss coefficient | 0.01 |
| Initial retrieval pages | 5 |
| Curriculum transitions | `tau_1=0.25`, `tau_2=0.80` |
| Curriculum sharpness | 12.0 |
| Search/crop/OCR costs | 3.0 / 1.0 / 2.0 |

The launcher stores curriculum vectors in the internal order:

```text
(answer, format, perception, retrieval)
```

The following internal vectors exactly correspond to the paper's reported profiles in the order `(format, perception, answer, retrieval)`:

```bash
W_0='[0.50,0.20,0.20,0.10]'
W_1='[0.60,0.10,0.20,0.10]'
W_2='[0.70,0.10,0.15,0.05]'
```

### Launch Training

Start the retrieval service first, then run:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
FIRST_TURN_TOP_K=5 \
CURRICULUM_ENABLED=true \
W_0='[0.50,0.20,0.20,0.10]' \
W_1='[0.60,0.10,0.20,0.10]' \
W_2='[0.70,0.10,0.15,0.05]' \
TAU_1=0.25 \
TAU_2=0.80 \
CURRICULUM_K=12.0 \
TOOLS_W_S=3.0 \
TOOLS_W_C=1.0 \
TOOLS_W_O=2.0 \
TOOLS_BUDGET=12 \
TOOLS_EMBED_ENABLED=true \
OPTIMIZER_OFFLOAD=True \
GPU_MEMORY_UTILIZATION=0.45 \
bash examples/train_grpo_qwen3_vl_8b.sh trainer.total_epochs=2
```

The launcher defaults to the two-epoch paper configuration.

Checkpoints are saved under:

```text
checkpoints/dfar/<experiment_name>/global_step_*/
```

The launcher detects the latest checkpoint in the experiment directory and resumes automatically. Set `GLOBAL_STEP` to request a specific step when the directory exists.

## Evaluation

### Configure Paths

Update the same `DFAR/...` prefixes in `examples/eval_agent.sh`. If fewer than eight GPUs are used, also remove or edit the second unconditional line:

```bash
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
```

This line otherwise overrides the earlier configurable GPU setting.

### Evaluate a Trained Checkpoint

The evaluator automatically attempts to merge a sharded verl checkpoint into Hugging Face format when `CHECKPOINT_DIR` is specified.

Example for ViDoSeek:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
MODEL_PATH=models/Qwen3-VL-8B-Thinking \
BASE_MODEL_PATH=models/Qwen3-VL-8B-Thinking \
CHECKPOINT_DIR=checkpoints/dfar/<experiment_name> \
EVAL_DATA=data/vidoseek.parquet \
OUTPUT_DIR=outputs/vidoseek \
SEARCH_URL=http://0.0.0.0:8001/search_limited \
MAX_TURNS=12 \
FIRST_TURN_TOP_K=5 \
BATCH_SIZE=16 \
N_AGENT=1 \
TEMPERATURE=0.7 \
TOP_P=0.9 \
MAX_MODEL_LEN=40448 \
GPU_MEMORY_UTILIZATION=0.5 \
bash examples/eval_agent.sh
```

Switch datasets by changing `EVAL_DATA`, the search corpus/service, and `OUTPUT_DIR`:

```bash
# SlideVQA
EVAL_DATA=data/slidevqa.parquet OUTPUT_DIR=outputs/slidevqa \
  bash examples/eval_agent.sh

# MMLongBench-Doc
EVAL_DATA=data/mmlongdoc.parquet OUTPUT_DIR=outputs/mmlongdoc \
  bash examples/eval_agent.sh
```

For a small diagnostic run:

```bash
MAX_SAMPLES=32 OUTPUT_DIR=outputs/debug bash examples/eval_agent.sh
```

### Evaluate the Base Model

Leave `CHECKPOINT_DIR` empty:

```bash
MODEL_PATH=models/Qwen3-VL-8B-Thinking \
EVAL_DATA=data/vidoseek.parquet \
OUTPUT_DIR=outputs/vidoseek_base \
bash examples/eval_agent.sh
```

### API-Based Generation

`eval/eval_agent_full.py` also supports an OpenAI-compatible generation endpoint through:

```bash
USE_API=true \
API_BASE_URL=http://127.0.0.1:8000/v1 \
API_KEY=EMPTY \
API_MODEL=<served-model-name> \
bash examples/eval_agent.sh
```

## Ablation Studies

All ablations should retain the backbone, data split, optimizer, rollout sampling, and hardware configuration of the full model unless explicitly stated otherwise.

### Fixed Reward / Without Curriculum

```bash
CURRICULUM_ENABLED=false \
bash examples/train_grpo_qwen3_vl_8b.sh trainer.total_epochs=2
```

### Without the Efficiency Term

Setting all action costs to zero makes the efficiency multiplier equal to one:

```bash
TOOLS_W_S=0 \
TOOLS_W_C=0 \
TOOLS_W_O=0 \
bash examples/train_grpo_qwen3_vl_8b.sh trainer.total_epochs=2
```

### Without the Evidence-Use Relevance Term

The current reward manager computes evidence relevance and interaction efficiency jointly. This ablation is therefore a one-line code change rather than a launcher flag.

In `verl/verl/workers/reward_manager/rm.py`, set `rel = 0.0` immediately before `tools_score` is computed in `RMManager._compute_tools_score`. Keep the efficiency multiplier unchanged.

### Initial Retrieval Scale

Train separate runs with different first-turn evidence-pool sizes:

```bash
for K in 1 3 5 7; do
  FIRST_TURN_TOP_K=$K \
  bash examples/train_grpo_qwen3_vl_8b.sh trainer.total_epochs=2
done
```

Evaluate each checkpoint with the corresponding value and a distinct output directory:

```bash
FIRST_TURN_TOP_K=3 \
OUTPUT_DIR=outputs/vidoseek_k3 \
bash examples/eval_agent.sh
```

Later search actions still return top-1 evidence, so this experiment isolates the size of the initial evidence pool.

## Outputs and Metrics

Each evaluation directory contains:

```text
outputs/<run>/
|-- eval_config.json       # Resolved evaluation arguments
|-- results.json           # Per-example answers and trajectories
|-- metrics.json           # Aggregate QA, retrieval, and tool metrics
`-- sample_details.json    # Optional detailed sample diagnostics
```

`results.json` includes fields such as:

- question and reference answer;
- generated answer and truncated full response;
- normalized exact match;
- reference and retrieved pages;
- source/evidence and reasoning types; and
- per-example action statistics.

`metrics.json` includes diagnostic metrics:

- total samples and normalized exact match;
- performance by query or source type when available;
- golden-page retrieval hit rate; and
- aggregate search, crop, OCR, invalid-action, and tool-use statistics.

Skywork Reward V2 is not loaded by the evaluation script and is not used to compute reported metrics. The script exports predictions and normalized exact match as a transparent diagnostic; it does not reproduce the paper's semantic-judge QA accuracy by itself. Apply the same benchmark evaluation protocol to `results.json`, then compute Overall with dataset-size weighting, to reproduce the reported scores.

## Tests

Run the lightweight JSON action-parser tests:

```bash
pytest -q dfar_agent/tests/test_json_parsing.py \
  dfar_agent/tests/test_json_parsing_property.py
```

Run the multimodal integration tests after installing the full training environment:

```bash
PYTHONPATH="$PWD/verl:$PWD" pytest -q tests dfar_agent/tests
```

Some integration tests instantiate or mock customized verl components and therefore require the repository root and `verl/` on `PYTHONPATH`.

## Reproduction Notes

Please check the following before launching a full experiment:

1. **Path normalization.** Replace experiment-machine `DFAR/...` prefixes with paths valid from your repository root.
2. **Retriever port.** Training currently uses port `8005`; evaluation defaults to `8001`. The running API and launcher URL must match.
3. **Curriculum transition.** The paper configuration uses `TAU_2=0.80`.
4. **Training epochs.** The paper configuration uses two epochs.
5. **Reward-vector order.** Launcher vectors use `(answer, format, perception, retrieval)`, not the order used in the manuscript table.
6. **GPU selection in evaluation.** Remove the unconditional eight-GPU export in `examples/eval_agent.sh` when evaluating on a different GPU set.
7. **Dataset isolation.** Use only SlideVQA training data for policy optimization; do not train on ViDoSeek or MMLongBench-Doc when reproducing cross-benchmark transfer.
8. **Raw data licenses.** Do not redistribute third-party raw documents unless their licenses explicitly permit it.

## Troubleshooting

### `ModuleNotFoundError: No module named 'verl'`

```bash
export PYTHONPATH="$PWD/verl:$PWD:$PYTHONPATH"
pip install -e ./verl
```

### The Retriever Returns No Pages

Check that:

- page filenames follow `DOCUMENT_PAGE.jpg`;
- the document stem matches the PDF name stored in the Parquet metadata;
- the correct corpus directory is loaded by the API; and
- the corresponding `.node` files exist in `jina_ingestion/`.

### CUDA Out of Memory

Reduce one or more of:

```bash
GPU_MEMORY_UTILIZATION=0.35
BATCH_SIZE=4
N_AGENT=1
```

For training, keep optimizer offload enabled:

```bash
OPTIMIZER_OFFLOAD=True
```

You may also place the training reward model and relevance embedder on CPU:

```bash
LOCAL_RM_DEVICE=cpu
TOOLS_EMBED_DEVICE=cpu
```

### Evaluation Cannot Find a Checkpoint

`CHECKPOINT_DIR` should point to the experiment directory containing `global_step_*` subdirectories. The evaluation launcher selects the latest step unless `CHECKPOINT_STEP` is specified.

### Jina Model Loading Fails

Confirm that:

- the complete model repository is present under `models/jina-embeddings-v4`;
- `trust_remote_code=True` is allowed;
- the installed Transformers version is compatible with the model code; and
- the selected CUDA device exists.

## License

The DFAR-specific code is released under the [MIT License](LICENSE). The vendored `verl/` framework retains its original Apache License 2.0 notices and license terms. Third-party models and datasets remain subject to their own licenses.

## Acknowledgements

This repository builds on several open-source projects and models, including:

- [verl](https://github.com/volcengine/verl) for distributed reinforcement learning;
- [vLLM](https://github.com/vllm-project/vllm) for rollout and inference;
- [Qwen3-VL](https://github.com/QwenLM/Qwen3-VL) for the vision-language backbone;
- [Jina Embeddings v4](https://huggingface.co/jinaai/jina-embeddings-v4) for multimodal page retrieval; and
- [Skywork Reward V2](https://huggingface.co/Skywork/Skywork-Reward-V2-Llama-3.2-3B) for semantic answer scoring.

We thank the authors and maintainers of these resources for making their work available to the research community.

## Citation

The final paper citation will be added after publication. For the anonymous code supplement, please refer to the submission as:

...
