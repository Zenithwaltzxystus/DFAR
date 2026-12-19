<h1 align="center">DFAR</h1>
<h3 align="center">Demonstration-Free Agentic Reinforcement Learning with Curriculum Reward<br>for Visually-Rich Document Question Answering</h3>

<p align="center">
  <a href="#citation"><img src="https://img.shields.io/badge/AAAI-2027-334155" alt="AAAI 2027"></a>
  <a href="https://huggingface.co/Qwen/Qwen3-VL-8B-Thinking"><img src="https://img.shields.io/badge/Qwen3--VL-8B-7357C8" alt="Qwen3-VL 8B"></a>
  <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/Python-3.10-3776AB" alt="Python 3.10"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-2E8555" alt="MIT License"></a>
</p>

<p align="center">
  <a href="#overview">Overview</a> · <a href="#example">Example</a> ·
  <a href="#results">Results</a> · <a href="#quick-start">Quick Start</a> ·
  <a href="#reproduction">Reproduction</a> ·
  <a href="#citation">Citation</a> · <a href="README.zh-CN.md">简体中文</a>
</p>

## Overview

**DFAR** trains a vision-language model to answer questions about visually rich documents without expert demonstrations. Given a question and a handful of pages, the model learns when to search the document, crop a figure, read text with OCR, or answer.

[![DFAR framework showing a document agent, tool interactions, sampled trajectories and the reward curriculum](assets/framework.png)](assets/framework.pdf)

**How DFAR learns.** GRPO compares multiple attempts at the same question. The reward accounts for valid actions, relevant pages, useful local evidence, interaction cost, and answer quality. [View the full framework (PDF)](assets/framework.pdf).

### Highlights

- **Evidence-gated actions.** The model can crop or read only images it has already seen. A new search stays within the source document.
- **Curriculum reward.** Two smooth transitions raise the answer weight from 0.50 to 0.70 as training progresses. Early updates give more weight to executable actions and evidence acquisition.
- **Transfer across documents.** Training uses about 6,900 filtered SlideVQA examples. ViDoSeek and MMLongBench-Doc are held out for evaluation.

## Example

**Which reason has the lower percentage?** The answer depends on two small labels in a chart. DFAR retrieves the page, crops the relevant rows, and uses OCR to compare “Are too complex, complicated” (**32%**) with “Take too long to get results” (**29%**).

[![Example from the paper showing the retrieved page, the cropped chart, the two OCR readings and the answer](assets/example.png)](assets/example.pdf)

**Answer** · Take too long to get results (29%). [Open the example (PDF)](assets/example.pdf) · [Compare evidence acquisition strategies (PDF)](assets/intro.pdf)

## Results

Selected results from the AAAI 2027 paper. Each benchmark column reports semantic QA accuracy (%). **Overall** is the reported score from the merged evaluation run.

| Method | ViDoSeek | SlideVQA | MMLongBench-Doc | Overall |
| :--- | ---: | ---: | ---: | ---: |
| Qwen3-VL-8B | 51.13 | 44.89 | 27.22 | 46.08 |
| MMSearch-R1 | 67.51 | 62.31 | 29.92 | 58.25 |
| Pixel-Reasoner | 67.34 | 65.10 | 27.63 | 59.08 |
| AgenticOCR | 67.89 | 63.61 | 30.32 | 60.63 |
| **DFAR** | **71.45** | **65.89** | **32.17** | **62.80** |

DFAR improves overall accuracy by **16.72 points** over Qwen3-VL-8B and **2.17 points** over AgenticOCR. The benefit of local tools depends on training. Adding crop and OCR to a search-only policy improves accuracy by **0.58 points** with fixed rewards and **4.59 points** with the curriculum.

The public evaluator exports predictions and normalized exact match. The paper uses a separate semantic scoring step for the table above.

## Quick Start

```bash
git clone https://github.com/Zenithwaltzxystus/DFAR.git
cd DFAR
```

The repository includes the training and evaluation code and SlideVQA evaluation annotations. Obtain model weights, document pages, and training data separately. See [Reproduction](#reproduction) for setup and launch instructions.

| Task | Entry points |
| :--- | :--- |
| Prepare data | [Filter training examples](scripts/filter_slidevqa_training.py) · [Convert to Parquet](scripts/hf_dataset_convert.py) |
| Retrieve pages | [Build the index](search_engine/ingestion_jina.py) · [Start the search service](search_engine/search_slidevqa_api.py) |
| Train DFAR | [GRPO launcher](examples/train_grpo_qwen3_vl_8b.sh) · [Reward curriculum](verl/verl/workers/reward_manager/rm.py) |
| Evaluate a policy | [Evaluation script](eval/eval_agent_full.py) · [Agent and tools](dfar_agent/generation.py) |

## Repository Layout

```text
assets/          Paper figures and PNG previews
data/            SlideVQA evaluation records
dfar_agent/      Multi-turn rollout, action parsing and tool execution
eval/            Prediction export and evaluation diagnostics
examples/        Training and evaluation launchers
scripts/         Data filtering, retrieval and conversion
search_engine/   Page indexing and document-scoped search
tests/           Multimodal integration tests
verl/            Customized reinforcement learning backend
```

## Reproduction

<details>
<summary><strong>Environment and model weights</strong></summary>

### Installation

#### Requirements

The reported experiments use:

- Linux;
- Python 3.10;
- CUDA-capable NVIDIA GPUs;
- eight NVIDIA A800 GPUs for the full training configuration;
- PyTorch, Ray, vLLM, Transformers, and verl; and
- sufficient CPU memory to host the reward model when `LOCAL_RM_DEVICE=cpu`.

The repository contains a frozen `requirements.txt` from the experiment environment. CUDA, PyTorch, FlashAttention, vLLM, and Apex compatibility is hardware dependent, so a clean CUDA environment is recommended.

#### Create the Environment

Run all commands from the repository root unless noted otherwise.

```bash
conda create -n dfar python=3.10 -y
conda activate dfar

python -m pip install --upgrade pip setuptools wheel
pip install -e "./verl[vllm]"
pip install datasets transformers accelerate fastapi uvicorn \
  llama-index pillow numpy pandas pyarrow pytest
```

Use [requirements.txt](requirements.txt) as a version reference for the remaining dependencies. Choose CUDA-compatible builds of PyTorch and vLLM and keep the bundled version of verl.

Install `flash-attn` only after PyTorch and the CUDA toolchain are correctly configured:

```bash
pip install flash-attn --no-build-isolation
```

Verify the basic imports:

```bash
python -c "import torch, ray, transformers, vllm; print(torch.cuda.is_available())"
```

### Model Preparation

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

</details>

<details>
<summary><strong>Datasets and document preparation</strong></summary>

### Dataset Preparation

#### Download the Benchmarks

Download each benchmark from its official source and comply with its license:

- [SlideVQA](https://huggingface.co/datasets/NTT-hil-insight/SlideVQA) — NTT Software Evaluation License, for non-commercial academic research and evaluation;
- [ViDoSeek](https://huggingface.co/datasets/autumncc/ViDoSeek) — Apache License 2.0; and
- [MMLongBench-Doc](https://huggingface.co/datasets/yubo2333/MMLongBench-Doc) — Apache License 2.0.

DFAR trains only on the SlideVQA training split. For each source sample, twelve stochastic candidates are generated and samples for which all candidates are correct are removed. The resulting filtered training file contains approximately 6.9K samples. ViDoSeek and MMLongBench-Doc are used only as unseen evaluation benchmarks.

#### Unified JSON Format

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

#### Compute Initial Top-K Pages (optional)

`scripts/top5imgs.py` encodes questions and page images with Jina Embeddings v4, ranks pages by cosine similarity, and stores the selected page names in `top5_images`. This step edits the input JSON in place. Work on a copy.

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

#### Convert JSON to Parquet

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

</details>

<details>
<summary><strong>Page index, retrieval and OCR</strong></summary>

### Retriever Index and Search Service

DFAR uses a file-limited search service: each query searches only pages belonging to its associated document.

#### Prepare the Corpus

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

#### Build Jina Page Embeddings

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

#### Start the Search API

Set the corpus, model, device, and port in `search_engine/search_slidevqa_api.py`:

```python
dataset_dir = "./search_engine/corpus_slidevqa"
model_path = "./models/jina-embeddings-v4"
```

The training launcher uses port `8005` and the evaluation launcher defaults to `8001`. Point both to the running service. When changing corpora, update the image path in the search API as well as the index directory.

```bash
python search_engine/search_slidevqa_api.py
```

Verify the service:

```bash
curl http://127.0.0.1:8005/health
```

For OCR actions, configure a PaddleOCR layout parsing service at `http://127.0.0.1:8080/layout-parsing` or change the endpoint in [GenerationConfig](dfar_agent/generation.py).

</details>

<details>
<summary><strong>Training and paper configuration</strong></summary>

### Training

#### Configure Repository-Relative Paths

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
search_url=http://127.0.0.1:8005/search_limited
```

The launcher automatically adds both the repository and `verl/` to `PYTHONPATH`.

#### Paper Configuration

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

#### Launch Training

Before launching, disable the debugger wait in [the trainer](verl/verl/trainer/main_ppo_dfar.py) for unattended runs. With static batching, set `ppo_mini_batch_size` no higher than `train_batch_size`. Choose a separate experiment name for each run to avoid resuming another configuration. Start the retrieval service, then run the launcher.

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
bash examples/train_grpo_qwen3_vl_8b.sh
```

The launcher defaults to the two-epoch paper configuration.

Checkpoints are saved under:

```text
checkpoints/dfar/<experiment_name>/global_step_*/
```

The launcher detects the latest checkpoint in the experiment directory and resumes automatically. Set `GLOBAL_STEP` to request a specific step when the directory exists.

</details>

<details>
<summary><strong>Evaluation and checkpoints</strong></summary>

### Evaluation

#### Configure Paths

Update the same `DFAR/...` prefixes in `examples/eval_agent.sh`. If fewer than eight GPUs are used, also remove or edit the second unconditional line:

```bash
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
```

This line otherwise overrides the earlier configurable GPU setting.

#### Evaluate a Trained Checkpoint

The evaluator automatically attempts to merge a sharded verl checkpoint into Hugging Face format when `CHECKPOINT_DIR` is specified.

Example for ViDoSeek:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
MODEL_PATH=models/Qwen3-VL-8B-Thinking \
BASE_MODEL_PATH=models/Qwen3-VL-8B-Thinking \
CHECKPOINT_DIR=checkpoints/dfar/your_experiment \
EVAL_DATA=data/vidoseek.parquet \
OUTPUT_DIR=outputs/vidoseek \
SEARCH_URL=http://127.0.0.1:8005/search_limited \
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

#### Evaluate the Base Model

Leave `CHECKPOINT_DIR` empty:

```bash
MODEL_PATH=models/Qwen3-VL-8B-Thinking \
EVAL_DATA=data/vidoseek.parquet \
OUTPUT_DIR=outputs/vidoseek_base \
bash examples/eval_agent.sh
```

#### API-Based Generation

`eval/eval_agent_full.py` also supports an OpenAI-compatible generation endpoint through:

```bash
USE_API=true \
API_BASE_URL=http://127.0.0.1:8000/v1 \
API_KEY=EMPTY \
API_MODEL=your_served_model \
bash examples/eval_agent.sh
```

</details>

<details>
<summary><strong>Ablation studies</strong></summary>

### Ablation Studies

All ablations should retain the backbone, data split, optimizer, rollout sampling, and hardware configuration of the full model unless explicitly stated otherwise.

#### Fixed Reward / Without Curriculum

```bash
CURRICULUM_ENABLED=false \
bash examples/train_grpo_qwen3_vl_8b.sh
```

#### Without the Efficiency Term

Setting all action costs to zero makes the efficiency multiplier equal to one:

```bash
TOOLS_W_S=0 \
TOOLS_W_C=0 \
TOOLS_W_O=0 \
bash examples/train_grpo_qwen3_vl_8b.sh
```

#### Without the Evidence-Use Relevance Term

In [the reward manager](verl/verl/workers/reward_manager/rm.py), `tools_score` multiplies relevance by efficiency. Setting `rel = 1.0` preserves the efficiency multiplier alone. Setting `rel = 0.0` removes the entire product.

#### Initial Retrieval Scale

Train separate runs with different first-turn evidence-pool sizes:

```bash
for K in 1 3 5 7; do
  FIRST_TURN_TOP_K=$K \
  bash examples/train_grpo_qwen3_vl_8b.sh
done
```

Evaluate each checkpoint with the corresponding value and a distinct output directory:

```bash
FIRST_TURN_TOP_K=3 \
OUTPUT_DIR=outputs/vidoseek_k3 \
bash examples/eval_agent.sh
```

Later search actions still return top-1 evidence, so this experiment isolates the size of the initial evidence pool.

</details>

<details>
<summary><strong>Outputs, tests and troubleshooting</strong></summary>

### Outputs and Metrics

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

Skywork Reward V2 scores answers during training. The evaluation script reports normalized exact match as a diagnostic. The [results table](#results) uses a separate semantic scoring step on exported predictions.

### Tests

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

### Reproduction Notes

Please check the following before launching a full experiment:

1. **Path normalization.** Replace experiment-machine `DFAR/...` prefixes with paths valid from your repository root.
2. **Retriever port.** Training currently uses port `8005`; evaluation defaults to `8001`. The running API and launcher URL must match.
3. **Curriculum transition.** The paper configuration uses `TAU_2=0.80`.
4. **Training epochs.** The paper configuration uses two epochs.
5. **Reward-vector order.** Launcher vectors use `(answer, format, perception, retrieval)`, not the order used in the manuscript table.
6. **GPU selection in evaluation.** Remove the unconditional eight-GPU export in `examples/eval_agent.sh` when evaluating on a different GPU set.
7. **Dataset isolation.** Use only SlideVQA training data for policy optimization; do not train on ViDoSeek or MMLongBench-Doc when reproducing cross-benchmark transfer.
8. **Raw data licenses.** Do not redistribute third-party raw documents unless their licenses explicitly permit it.

### Troubleshooting

#### `ModuleNotFoundError: No module named 'verl'`

```bash
export PYTHONPATH="$PWD/verl:$PWD:$PYTHONPATH"
pip install -e ./verl
```

#### The Retriever Returns No Pages

Check that:

- page filenames follow `DOCUMENT_PAGE.jpg`;
- the document stem matches the PDF name stored in the Parquet metadata;
- the correct corpus directory is loaded by the API; and
- the corresponding `.node` files exist in `jina_ingestion/`.

#### CUDA Out of Memory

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

#### Evaluation Cannot Find a Checkpoint

`CHECKPOINT_DIR` should point to the experiment directory containing `global_step_*` subdirectories. The evaluation launcher selects the latest step unless `CHECKPOINT_STEP` is specified.

#### Jina Model Loading Fails

Confirm that:

- the complete model repository is present under `models/jina-embeddings-v4`;
- `trust_remote_code=True` is allowed;
- the installed Transformers version is compatible with the model code; and
- the selected CUDA device exists.

</details>

## Citation

```bibtex
@inproceedings{zhao2027dfar,
  title     = {{DFAR}: Demonstration-Free Agentic Reinforcement Learning with Curriculum Reward for Visually-Rich Document Question Answering},
  author    = {Wenxuan Zhao and Xin Wei and Zhiyu Lin and Rongkang Wang and Hongbo Sun and
               Han Fang and Jinglin Xu and Ye Yuan and Zhongjiang He and Hao Sun},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## Acknowledgements and License

DFAR builds on [verl](https://github.com/verl-project/verl), [vLLM](https://github.com/vllm-project/vllm), [Qwen3-VL](https://github.com/QwenLM/Qwen3-VL), [Jina Embeddings v4](https://huggingface.co/jinaai/jina-embeddings-v4), [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR), and [Skywork Reward V2](https://huggingface.co/Skywork/Skywork-Reward-V2-Llama-3.2-3B).

DFAR code is released under the [MIT License](LICENSE). The included verl framework retains its [Apache 2.0 license](verl/LICENSE). Model weights and datasets remain subject to their respective licenses.
