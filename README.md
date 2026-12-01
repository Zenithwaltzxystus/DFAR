<p align="center">
  <img src="assets/hero.svg" alt="DFAR — demonstration-free agentic reinforcement learning for visually-rich document question answering" width="100%">
</p>

<h1 align="center">DFAR</h1>
<h3 align="center">Demonstration-Free Agentic Reinforcement Learning<br>with Curriculum Reward for Visually-Rich Document Question Answering</h3>

<p align="center">
  <a href="#demo"><b>Demo</b></a> &nbsp;·&nbsp;
  <a href="#overview"><b>Overview</b></a> &nbsp;·&nbsp;
  <a href="#main-results"><b>Results</b></a> &nbsp;·&nbsp;
  <a href="docs/REPRODUCTION.md"><b>Implementation Guide</b></a> &nbsp;·&nbsp;
  <a href="LICENSE"><b>MIT License</b></a>
</p>

**DFAR learns how to acquire document evidence before answering.** A single vision-language policy coordinates page retrieval, region cropping, OCR, and answer generation through reinforcement learning, without expert tool-use trajectories or task-specific action-level SFT.

## Demo

**One question, four evidence-seeking actions.** The paper’s motivating example asks which of two reasons receives a lower percentage. DFAR retrieves the chart, inspects the relevant region, reads **32%** and **29%**, and answers using that evidence.

<p align="center">
  <img src="assets/demo/walkthrough.gif" alt="Illustrative DFAR walkthrough: search for the chart, crop its relevant region, OCR the percentages, and answer Take too long to get results because 29% is lower than 32%." width="100%">
</p>

<p align="center"><sub>Illustrative replay of the paper’s example, not a recording of live model inference.</sub></p>

| 01 · Search | 02 · Crop | 03 · OCR | 04 · Answer |
| :--- | :--- | :--- | :--- |
| Retrieve the relevant page. | Inspect a region on exposed evidence. | Read the exact labels and values. | Return an evidence-grounded answer. |

<details>
<summary><b>Explore the example interactively or view the original paper figure</b></summary>

The [interactive walkthrough](docs/demo/index.html) runs locally without dependencies or a model. Open the file directly in a browser, or serve the repository:

```bash
python3 -m http.server 8000 --bind 127.0.0.1
# Open http://127.0.0.1:8000/docs/demo/
```

Use the four step buttons, **Play/Pause**, or the arrow keys to explore the trace. A [static preview](assets/demo/preview.png) is also available.

<p align="center">
  <a href="assets/example.pdf"><img src="assets/example.png" alt="The original paper example: a coarse-to-fine evidence chain with search, crop, OCR, and answer actions." width="100%"></a>
</p>

</details>

## Overview

<p align="center">
  <a href="assets/framework.pdf"><img src="assets/framework.png" alt="DFAR framework: a single policy interacts with search, crop and OCR tools, collects trajectories, receives decomposed rewards, and learns with a stage-wise reward curriculum." width="100%"></a>
</p>

<p align="center"><sub>The main method figure from the paper. Click to open the vector PDF.</sub></p>

<table>
<tr>
<td width="33%" valign="top">
<b>01 · Evidence-gated interaction</b><br><br>
Local tools act only on evidence already exposed to the policy. Search acquires pages; crop and OCR acquire finer evidence; answer ends the interaction.
</td>
<td width="33%" valign="top">
<b>02 · Decomposed trajectory rewards</b><br><br>
Format validity, page retrieval, answer-relevant perception, and final correctness provide learning signals. Action costs discourage redundant tool use.
</td>
<td width="33%" valign="top">
<b>03 · A dependency-aware curriculum</b><br><br>
Smoothly changing reward profiles guide GRPO from executable interaction toward evidence acquisition and accurate answers—without expert action traces.
</td>
</tr>
</table>

The initial evidence pool contains **top-5 pages**; subsequent searches return **top-1**. A trajectory has at most **12 decisions**, drawn from `search`, `crop`, `ocr`, and `answer`. Training uses question–answer and page-relevance annotations, rather than reference action sequences.

<details>
<summary><b>The structured action interface</b></summary>

Each decision is a single JSON object:

```json
{
  "think": "Inspect the relevant chart region.",
  "action": "crop",
  "arguments": {
    "image_id": "image_02",
    "region": [0.05, 0.30, 0.95, 0.78]
  },
  "answer": null
}
```

Regions use normalized coordinates `[x1, y1, x2, y2]`. Local actions must reference an exposed image. A valid `answer` action supplies the final answer and terminates the trajectory.

</details>

## Main Results

Selected comparisons from the manuscript’s main results table. Values are **QA accuracy (%)**; higher is better.

| Method | Size | ViDoSeek | SlideVQA | MMLongBench |
| :--- | :---: | ---: | ---: | ---: |
| Qwen3-VL | 8B | 51.13 | 44.89 | 27.22 |
| Q-RAG | 8B | 63.66 | 62.84 | 27.81 |
| Pixel-Reasoner | 7B | 67.34 | 65.10 | 27.63 |
| AgenticOCR | 8B | 67.89 | 63.61 | 30.32 |
| **DFAR (Ours)** | **8B** | **71.45** | **65.89** | **32.17** |

<sub>These are manuscript-reported results, not scores generated by the illustrative demo. The implementation guide distinguishes semantic QA accuracy from normalized exact-match diagnostics.</sub>

## Code at a Glance

| Component | Implementation |
| :--- | :--- |
| Multi-turn agent and evidence-gated tools | [`dfar_agent/generation.py`](dfar_agent/generation.py) |
| Trajectory rewards and curriculum | [`verl/verl/workers/reward_manager/rm.py`](verl/verl/workers/reward_manager/rm.py) |
| GRPO training entry point | [`verl/verl/trainer/main_ppo_dfar.py`](verl/verl/trainer/main_ppo_dfar.py) |
| Page embedding and document-scoped retrieval | [`search_engine/`](search_engine/) |
| Agent evaluation and trajectory export | [`eval/eval_agent_full.py`](eval/eval_agent_full.py) |

For installation, preprocessing, retrieval services, training, evaluation, and ablations, see the **[implementation guide](docs/REPRODUCTION.md)**.

## Acknowledgements

DFAR builds on [verl](https://github.com/volcengine/verl), [vLLM](https://github.com/vllm-project/vllm), [Qwen3-VL](https://github.com/QwenLM/Qwen3-VL), [Jina Embeddings v4](https://huggingface.co/jinaai/jina-embeddings-v4), and [Skywork Reward V2](https://huggingface.co/Skywork/Skywork-Reward-V2-Llama-3.2-3B). We thank the authors of [SlideVQA](https://huggingface.co/datasets/NTT-hil-insight/SlideVQA), [ViDoSeek](https://huggingface.co/datasets/autumncc/ViDoSeek), and [MMLongBench-Doc](https://huggingface.co/datasets/yubo2333/MMLongBench-Doc) for their benchmarks.

## License

DFAR-specific code is available under the [MIT License](LICENSE). The vendored [verl](verl/LICENSE) framework retains its Apache-2.0 license. Third-party resources retain their respective licenses.
