<h1 align="center">DFAR</h1>
<h3 align="center">Demonstration-Free Agentic Reinforcement Learning with Curriculum Reward<br>for Visually-Rich Document Question Answering</h3>

<p align="center">
  <a href="#引用"><img src="https://img.shields.io/badge/AAAI-2027-334155" alt="AAAI 2027"></a>
  <a href="https://huggingface.co/Qwen/Qwen3-VL-8B-Thinking"><img src="https://img.shields.io/badge/Qwen3--VL-8B-7357C8" alt="Qwen3-VL 8B"></a>
  <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/Python-3.10-3776AB" alt="Python 3.10"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-2E8555" alt="MIT License"></a>
</p>

<p align="center">
  <a href="#方法概览">方法概览</a> · <a href="#案例">案例</a> ·
  <a href="#实验结果">实验结果</a> · <a href="#快速开始">快速开始</a> ·
  <a href="README.md#reproduction">复现指南</a> ·
  <a href="#引用">引用</a> · <a href="README.md">English</a>
</p>

## 方法概览

**DFAR** 让视觉语言模型学会在长文档中自己寻找证据。给定问题和初步检索到的几页文档，模型可以继续搜索、放大局部区域、调用 OCR 读取文字，或直接回答。训练采用强化学习，无需专家演示每一步该调用什么工具。

[![DFAR 框架，包括文档交互、轨迹采样、奖励计算和课程调度](assets/framework.png)](assets/framework.pdf)

**训练方式。** GRPO 比较同一问题下的多条尝试，依据动作是否有效、检索页面是否相关、局部证据是否有用、工具调用成本和回答质量分配奖励。[查看框架原图（PDF）](assets/framework.pdf)

### 方法特点

- **根据已知证据调用工具。** 模型只能对已经看到的图像执行裁剪或 OCR。再次检索时，搜索范围限定在当前文档。
- **随训练进度调整奖励。** 训练前期更重视动作的可执行性和证据获取。通过两次平滑过渡，答案奖励的权重从 0.50 增至 0.70。
- **跨数据集评测。** 策略训练只使用筛选后的约 6,900 条 SlideVQA 训练样本。ViDoSeek 和 MMLongBench-Doc 仅用于评测。

## 案例

**图表中哪项原因占比更低？** 检索定位到图表所在页后，DFAR 裁剪出需要比较的两行，再通过 OCR 读取数值。“过于复杂”占 **32%**，“获得结果耗时过长”占 **29%**，因此模型选择后者。

[![从搜索文档页面、裁剪图表到读取数字并回答问题的实例](assets/example.png)](assets/example.pdf)

[查看案例原图（PDF）](assets/example.pdf) · [对比不同的证据获取方式（PDF）](assets/intro.pdf)

## 实验结果

下表摘自 AAAI 2027 论文。各数据集列给出语义问答准确率（%），**Overall** 为论文报告的合并评测结果。

| 方法 | ViDoSeek | SlideVQA | MMLongBench-Doc | Overall |
| :--- | ---: | ---: | ---: | ---: |
| Qwen3-VL-8B | 51.13 | 44.89 | 27.22 | 46.08 |
| MMSearch-R1 | 67.51 | 62.31 | 29.92 | 58.25 |
| Pixel-Reasoner | 67.34 | 65.10 | 27.63 | 59.08 |
| AgenticOCR | 67.89 | 63.61 | 30.32 | 60.63 |
| **DFAR** | **71.45** | **65.89** | **32.17** | **62.80** |

DFAR 的总体准确率比 Qwen3-VL-8B 高 **16.72 个百分点**，比 AgenticOCR 高 **2.17 个百分点**。在只支持检索的策略上增加裁剪和 OCR，固定奖励下的提升为 **0.58 个百分点**，引入课程奖励后提升 **4.59 个百分点**。

公开评测脚本会保存预测结果并计算归一化精确匹配率（EM）。表中的语义准确率需要单独评分。

## 快速开始

```bash
git clone https://github.com/Zenithwaltzxystus/DFAR.git
cd DFAR
```

仓库提供训练与评测代码，以及 SlideVQA 评测标注。模型权重、原始文档页面和训练数据需要另行准备。环境配置和运行步骤见[英文复现指南](README.md#reproduction)。

| 任务 | 代码入口 |
| :--- | :--- |
| 准备数据 | [筛选训练样本](scripts/filter_slidevqa_training.py) · [转换为 Parquet](scripts/hf_dataset_convert.py) |
| 检索页面 | [建立索引](search_engine/ingestion_jina.py) · [启动检索服务](search_engine/search_slidevqa_api.py) |
| 训练 DFAR | [GRPO 训练脚本](examples/train_grpo_qwen3_vl_8b.sh) · [课程奖励](verl/verl/workers/reward_manager/rm.py) |
| 评测模型 | [评测脚本](eval/eval_agent_full.py) · [多轮交互与工具调用](dfar_agent/generation.py) |

## 仓库结构

```text
assets/          论文插图和 PNG 预览
data/            SlideVQA 评测记录
dfar_agent/      多轮交互、动作解析和工具执行
eval/            预测结果导出和评测分析
examples/        训练和评测启动脚本
scripts/         数据筛选、检索和格式转换
search_engine/   页面索引和文档内检索
tests/           多模态集成测试
verl/            定制的强化学习训练框架
```

## 引用

```bibtex
@inproceedings{zhao2027dfar,
  title     = {{DFAR}: Demonstration-Free Agentic Reinforcement Learning with Curriculum Reward for Visually-Rich Document Question Answering},
  author    = {Wenxuan Zhao and Xin Wei and Zhiyu Lin and Rongkang Wang and Hongbo Sun and
               Han Fang and Jinglin Xu and Ye Yuan and Zhongjiang He and Hao Sun},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## 致谢与许可

DFAR 基于 [verl](https://github.com/verl-project/verl)、[vLLM](https://github.com/vllm-project/vllm)、[Qwen3-VL](https://github.com/QwenLM/Qwen3-VL)、[Jina Embeddings v4](https://huggingface.co/jinaai/jina-embeddings-v4)、[PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR) 和 [Skywork Reward V2](https://huggingface.co/Skywork/Skywork-Reward-V2-Llama-3.2-3B)。

DFAR 代码使用 [MIT 许可证](LICENSE)。仓库内的 verl 框架沿用 [Apache 2.0 许可证](verl/LICENSE)。模型权重和数据集遵循各自的许可条款。
