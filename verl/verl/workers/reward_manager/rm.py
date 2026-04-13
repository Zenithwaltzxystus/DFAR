# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
RMManager for DFAR-style reward computation.
Uses local Skywork-Reward model for evaluation.
"""

from verl import DataProto
from verl.utils.reward_score import _default_compute_score
import torch
import numpy as np
import os
import math
import json
import re
from typing import List, Dict, Sequence, Any


def dcg(relevance_scores):
    """
    计算折扣累积增益（DCG）
    :param relevance_scores: 一个列表，表示每个文档的相关性分数
    :return: DCG 值
    """
    dcg_value = 0.0
    for i, relevance in enumerate(relevance_scores, start=1):
        dcg_value += (2 ** relevance - 1) / np.log2(i + 1)
    return dcg_value


def ndcg(sorted_docs, golden_answer_list):
    """
    计算归一化折扣累积增益（NDCG）
    :param sorted_docs: 一个列表，表示已经排好序的文档
    :param golden_answer_list: 一个列表，表示所有相关文档（golden answers）
    :return: NDCG 值
    """
    # 将文档映射为相关性分数（在 golden_answer_list 中的文档为 1，否则为 0）
    relevance_scores = [1 if doc in golden_answer_list else 0 for doc in sorted_docs]
    
    # 计算 DCG
    dcg_value = dcg(relevance_scores)
    
    # 计算 IDCG（理想情况下的 DCG，所有相关文档都排在前面）
    ideal_relevance_scores = [1] * len(golden_answer_list) + [0] * (len(sorted_docs) - len(golden_answer_list))
    idcg_value = dcg(ideal_relevance_scores)
    
    # 防止分母为零
    if idcg_value == 0:
        return 0.0
    
    # 计算 NDCG
    ndcg_value = dcg_value / idcg_value
    return ndcg_value


def get_answer_from_predict_str(text):
    """Extract answer from model prediction.
    
    在多轮对话中，模型可能输出多个 JSON 对象：
    - search/crop/ocr 动作的 JSON（answer 为 null）
    - answer 动作的 JSON（包含实际答案）
    
    此函数会遍历所有 JSON 对象，找到最后一个 action == 'answer' 的对象并提取其 answer 字段。
    
    Supports JSON format: {"think": "...", "action": "answer", "arguments": {}, "answer": "..."}
    """
    import json
    import re as re_module
    
    # 首先移除 <think>...</think> 标签内的内容（Qwen3-VL-Thinking 模型可能输出）
    text_clean = re_module.sub(r'<think>.*?</think>', '', text, flags=re_module.DOTALL)
    
    # 找到所有可能的 JSON 对象
    found_answers = []
    
    # 找到所有 { 的位置
    start_positions = [i for i, c in enumerate(text_clean) if c == '{']
    
    for start_idx in start_positions:
        try:
            # 使用括号匹配找到对应的 }
            brace_count = 0
            end_idx = -1
            for i in range(start_idx, len(text_clean)):
                if text_clean[i] == '{':
                    brace_count += 1
                elif text_clean[i] == '}':
                    brace_count -= 1
                    if brace_count == 0:
                        end_idx = i
                        break
            
            if end_idx == -1:
                continue
            
            json_str = text_clean[start_idx:end_idx + 1]
            parsed = json.loads(json_str)
            
            # 检查是否是 answer 动作
            if parsed.get('action') == 'answer':
                answer = parsed.get('answer')
                if answer is not None:
                    found_answers.append(str(answer))
        except (json.JSONDecodeError, ValueError, TypeError):
            continue
    
    # 返回最后一个找到的答案（因为在多轮对话中，最后的 answer 才是最终答案）
    if found_answers:
        return found_answers[-1]
    
    return None


class LocalRewardModel:
    """Local reward model using Skywork-Reward-V2-Llama-3.2-3B."""
    
    def __init__(self, model_path: str, device: str = "cuda"):
        """
        Initialize the local reward model.
        
        Args:
            model_path: Path to the local model directory (e.g., ./models/Skywork-Reward-V2-Llama-3.2-3B)
            device: Device to run the model on (will fallback to CPU if CUDA unavailable)
        """
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        
        print(f"[LocalRewardModel] Loading reward model from {model_path}...")
        
        # Check CUDA availability and fallback to CPU if needed
        if device == "cuda" and not torch.cuda.is_available():
            print(f"[LocalRewardModel] Warning: CUDA not available, falling back to CPU")
            device = "cpu"
        
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        
        # Use appropriate dtype based on device
        model_dtype = torch.bfloat16 if device != "cpu" else torch.float32
        
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_path,
            torch_dtype=model_dtype,
            trust_remote_code=True,
            device_map=device if device != "cpu" else None
        )
        
        # Move to device if not using device_map
        if device == "cpu":
            self.model = self.model.to(device)
        
        self.model.eval()
        print(f"[LocalRewardModel] Reward model loaded successfully on {device}")
    
    def score(self, query: str, response: str, reference: str) -> float:
        """
        Score a response given a query and reference answer.
        
        Args:
            query: The input query/question
            response: The generated response to evaluate
            reference: The reference/ground truth answer
            
        Returns:
            A score between 0 and 1 indicating the quality of the response
        """
        # Format the conversation for the reward model
        # Skywork-Reward uses a conversation format
        conversation = [
            {"role": "user", "content": f"Question: {query}\n\nReference Answer: {reference}"},
            {"role": "assistant", "content": response}
        ]
        
        # Apply chat template
        text = self.tokenizer.apply_chat_template(
            conversation,
            tokenize=False,
            add_generation_prompt=False
        )
        
        # Tokenize
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=2048
        ).to(self.device)
        
        # Get reward score
        with torch.no_grad():
            outputs = self.model(**inputs)
            # The model outputs logits, we use sigmoid to get a probability
            score = torch.sigmoid(outputs.logits).item()
        
        return score
    
    def batch_score(self, data_items: List[Dict[str, str]]) -> List[float]:
        """
        Score multiple items in batch.
        
        Args:
            data_items: List of dicts with 'query', 'generated_answer', 'reference_answer' keys
            
        Returns:
            List of scores
        """
        scores = []
        for idx, item in enumerate(data_items):
            score = self.score(
                query=item['query'],
                response=item['generated_answer'],
                reference=item['reference_answer']
            )
            # DEBUG: 打印原始reward model分数
            print(f"[DEBUG LocalRewardModel] Item {idx}: raw_score={score:.4f}, binary={1.0 if score > 0.5 else 0.0}")
            scores.append(score)
        return scores



class JinaV4TextEmbedder:
    """Lightweight text embedder for Jina v4 similarity scoring."""

    def __init__(self, model_path: str, device: str = "cpu"):
        from transformers import AutoModel

        self.model = AutoModel.from_pretrained(model_path, trust_remote_code=True, device_map=device)
        self.device = device

    def encode_text(self, text: str, prompt_name: str = "query") -> np.ndarray:
        with torch.no_grad():
            emb = self.model.encode_text(texts=[text], task="retrieval", prompt_name=prompt_name)
            emb = torch.stack(emb).to("cpu").numpy().astype("float32")[0]
        return emb


class JinaV4TextEmbedder:
    """Lightweight Jina v4 embedder for text/image evidence scoring."""

    def __init__(self, model_path: str, device: str = "cpu"):
        from transformers import AutoModel
        self.device = device
        self.model = AutoModel.from_pretrained(model_path, trust_remote_code=True)
        if self.device != "cpu":
            self.model = self.model.to(self.device)
        self.model.eval()

    def encode_text(self, text: str, prompt_name: str = "passage") -> np.ndarray:
        with torch.no_grad():
            emb = self.model.encode_text(texts=[text], task="retrieval", prompt_name=prompt_name)
            emb = torch.stack(emb).to("cpu").numpy().astype("float32")[0]
        return emb

    def encode_image(self, image_path: str) -> np.ndarray:
        from PIL import Image
        img = Image.open(image_path).convert("RGB")
        with torch.no_grad():
            emb = self.model.encode_image(images=[img], task="retrieval")
            emb = torch.stack(emb).to("cpu").numpy().astype("float32")[0]
        return emb


class RMManager:
    """The reward manager for DFAR-style training using local reward model."""

    def __init__(
        self,
        tokenizer,
        num_examine,
        compute_score=None,
        eval_mode=False,
        use_local_rm=True,
        local_rm_path="./models/Skywork-Reward-V2-Llama-3.2-3B",
        local_rm_device="cuda",
        curriculum_enabled=False,
        curriculum_w0: Sequence[float] | None = None,
        curriculum_w1: Sequence[float] | None = None,
        curriculum_w2: Sequence[float] | None = None,
        curriculum_tau1: float = 0.25,
        curriculum_tau2: float = 0.80,
        curriculum_k: float = 12.0,
        total_training_steps: int | None = None,
        tools_ws: float = 3.0,
        tools_wc: float = 1.0,
        tools_wo: float = 2.0,
        tools_budget: int = 11,
        tools_embed_enabled: bool = False,
        tools_embed_model_path: str = "",
        tools_embed_device: str = "cpu",
        **kwargs  # Accept and ignore any extra parameters for backward compatibility
    ) -> None:
        """
        Initialize the reward manager.
        
        Args:
            tokenizer: The tokenizer to use for decoding
            num_examine: Number of batches of decoded responses to print for debugging
            compute_score: Custom score computation function
            eval_mode: Whether in evaluation mode
            use_local_rm: Whether to use local reward model (must be True)
            local_rm_path: Path to local reward model
            local_rm_device: Device for local reward model
        """
        self.tokenizer = tokenizer
        self.num_examine = num_examine
        self.compute_score = compute_score or _default_compute_score
        self.eval_mode = eval_mode
        
        # Local reward model setup (required)
        self.use_local_rm = use_local_rm
        if not use_local_rm:
            raise ValueError(
                "use_local_rm must be True. Remote API reward model is no longer supported. "
                "Please set use_local_rm=True and provide local_rm_path."
            )
        
        if not os.path.exists(local_rm_path):                                                                  
            raise ValueError(
                f"Local reward model path does not exist: {local_rm_path}\n"
                f"Please download Skywork-Reward-V2-Llama-3.2-3B to {local_rm_path}"
            )
        self.local_rm = LocalRewardModel(local_rm_path, device=local_rm_device)

        # Curriculum reward scheduling params
        self.curriculum_enabled = bool(curriculum_enabled)
        self.curriculum_w0 = tuple(curriculum_w0) if curriculum_w0 is not None else (0.50, 0.20, 0.10, 0.20)
        self.curriculum_w1 = tuple(curriculum_w1) if curriculum_w1 is not None else (0.70, 0.10, 0.10, 0.10)
        self.curriculum_w2 = tuple(curriculum_w2) if curriculum_w2 is not None else (0.70, 0.10, 0.15, 0.05)
        self.curriculum_tau1 = float(curriculum_tau1)
        self.curriculum_tau2 = float(curriculum_tau2)
        self.curriculum_k = float(curriculum_k)
        self.total_training_steps = int(total_training_steps) if total_training_steps is not None else None
        self.current_step = 0

        if self.curriculum_enabled:
            if not (len(self.curriculum_w0) == len(self.curriculum_w1) == len(self.curriculum_w2) == 4):
                raise ValueError("curriculum_w0/curriculum_w1/curriculum_w2 must each contain 4 weights: (w_model, w_format, w_tools, w_ndcg)")
            if not (0.0 < self.curriculum_tau1 < self.curriculum_tau2 < 1.0):
                raise ValueError("curriculum_tau1 and curriculum_tau2 must satisfy 0 < tau1 < tau2 < 1")

            print(
                "[RMManager] Curriculum reward enabled: "
                f"w0={self.curriculum_w0}, w1={self.curriculum_w1}, w2={self.curriculum_w2}, "
                f"tau1={self.curriculum_tau1}, tau2={self.curriculum_tau2}, k={self.curriculum_k}, "
                f"total_training_steps={self.total_training_steps}"
            )

        # tools_score hyper-parameters: tools_score = Rel(y) * exp(-cost / B)
        self.tools_ws = float(tools_ws)
        self.tools_wc = float(tools_wc)
        self.tools_wo = float(tools_wo)
        self.tools_budget = max(1, int(tools_budget))

        self.tools_embed_enabled = bool(tools_embed_enabled)
        self.tools_embed_model_path = tools_embed_model_path
        self.tools_embed_device = tools_embed_device
        self.tools_embedder = None
        if self.tools_embed_enabled:
            if not self.tools_embed_model_path:
                raise ValueError("tools_embed_enabled=True but tools_embed_model_path is empty")
            self.tools_embedder = JinaV4TextEmbedder(self.tools_embed_model_path, device=self.tools_embed_device)
            print(
                "[RMManager] tools embedding enabled: "
                f"model={self.tools_embed_model_path}, device={self.tools_embed_device}"
            )
        print(
            "[RMManager] tools_score config: "
            f"ws={self.tools_ws}, wc={self.tools_wc}, wo={self.tools_wo}, budget={self.tools_budget}"
        )
    
    def rm_score(self, data_eval_item: Dict[str, str]) -> float:
        """
        Get reward score for a single item using local model.
        
        Args:
            data_eval_item: Dict with 'query', 'generated_answer', 'reference_answer' keys
            
        Returns:
            Score between 0 and 1
        """
        score = self.local_rm.score(
            query=data_eval_item["query"],
            response=data_eval_item["generated_answer"],
            reference=data_eval_item["reference_answer"]
        )
        # Convert to binary (threshold at 0.5)
        return 1.0 if score > 0.5 else 0.0

    def set_training_progress(self, current_step: int, total_training_steps: int | None = None):
        """Set current global step for curriculum scheduling."""
        self.current_step = max(0, int(current_step))
        if total_training_steps is not None:
            self.total_training_steps = max(1, int(total_training_steps))

    @staticmethod
    def _normalize_dfar_data_source(data_source: str) -> str:
        """Map DFAR-like datasets to a unified source for format scoring."""
        ds = (data_source or "").lower()
        if ds in {"vidoseek", "vidoseek_bak", "mmlongdoc", "slidevqa", "slidevqa_test"}:
            return "vidoseek"
        return data_source

    def _compute_dfar_compatible_score(self, data_source, solution_str, ground_truth, extra_info=None):
        """
        Unified scoring entry:
        - vidoseek/slidevqa/mmlongdoc share identical format logic (mapped to vidoseek)
        - other datasets keep original dispatch behavior
        """
        normalized_source = self._normalize_dfar_data_source(data_source)
        return self.compute_score(
            data_source=normalized_source,
            solution_str=solution_str,
            ground_truth=ground_truth,
            extra_info=extra_info,
        )

    def _sigmoid_gate(self, p: float, tau: float) -> float:
        return 1.0 / (1.0 + math.exp(-self.curriculum_k * (p - tau)))

    def _get_curriculum_weights(self) -> tuple[float, float, float, float]:
        """
        Return weights as (w_model, w_format, w_tools, w_ndcg).
        Formula:
            g1 = sigma(p; tau1, k), g2 = sigma(p; tau2, k)
            w(p) = (1-g1)w0 + (g1-g2)w1 + g2*w2
        where p = t / T_train.
        """
        if (not self.curriculum_enabled) or (self.total_training_steps is None) or (self.total_training_steps <= 0):
            # Backward-compatible default
            return 0.4, 0.1, 0.0, 0.5

        p = min(max(float(self.current_step) / float(self.total_training_steps), 0.0), 1.0)
        g1 = self._sigmoid_gate(p, self.curriculum_tau1)
        g2 = self._sigmoid_gate(p, self.curriculum_tau2)

        mixed = []
        for idx in range(4):
            w = (1.0 - g1) * self.curriculum_w0[idx] + (g1 - g2) * self.curriculum_w1[idx] + g2 * self.curriculum_w2[idx]
            mixed.append(float(w))

        # Normalize to keep scale stable (optional but practical)
        total_w = sum(mixed)
        if total_w > 0:
            mixed = [w / total_w for w in mixed]

        return mixed[0], mixed[1], mixed[2], mixed[3]

    @staticmethod
    def _safe_cosine(a: np.ndarray, b: np.ndarray) -> float:
        an = float(np.linalg.norm(a))
        bn = float(np.linalg.norm(b))
        if an <= 1e-12 or bn <= 1e-12:
            return 0.0
        cos = float(np.dot(a, b) / (an * bn))
        return max(0.0, min(1.0, (cos + 1.0) / 2.0))

    @staticmethod
    def _extract_json_actions(text: str) -> list[dict[str, Any]]:
        objs: list[dict[str, Any]] = []
        if not text:
            return objs
        text_clean = re.sub(r'<think>.*?</think>', '', text, flags=re.DOTALL)
        starts = [i for i, c in enumerate(text_clean) if c == '{']
        for start_idx in starts:
            brace = 0
            end_idx = -1
            for i in range(start_idx, len(text_clean)):
                if text_clean[i] == '{':
                    brace += 1
                elif text_clean[i] == '}':
                    brace -= 1
                    if brace == 0:
                        end_idx = i
                        break
            if end_idx < 0:
                continue
            try:
                obj = json.loads(text_clean[start_idx:end_idx + 1])
                if isinstance(obj, dict):
                    objs.append(obj)
            except Exception:
                continue
        return objs

    def _compute_tools_score(self, raw_response: str, generated_answer: str, data_item=None) -> tuple[float, dict[str, Any]]:
        # Count actions
        objs = self._extract_json_actions(raw_response)
        n_s = n_c = n_o = 0
        for obj in objs:
            action = str(obj.get("action", "")).lower()
            if action == "search":
                n_s += 1
            elif action == "crop":
                n_c += 1
            elif action == "ocr":
                n_o += 1

        # Relevance Rel(y)=max_t cos(e_t, a), where z_t comes from crop images and ocr text
        rel = 0.0
        if self.tools_embed_enabled and self.tools_embedder is not None:
            try:
                ans_text = (generated_answer or "").strip()
                if ans_text:
                    answer_vec = self.tools_embedder.encode_text(ans_text, prompt_name="passage")
                    sim_scores: list[float] = []

                    # 1) OCR textual evidence z_t
                    for obj in objs:
                        action = str(obj.get("action", "")).lower()
                        if action != "ocr":
                            continue
                        z_t = obj.get("observation") or obj.get("output") or obj.get("result") or obj.get("answer")
                        if z_t is None:
                            continue
                        z_t_str = str(z_t).strip()
                        if not z_t_str:
                            continue
                        e_t = self.tools_embedder.encode_text(z_t_str, prompt_name="passage")
                        sim_scores.append(self._safe_cosine(e_t, answer_vec))

                    # 2) crop image evidence z_t
                    image_paths: list[str] = []
                    for obj in objs:
                        action = str(obj.get("action", "")).lower()
                        if action != "crop":
                            continue
                        for key in ("image_path", "crop_path", "file_path", "path"):
                            v = obj.get(key)
                            if isinstance(v, str) and os.path.exists(v):
                                image_paths.append(v)
                        args = obj.get("arguments", {})
                        if isinstance(args, dict):
                            for key in ("image_path", "crop_path", "file_path", "path"):
                                v = args.get(key)
                                if isinstance(v, str) and os.path.exists(v):
                                    image_paths.append(v)

                    # Fallback: use retrieved image paths from dataproto if crop path not serialized in raw json
                    if not image_paths and data_item is not None:
                        ntb = getattr(data_item, "non_tensor_batch", {}) or {}
                        retrieved = ntb.get("retrievaled_images") or ntb.get("retrieved_images") or []
                        if isinstance(retrieved, list):
                            for p in retrieved:
                                if isinstance(p, str) and os.path.exists(p):
                                    image_paths.append(p)

                    for p in image_paths:
                        try:
                            e_t_img = self.tools_embedder.encode_image(p)
                            sim_scores.append(self._safe_cosine(e_t_img, answer_vec))
                        except Exception:
                            continue

                    if sim_scores:
                        rel = max(sim_scores)
            except Exception as e:
                print(f"[RMManager] tools embedding failed, fallback rel=0.0: {e}")
                rel = 0.0
        else:
            # Fallback relevance proxy when embedding is disabled: if any retrieval evidence exists, rel=1
            rel = 1.0 if (n_c + n_o) > 0 else 0.0

        cost = self.tools_ws * n_s + self.tools_wc * n_c + self.tools_wo * n_o
        eff = math.exp(-float(cost) / float(self.tools_budget))
        # New formula: tools_score = (1 + Rel(y)) * exp(-cost / B)
        tools_score = (1.0 + float(rel)) * float(eff)
        return tools_score, {
            "n_s": n_s,
            "n_c": n_c,
            "n_o": n_o,
            "rel": rel,
            "cost": cost,
            "eff": eff,
        }

    def verify(self, data):
        
        scores = []
        for i in range(len(data)):
            data_item = data[i]  # DataProtoItem

            prompt_ids = data_item.batch['prompts']

            prompt_length = prompt_ids.shape[-1]

            valid_prompt_length = data_item.batch['attention_mask'][:prompt_length].sum()
            valid_prompt_ids = prompt_ids[-valid_prompt_length:]

            response_ids = data_item.batch['responses']
            valid_response_length = data_item.batch['attention_mask'][prompt_length:].sum()
            valid_response_ids = response_ids[:valid_response_length]

            # decode
            prompt_str = self.tokenizer.decode(valid_prompt_ids)
            response_str = self.tokenizer.decode(valid_response_ids)

            ground_truth = data_item.non_tensor_batch['reward_model']['ground_truth']

            data_source = data_item.non_tensor_batch['data_source']

            extra_info = data_item.non_tensor_batch.get('extra_info', None)

            score = self._compute_dfar_compatible_score(
                data_source=data_source,
                solution_str=response_str,
                ground_truth=ground_truth,
                extra_info=extra_info,
            )
            scores.append(score)
        data.batch['acc'] = torch.tensor(scores, dtype=torch.float32, device=prompt_ids.device)
        return scores


    def __call__(self, data: DataProto):
        """We will expand this function gradually based on the available datasets"""

        # If there is rm score, we directly return rm score. Otherwise, we compute via rm_score_fn
        if 'rm_scores' in data.batch.keys():
            return data.batch['rm_scores']

        reward_tensor = torch.zeros_like(data.batch['responses'], dtype=torch.float32)

        already_print_data_sources = {}

        data_eval = []
        raw_responses = []  # 保存模型的原始输出
        for i in range(len(data)):
            data_item = data[i]
            prompt_ids = data_item.batch['prompts']
            prompt_length = prompt_ids.shape[-1]
            response_ids = data_item.batch['responses']
            valid_response_length = data_item.batch['attention_mask'][prompt_length:].sum()
            valid_response_ids = response_ids[:valid_response_length]
            extra_info = data_item.non_tensor_batch.get('extra_info', None)
            
            # 解码模型的原始输出
            raw_response = self.tokenizer.decode(valid_response_ids)
            raw_responses.append(raw_response)
            
            generated_answer = get_answer_from_predict_str(raw_response)
            if generated_answer is None:
                # 如果无法从 JSON 中提取答案，使用原始输出作为 generated_answer
                # 这样可以在调试时看到模型实际输出了什么
                generated_answer = f'[RAW OUTPUT] {raw_response[:500]}...' if len(raw_response) > 500 else f'[RAW OUTPUT] {raw_response}'
            data_eval.append(dict(
                query=extra_info['question'],
                generated_answer=generated_answer,
                reference_answer=data_item.non_tensor_batch['reward_model']['ground_truth'],
                raw_response=raw_response  # 保存原始输出用于调试
            ))

        data_to_be_eval = []
        data_to_be_eval_indices = []  # Track which indices need evaluation
        for i in range(len(data)):
            data_item = data[i]  # DataProtoItem

            prompt_ids = data_item.batch['prompts']

            prompt_length = prompt_ids.shape[-1]

            valid_prompt_length = data_item.batch['attention_mask'][:prompt_length].sum()
            valid_prompt_ids = prompt_ids[-valid_prompt_length:]

            response_ids = data_item.batch['responses']
            valid_response_length = data_item.batch['attention_mask'][prompt_length:].sum()
            valid_response_ids = response_ids[:valid_response_length]

            # decode
            prompt_str = self.tokenizer.decode(valid_prompt_ids)
            response_str = self.tokenizer.decode(valid_response_ids)

            ground_truth = data_item.non_tensor_batch['reward_model']['ground_truth']

            data_source = data_item.non_tensor_batch['data_source']

            extra_info = data_item.non_tensor_batch.get('extra_info', None)

            score = self._compute_dfar_compatible_score(
                data_source=data_source,
                solution_str=response_str,
                ground_truth=ground_truth,
                extra_info=extra_info,
            )
            
            if score > 0.0:
                data_to_be_eval.append(data_eval[i])
                data_to_be_eval_indices.append(i)
        
        eval_results = []
        if len(data_to_be_eval) > 0:
            # Use local model for batch scoring
            print(f"[RMManager] Using local reward model for {len(data_to_be_eval)} items...")
            raw_scores = self.local_rm.batch_score(data_to_be_eval)
            # Convert to binary scores
            eval_results = [1.0 if s > 0.5 else 0.0 for s in raw_scores]
        
        eval_results_iter = iter(eval_results)
        for i in range(len(data)):
            data_item = data[i]  # DataProtoItem

            prompt_ids = data_item.batch['prompts']

            prompt_length = prompt_ids.shape[-1]

            valid_prompt_length = data_item.batch['attention_mask'][:prompt_length].sum()
            valid_prompt_ids = prompt_ids[-valid_prompt_length:]

            response_ids = data_item.batch['responses']
            valid_response_length = data_item.batch['attention_mask'][prompt_length:].sum()
            valid_response_ids = response_ids[:valid_response_length]

            # decode
            prompt_str = self.tokenizer.decode(valid_prompt_ids)
            response_str = self.tokenizer.decode(valid_response_ids)

            ground_truth = data_item.non_tensor_batch['reward_model']['ground_truth']

            data_source = data_item.non_tensor_batch['data_source']

            extra_info = data_item.non_tensor_batch.get('extra_info', None)

            score = self._compute_dfar_compatible_score(
                data_source=data_source,
                solution_str=response_str,
                ground_truth=ground_truth,
                extra_info=extra_info,
            )
            
            # 获取检索图片和参考图片信息（所有sample都需要）
            retrievaled_images_basename_list = [
                os.path.basename(item.rstrip('/')).split(".jpg")[0] 
                for item in data_item.non_tensor_batch['retrievaled_images']
            ] if 'retrievaled_images' in data_item.non_tensor_batch else []
            
            # Handle reference_page as either list or tensor
            reference_page = extra_info.get("reference_page", [])
            if hasattr(reference_page, 'tolist'):
                reference_page = reference_page.tolist()
            elif not isinstance(reference_page, list):
                reference_page = [reference_page] if reference_page is not None else []
            
            file_name = extra_info.get("file_name", "")
            reference_images_basename_list = [
                f'{file_name.split(".pdf")[0]}_{page}' 
                for page in reference_page
            ]
            ndcg_value = ndcg(retrievaled_images_basename_list, reference_images_basename_list)

            if score > 0.0:
                model_eval_score = next(eval_results_iter)
                if self.eval_mode:
                    score = model_eval_score
                else:
                    # DEBUG: 打印关键调试信息（主动回答的sample）
                    print(f"\n[DEBUG RMManager] ========== Sample {i} (answered before max_turns) ==========")
                    print(f"[DEBUG RMManager] data_source: {data_source}")
                    print(f"[DEBUG RMManager] format_score (before): {score}")
                    print(f"[DEBUG RMManager] model_eval_score: {model_eval_score}")
                    print(f"[DEBUG RMManager] ndcg_value: {ndcg_value}")
                    print(f"[DEBUG RMManager] retrievaled_images_basename_list: {retrievaled_images_basename_list[:10]}...")
                    print(f"[DEBUG RMManager] reference_images_basename_list: {reference_images_basename_list}")
                    print(f"[DEBUG RMManager] file_name: {file_name}")
                    print(f"[DEBUG RMManager] reference_page: {reference_page}")
                    print(f"[DEBUG RMManager] data_eval[{i}]: query={data_eval[i]['query'][:100]}...")
                    print(f"[DEBUG RMManager] data_eval[{i}]: generated_answer={data_eval[i]['generated_answer'][:] if data_eval[i]['generated_answer'] else 'None'}...")
                    print(f"[DEBUG RMManager] data_eval[{i}]: reference_answer={data_eval[i]['reference_answer'][:] if data_eval[i]['reference_answer'] else 'None'}...")


                    format_score = float(score)
                    tools_score, tools_meta = self._compute_tools_score(
                        raw_response=data_eval[i].get('raw_response', ''),
                        generated_answer=data_eval[i].get('generated_answer', ''),
                        data_item=data_item,
                    )

                    w_model, w_format, w_tools, w_ndcg = self._get_curriculum_weights()
                    score = (
                        w_model * float(model_eval_score)
                        + w_format * format_score
                        + w_tools * tools_score
                        + w_ndcg * float(ndcg_value)
                    )
                    print(
                        f"[DEBUG RMManager] curriculum_step={self.current_step}/{self.total_training_steps}, "
                        f"weights=(model={w_model:.4f}, format={w_format:.4f}, tools={w_tools:.4f}, ndcg={w_ndcg:.4f})"
                    )
                    print(
                        f"[DEBUG RMManager] tools_meta: "
                        f"n_s={tools_meta['n_s']}, n_c={tools_meta['n_c']}, n_o={tools_meta['n_o']}, "
                        f"rel={tools_meta['rel']:.4f}, cost={tools_meta['cost']:.4f}, eff={tools_meta['eff']:.4f}, "
                        f"exp(-t)={tools_meta.get('exp_neg_t', 0):.4f}, step={tools_meta.get('step', 0)}, tools_score={tools_score:.4f}"
                    )
                    print(
                        f"[DEBUG RMManager] final_score: "
                        f"{w_model:.4f}*{model_eval_score} + {w_format:.4f}*{format_score} + "
                        f"{w_tools:.4f}*{tools_score} + {w_ndcg:.4f}*{ndcg_value} = {score}"
                    )
                    print(f"[DEBUG RMManager] =====================================\n")
            else:
                # DEBUG: 打印被强制回答的sample信息（score=0，即在max_turns结束时被强制回答）
                print(f"\n[DEBUG RMManager] ========== Sample {i} (forced answer at max_turns) ==========")
                print(f"[DEBUG RMManager] data_source: {data_source}")
                print(f"[DEBUG RMManager] format_score: {score} (no valid answer format)")
                print(f"[DEBUG RMManager] model_eval_score: N/A (skipped due to format_score=0)")
                print(f"[DEBUG RMManager] ndcg_value: {ndcg_value}")
                print(f"[DEBUG RMManager] retrievaled_images_basename_list: {retrievaled_images_basename_list[:10]}...")
                print(f"[DEBUG RMManager] reference_images_basename_list: {reference_images_basename_list}")
                print(f"[DEBUG RMManager] file_name: {file_name}")
                print(f"[DEBUG RMManager] reference_page: {reference_page}")
                print(f"[DEBUG RMManager] data_eval[{i}]: query={data_eval[i]['query'][:100]}...")
                print(f"[DEBUG RMManager] data_eval[{i}]: generated_answer={data_eval[i]['generated_answer'][:500] if data_eval[i]['generated_answer'] else 'None'}...")
                print(f"[DEBUG RMManager] data_eval[{i}]: reference_answer={data_eval[i]['reference_answer'][:200] if data_eval[i]['reference_answer'] else 'None'}...")
                # 打印模型的完整原始输出
                print(f"[DEBUG RMManager] ========== Model Raw Output (Sample {i}) ==========")
                print(f"{data_eval[i].get('raw_response', 'N/A')}")
                print(f"[DEBUG RMManager] ========== End Raw Output ==========")
                print(f"[DEBUG RMManager] final_score: {score}")
                print(f"[DEBUG RMManager] =====================================\n")

            reward_tensor[i, valid_response_length - 1] = score

            if data_source not in already_print_data_sources:
                already_print_data_sources[data_source] = 0

            if already_print_data_sources[data_source] < self.num_examine:
                already_print_data_sources[data_source] += 1
                print("[prompt]", prompt_str)
                print("[response]", response_str)
                print("[ground_truth]", ground_truth)
                print("[score]", score)

        return reward_tensor
