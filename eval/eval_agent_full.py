

#!/usr/bin/env python3
"""
Complete Agent Evaluation Script for DFAR

This script performs full agent evaluation with:
1. vLLM worker initialization
2. Complete agent generation loop
3. Reward model scoring
4. Success rate calculation (reward > 0.5)
5. Retrieval hit rate calculation (检索命中率)

Retrieval Metrics:
    - retrieval_hit_rate: 检索到的页面包含参考页面的样本占总样本的比例
    - num_retrieval_hits: 检索命中的样本数量
    - num_retrieval_misses: 检索未命中的样本数量

Usage:
    python eval_agent_full.py --model_path <path> --eval_data <path> --output_dir <path>

Output:
    - results.json: 每个样本的详细结果（包含 retrieved_pages 和 reference_page）
    - metrics.json: 汇总指标（包含检索命中率）
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Any
import torch
import pandas as pd
import numpy as np
from tqdm import tqdm
from datetime import datetime
import ray
import time
import requests
import base64
from copy import deepcopy

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from dfar_agent.generation import LLMGenerationManager, GenerationConfig
from dfar_agent.tensor_helper import TensorHelper, TensorConfig
from verl import DataProto
from verl.utils import hf_tokenizer, hf_processor


def convert_to_json_serializable(obj):
    """Convert numpy types and other non-serializable objects to JSON-serializable types."""
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, (np.integer, np.int64, np.int32)):
        return int(obj)
    elif isinstance(obj, (np.floating, np.float64, np.float32)):
        return float(obj)
    elif isinstance(obj, dict):
        return {k: convert_to_json_serializable(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [convert_to_json_serializable(item) for item in obj]
    else:
        return obj


def normalize_extra_info(extra_info):
    if isinstance(extra_info, dict):
        return extra_info
    if isinstance(extra_info, str):
        try:
            parsed = json.loads(extra_info)
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            return {}
    if hasattr(extra_info, '__dict__'):
        return vars(extra_info)
    return {}


def normalize_query_type(value: str) -> str:
    if not value:
        return ""
    normalized = str(value).strip().lower()
    normalized = normalized.replace("-", "_").replace(" ", "_")
    if normalized in {"singlehop", "single_hop"}:
        return "single_hop"
    if normalized in {"multihop", "multi_hop"}:
        return "multi_hop"
    return normalized


def parse_args():
    parser = argparse.ArgumentParser(description="Complete DFAR agent evaluation")
    
    # Model configuration
    parser.add_argument("--model_path", type=str, required=True,
                       help="Path to the model for evaluation (can be base model or merged checkpoint)")
    parser.add_argument("--base_model_path", type=str, default=None,
                       help="Path to the base model for tokenizer/processor (optional, defaults to model_path)")
    parser.add_argument("--checkpoint_dir", type=str, default=None,
                       help="Path to checkpoint directory for loading trained weights. If not specified, uses base model.")
    parser.add_argument("--checkpoint_step", type=int, default=None,
                       help="Specific checkpoint step to load (e.g., 100). If not specified, loads latest checkpoint.")

    # API configuration (use remote model instead of local vLLM)
    parser.add_argument("--use_api", action="store_true",
                       help="Use API model instead of local vLLM")
    parser.add_argument("--api_base_url", type=str, default=None,
                       help="API base URL (e.g., https://api.example.com)")
    parser.add_argument("--api_key", type=str, default=None,
                       help="API key (or set API_KEY env var)")
    parser.add_argument("--api_model", type=str, default=None,
                       help="API model name (e.g., gpt-5)")
    parser.add_argument("--api_timeout", type=int, default=180,
                       help="API timeout in seconds")
    parser.add_argument("--api_max_retries", type=int, default=3,
                       help="Max retries for API calls")
    
    # Data configuration
    parser.add_argument("--eval_data", type=str, required=True,
                       help="Path to evaluation dataset (parquet file)")
    parser.add_argument("--batch_size", type=int, default=4,
                       help="Batch size for evaluation")
    parser.add_argument("--max_samples", type=int, default=None,
                       help="Maximum number of samples to evaluate (None for all)")
    
    # Generation configuration
    parser.add_argument("--max_turns", type=int, default=16,
                       help="Maximum number of agent turns")
    parser.add_argument("--max_prompt_length", type=int, default=20480,
                       help="Maximum prompt length")
    parser.add_argument("--max_response_length", type=int, default=6144,
                       help="Maximum response length")
    parser.add_argument("--search_url", type=str, default="http://0.0.0.0:8003/search_limited",
                       help="Search engine URL")
    parser.add_argument("--max_model_len", type=int, default=65536,
                       help="Maximum model context length")
    parser.add_argument("--first_turn_top_k", type=int, default=5,
                       help="Number of images to inject on the first turn (e.g., 3 or 5)")
    
    # Reward model configuration
    parser.add_argument("--use_local_rm", type=bool, default=True,
                       help="Use local reward model")
    parser.add_argument("--local_rm_path", type=str,
                       default="/vepfs_c/zhaowenxuan/workspace/vldoc_agent_rl/code/models/Skywork-Reward-V2-Llama-3.2-3B",
                       help="Path to local reward model")
    parser.add_argument("--local_rm_device", type=str, default="cpu",
                       help="Device for reward model (cpu/cuda)")
    
    # vLLM configuration
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.5,
                       help="GPU memory utilization for vLLM")
    parser.add_argument("--n_gpus", type=int, default=1,
                       help="Number of GPUs to use")
    parser.add_argument("--n_agent", type=int, default=1,
                       help="Number of agent workers per GPU")
    parser.add_argument("--temperature", type=float, default=0.7,
                       help="Sampling temperature")
    parser.add_argument("--top_p", type=float, default=0.9,
                       help="Top-p sampling")
    
    # Output configuration
    parser.add_argument("--output_dir", type=str, required=True,
                       help="Directory to save evaluation results")
    
    return parser.parse_args()


class LocalRewardModel:
    """Local reward model using Skywork-Reward-V2-Llama-3.2-3B."""
    
    def __init__(self, model_path: str, device: str = "cuda"):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        
        print(f"[LocalRewardModel] Loading reward model from {model_path}...")
        
        # Check CUDA availability
        if device == "cuda" and not torch.cuda.is_available():
            print(f"[LocalRewardModel] Warning: CUDA not available, falling back to CPU")
            device = "cpu"
        
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        
        model_dtype = torch.bfloat16 if device != "cpu" else torch.float32
        
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_path,
            torch_dtype=model_dtype,
            trust_remote_code=True,
            device_map=device if device != "cpu" else None
        )
        
        if device == "cpu":
            self.model = self.model.to(device)
        
        self.model.eval()
        print(f"[LocalRewardModel] Reward model loaded successfully on {device}")
    
    def score(self, query: str, response: str, reference: str) -> float:
        """Score a response given a query and reference answer."""
        conversation = [
            {"role": "user", "content": f"Question: {query}\n\nReference Answer: {reference}"},
            {"role": "assistant", "content": response}
        ]
        
        text = self.tokenizer.apply_chat_template(
            conversation,
            tokenize=False,
            add_generation_prompt=False
        )
        
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=2048
        ).to(self.device)
        
        with torch.no_grad():
            outputs = self.model(**inputs)
            score = torch.sigmoid(outputs.logits).item()
        
        return score


class ApiActorRollout:
    """OpenAI-compatible ChatCompletions backend for agent loop."""

    def __init__(self, tokenizer, base_url: str, api_key: str, model: str,
                 temperature: float, top_p: float, max_tokens: int,
                 timeout: int, max_retries: int):
        self.tokenizer = tokenizer
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.temperature = temperature
        self.top_p = top_p
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.max_retries = max_retries

        class _Cfg:
            class _AR:
                class _Rollout:
                    class _Agent:
                        num_workers = 1
                    agent = _Agent()
                rollout = _Rollout()
            actor_rollout_ref = _AR()
        self.config = _Cfg()

    @staticmethod
    def _image_to_data_url(image) -> str:
        from io import BytesIO
        from PIL import Image
        if isinstance(image, dict) and "bytes" in image:
            img = Image.open(BytesIO(image["bytes"]))
        elif isinstance(image, str):
            img = Image.open(image)
        else:
            img = image
        if img.mode != "RGB":
            img = img.convert("RGB")
        buf = BytesIO()
        img.save(buf, format="JPEG")
        b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
        return f"data:image/jpeg;base64,{b64}"

    def _build_messages(self, raw_prompt, images: list) -> list:
        if raw_prompt is None:
            messages = []
        elif isinstance(raw_prompt, str):
            try:
                messages = json.loads(raw_prompt)
            except Exception:
                messages = [{"role": "user", "content": raw_prompt}]
        elif isinstance(raw_prompt, list):
            messages = deepcopy(raw_prompt)
        else:
            messages = [{"role": "user", "content": str(raw_prompt)}]

        if not images:
            return messages

        # Inject images into the last user message if possible
        def attach_images_to_msg(msg, imgs):
            if isinstance(msg.get("content"), list):
                content = msg["content"]
                for img in imgs:
                    content.append({
                        "type": "image_url",
                        "image_url": {"url": self._image_to_data_url(img)}
                    })
                msg["content"] = content
                return True
            if isinstance(msg.get("content"), str):
                content = [{"type": "text", "text": msg["content"]}]
                for img in imgs:
                    content.append({
                        "type": "image_url",
                        "image_url": {"url": self._image_to_data_url(img)}
                    })
                msg["content"] = content
                return True
            return False

        for idx in range(len(messages) - 1, -1, -1):
            if messages[idx].get("role") == "user":
                if attach_images_to_msg(messages[idx], images):
                    return messages

        # No user message found, append a new one
        content = []
        for img in images:
            content.append({
                "type": "image_url",
                "image_url": {"url": self._image_to_data_url(img)}
            })
        messages.append({"role": "user", "content": content})
        return messages

    def _call_api(self, messages: list) -> str:
        url = f"{self.base_url}/v1/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_tokens": self.max_tokens,
        }
        last_err = None
        for attempt in range(self.max_retries):
            try:
                resp = requests.post(url, headers=headers, json=payload, timeout=self.timeout)
                resp.raise_for_status()
                data = resp.json()
                return data["choices"][0]["message"]["content"]
            except Exception as e:
                last_err = e
                time.sleep(min(2 ** attempt, 8))
        raise RuntimeError(f"API call failed after {self.max_retries} retries: {last_err}")

    def generate_sequences(self, active_batch: DataProto) -> DataProto:
        input_ids = active_batch.batch["input_ids"]
        responses = []
        raw_prompts = active_batch.non_tensor_batch.get("raw_prompt")
        for i in range(input_ids.shape[0]):
            raw_prompt = None
            if raw_prompts is not None and i < len(raw_prompts):
                raw_prompt = raw_prompts[i]
            images = []
            mm_data = active_batch.non_tensor_batch.get("multi_modal_data")
            if mm_data is not None and i < len(mm_data):
                img_list = mm_data[i].get("image", []) if isinstance(mm_data[i], dict) else []
                images = img_list or []
            messages = self._build_messages(raw_prompt, images)
            text = self._call_api(messages)
            responses.append(text)

        response_ids = self.tokenizer(
            responses,
            padding="longest",
            return_tensors="pt",
            add_special_tokens=False
        )["input_ids"].to(input_ids.device)

        output = {
            "responses": response_ids,
            "input_ids": input_ids,
            "attention_mask": active_batch.batch["attention_mask"],
            "position_ids": active_batch.batch["position_ids"],
        }
        return DataProto.from_dict(output, active_batch.non_tensor_batch)


def extract_answer_from_response(text: str) -> str:
    """Extract answer from model response (JSON format)."""
    import json
    import re
    
    # Remove <think>...</think> tags
    text_clean = re.sub(r'<think>.*?</think>', '', text, flags=re.DOTALL)
    
    # Find all JSON objects
    found_answers = []
    start_positions = [i for i, c in enumerate(text_clean) if c == '{']
    
    for start_idx in start_positions:
        try:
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
            
            if parsed.get('action') == 'answer':
                answer = parsed.get('answer')
                if answer is not None:
                    found_answers.append(str(answer))
        except (json.JSONDecodeError, ValueError, TypeError):
            continue
    
    if found_answers:
        return found_answers[-1]
    
    return ""


def resolve_model_path(base_model_path: str, checkpoint_dir: str = None, checkpoint_step: int = None) -> str:
    """
    Resolve the actual model path to use for evaluation.
    
    Priority:
    1. If checkpoint_dir is specified, load from checkpoint
    2. Otherwise, use base_model_path
    
    Args:
        base_model_path: Path to the base model
        checkpoint_dir: Path to checkpoint directory (optional)
        checkpoint_step: Specific checkpoint step to load (optional)
    
    Returns:
        Path to the model to use for evaluation
    """
    if checkpoint_dir is None:
        print(f"[Model Resolution] Using base model: {base_model_path}")
        return base_model_path
    
    # Checkpoint directory is specified
    if not os.path.exists(checkpoint_dir):
        print(f"[Model Resolution] Checkpoint directory not found: {checkpoint_dir}")
        print(f"[Model Resolution] Falling back to base model: {base_model_path}")
        return base_model_path
    
    # Find the checkpoint to load
    if checkpoint_step is not None:
        # Load specific checkpoint step
        ckpt_path = os.path.join(checkpoint_dir, f'global_step_{checkpoint_step}', 'actor')
        if os.path.exists(ckpt_path):
            print(f"[Model Resolution] Loading checkpoint from step {checkpoint_step}: {ckpt_path}")
            return ckpt_path
        else:
            print(f"[Model Resolution] Checkpoint step {checkpoint_step} not found at {ckpt_path}")
            print(f"[Model Resolution] Falling back to base model: {base_model_path}")
            return base_model_path
    else:
        # Load latest checkpoint
        from verl.utils.checkpoint.checkpoint_manager import find_latest_ckpt_path
        try:
            latest_ckpt_folder = find_latest_ckpt_path(checkpoint_dir)
            if latest_ckpt_folder:
                ckpt_path = os.path.join(latest_ckpt_folder, 'actor')
                if os.path.exists(ckpt_path):
                    step = latest_ckpt_folder.split('global_step_')[-1]
                    print(f"[Model Resolution] Loading latest checkpoint from step {step}: {ckpt_path}")
                    return ckpt_path
        except Exception as e:
            print(f"[Model Resolution] Error finding latest checkpoint: {e}")
        
        print(f"[Model Resolution] No valid checkpoint found, falling back to base model: {base_model_path}")
        return base_model_path


def load_dataset(data_path: str, max_samples: int = None) -> pd.DataFrame:
    """Load evaluation dataset from parquet file."""
    print(f"Loading dataset from {data_path}...")
    df = pd.read_parquet(data_path)
    
    if max_samples is not None:
        df = df.head(max_samples)
    
    print(f"Loaded {len(df)} samples")
    return df


def prepare_batch_data(df: pd.DataFrame, batch_indices: List[int], 
                       tokenizer, processor) -> DataProto:
    """Prepare a batch of data for evaluation (matching training data format)."""
    batch_data = []
    
    for idx in batch_indices:
        row = df.iloc[idx]
        
        # CRITICAL: Use prompt from dataset directly (already contains full instructions)
        # The training dataset's prompt field already has the complete USER_PROMPT
        if 'prompt' in row and row['prompt'] is not None:
            # Dataset already has prompt in message format: [{"role": "user", "content": "..."}]
            prompt = row['prompt']
        else:
            # Fallback: construct from question if prompt field is missing
            # This should not happen with properly formatted training data
            question = row.get('question', '')
            prompt = [{"role": "user", "content": f"## Question\n{question}"}]
            print(f"Warning: Sample {idx} missing 'prompt' field, using fallback")
        
        # Extract other data from row
        # Note: extra_info in dataset already contains question, answer, file_name, reference_page
        extra_info = row.get('extra_info', {})
        if not extra_info:
            # Fallback: construct extra_info if missing
            extra_info = {
                'question': row.get('question', ''),
                'answer': row.get('answer', ''),
                'file_name': row.get('file_name', ''),
                'reference_page': row.get('reference_page', [])
            }
        
        images = row.get('images', [])
        data_source = row.get('data_source', 'unknown')
        
        batch_data.append({
            'prompt': prompt,
            'extra_info': extra_info,
            'images': images,
            'data_source': data_source,
            'reward_model': 'local'  # Use local reward model
        })
    
    # Tokenize prompts
    prompt_texts = [
        tokenizer.apply_chat_template(item['prompt'], tokenize=False, add_generation_prompt=True)
        for item in batch_data
    ]
    
    tokenized = tokenizer(
        prompt_texts,
        padding='longest',
        return_tensors='pt',
        add_special_tokens=False
    )
    
    # Create DataProto
    batch_dict = {
        'input_ids': tokenized['input_ids'],
        'attention_mask': tokenized['attention_mask']
    }
    
    # Create position_ids
    tensor_helper = TensorHelper(TensorConfig(pad_token_id=tokenizer.pad_token_id))
    batch_dict['position_ids'] = tensor_helper.create_position_ids(batch_dict['attention_mask'])
    
    # Prepare non-tensor batch (matching training format)
    non_tensor_batch = {
        'raw_prompt': np.array([item['prompt'] for item in batch_data], dtype=object),
        'extra_info': np.array([item['extra_info'] for item in batch_data], dtype=object),
        'data_source': np.array([item['data_source'] for item in batch_data], dtype=object),
        'reward_model': np.array([item['reward_model'] for item in batch_data], dtype=object),
        'raw_prompt_ids': np.array([tokenized['input_ids'][i].tolist() for i in range(len(batch_data))], dtype=object)
    }
    
    # Process images if processor is available (matching training data format)
    if processor is not None and any(item['images'] for item in batch_data):
        from dfar_agent.generation import process_image
        
        multi_modal_inputs_list = []
        multi_modal_data_list = []
        
        for item in batch_data:
            if item['images']:
                # Process images (resize and convert to RGB)
                images = [process_image(img) for img in item['images']]
                
                # Get prompt text for processor
                prompt_text = tokenizer.apply_chat_template(
                    item['prompt'], 
                    tokenize=False, 
                    add_generation_prompt=True
                )
                
                # Use processor to get multi_modal_inputs (pixel_values, image_grid_thw, etc.)
                model_inputs = processor(
                    text=[prompt_text], 
                    images=images, 
                    return_tensors="pt"
                )
                
                # Remove input_ids and attention_mask (already in batch_dict)
                model_inputs.pop("input_ids", None)
                model_inputs.pop("attention_mask", None)
                model_inputs.pop("second_per_grid_ts", None)  # Not used for training
                
                # Convert BatchFeature to dict
                multi_modal_inputs_list.append(dict(model_inputs))
                multi_modal_data_list.append({'image': images})
            else:
                # No images for this sample
                multi_modal_inputs_list.append({})
                multi_modal_data_list.append({'image': []})
        
        # Add to non_tensor_batch (CRITICAL: must match training format)
        non_tensor_batch['multi_modal_inputs'] = np.array(multi_modal_inputs_list, dtype=object)
        non_tensor_batch['multi_modal_data'] = np.array(multi_modal_data_list, dtype=object)
    else:
        # No processor or no images - add empty multi_modal fields
        empty_list = [{'image': []} for _ in batch_data]
        empty_inputs = [{} for _ in batch_data]
        non_tensor_batch['multi_modal_data'] = np.array(empty_list, dtype=object)
        non_tensor_batch['multi_modal_inputs'] = np.array(empty_inputs, dtype=object)
    
    return DataProto.from_dict(batch_dict, non_tensor_batch)


def initialize_vllm_workers(args, tokenizer, processor):
    """Initialize vLLM workers for generation (strictly matching training script)."""
    from verl.workers.fsdp_workers import AsyncActorRolloutRefWorker  # CRITICAL: Use Async version!
    from verl.single_controller.ray import RayWorkerGroup, RayResourcePool, RayClassWithInitArgs
    from verl.single_controller.ray.base import create_colocated_worker_cls
    from omegaconf import OmegaConf
    
    print("Initializing vLLM workers...")
    
    # Strictly match training script configuration
    # Reference: train_grpo_qwen3_vl_8b.sh
    
    # Create a complete config that includes reward_model
    # AgentLoopManager expects the full trainer config, not just actor_rollout_ref
    full_config = OmegaConf.create({
        'actor_rollout_ref': {
            'hybrid_engine': True,
            'nccl_timeout': 600,
            'model': {
                'path': args.model_path,
                'use_remove_padding': True,
                'enable_gradient_checkpointing': False,
                'use_fused_kernels': False
            },
            'actor': {
                '_target_': 'verl.workers.config.FSDPActorConfig',
                'strategy': 'fsdp',
                'rollout_n': 1,
                'ppo_mini_batch_size': args.batch_size,
                'ppo_micro_batch_size': None,  # Deprecated, use ppo_micro_batch_size_per_gpu
                'ppo_micro_batch_size_per_gpu': 1,
                'use_dynamic_bsz': False,
                'ppo_max_token_len_per_gpu': 16384,
                'clip_ratio': 0.2,
                'clip_ratio_low': 0.2,
                'clip_ratio_high': 0.2,
                'freeze_vision_tower': False,
                'policy_loss': {
                    '_target_': 'verl.workers.config.PolicyLossConfig',
                    'loss_mode': 'vanilla',
                    'clip_cov_ratio': 0.0002,
                    'clip_cov_lb': 1.0,
                    'clip_cov_ub': 5.0,
                    'kl_cov_ratio': 0.0002,
                    'ppo_kl_coef': 0.1
                },
                'clip_ratio_c': 3.0,
                'loss_agg_mode': 'token-mean',
                'loss_scale_factor': None,
                'entropy_coeff': 0.0,
                'calculate_entropy': False,
                'use_kl_loss': True,
                'use_torch_compile': False,
                'kl_loss_coef': 0.01,
                'kl_loss_type': 'low_var_kl',
                'ppo_epochs': 1,
                'shuffle': False,
                'data_loader_seed': 42,
                'grad_clip': 1.0,
                'ulysses_sequence_parallel_size': 1,
                'entropy_from_logits_with_chunking': False,
                'entropy_checkpointing': False,
                'use_remove_padding': True,
                'use_fused_kernels': False,
                'checkpoint': {
                    '_target_': 'verl.trainer.config.CheckpointConfig',
                    'save_contents': ['model', 'optimizer', 'extra'],
                    'load_contents': ['model', 'optimizer', 'extra'],
                    'async_save': False
                },
                'optim': {
                    '_target_': 'verl.workers.config.FSDPOptimizerConfig',
                    'optimizer': 'AdamW',
                    'optimizer_impl': 'torch.optim',
                    'lr': 1e-7,
                    'lr_warmup_steps': 5,
                    'lr_warmup_steps_ratio': 0.285,
                    'total_training_steps': 1,
                    'weight_decay': 0.01,
                    'betas': [0.9, 0.999],
                    'clip_grad': 1.0,
                    'min_lr_ratio': 0.0,
                    'num_cycles': 0.5,
                    'lr_scheduler_type': 'constant',
                    'warmup_style': None,
                    'override_optimizer_config': None
                },
                'profiler': {
                    '_target_': 'verl.utils.profiler.ProfilerConfig',
                    'tool': None,
                    'enable': False,
                    'all_ranks': False,
                    'ranks': [],
                    'save_path': None,
                    'tool_config': {
                        'nsys': {
                            '_target_': 'verl.utils.profiler.config.NsightToolConfig',
                            'discrete': False
                        },
                        'npu': {
                            '_target_': 'verl.utils.profiler.config.NPUToolConfig',
                            'contents': [],
                            'level': 'level0',
                            'analysis': True,
                            'discrete': False
                        },
                        'torch': {
                            '_target_': 'verl.utils.profiler.config.TorchProfilerToolConfig',
                            'step_start': 0,
                            'step_end': None
                        },
                        'torch_memory': {
                            '_target_': 'verl.utils.profiler.config.TorchMemoryToolConfig',
                            'trace_alloc_max_entries': 100000,
                            'stack_depth': 32
                        }
                    }
                },
                'router_replay': {
                    '_target_': 'verl.workers.config.RouterReplayConfig',
                    'mode': 'disabled',
                    'record_file': None,
                    'replay_file': None
                },
                'fsdp_config': {
                    '_target_': 'verl.workers.config.FSDPEngineConfig',
                    'wrap_policy': {
                        'min_num_params': 0
                    },
                    'param_offload': False,
                    'optimizer_offload': False,
                    'offload_policy': False,
                    'reshard_after_forward': True,
                    'fsdp_size': -1,
                    'forward_prefetch': False,
                    'model_dtype': 'bf16',
                    'use_orig_params': False,
                    'seed': 42,
                    'full_determinism': False,
                    'ulysses_sequence_parallel_size': 1,
                    'entropy_from_logits_with_chunking': False,
                    'use_torch_compile': False,
                    'entropy_checkpointing': False,
                    'forward_only': False,
                    'strategy': 'fsdp',
                    'dtype': 'bfloat16'
                }
            },
            'rollout': {
                '_target_': 'verl.workers.config.RolloutConfig',
                'name': 'vllm',
                'mode': 'async',  # CRITICAL: Must be 'async' not 'sync'!
                'temperature': args.temperature,
                'top_k': -1,
                'top_p': args.top_p,
                'prompt_length': args.max_prompt_length,
                'response_length': args.max_response_length,
                'dtype': 'bfloat16',
                'gpu_memory_utilization': args.gpu_memory_utilization,
                'ignore_eos': False,
                'enforce_eager': False,
                'cudagraph_capture_sizes': None,
                'free_cache_engine': False,
                'tensor_model_parallel_size': 1,
                'data_parallel_size': 1,
                'expert_parallel_size': 1,
                'pipeline_model_parallel_size': 1,
                'max_num_batched_tokens': 8192,
                'max_model_len': args.max_model_len,
                'max_num_seqs': 1024,
                'enable_chunked_prefill': False,
                'enable_prefix_caching': False,
                'load_format': 'dummy',
                'log_prob_micro_batch_size': None,  # Required field!
                'log_prob_micro_batch_size_per_gpu': 1,
                'log_prob_use_dynamic_bsz': False,
                'log_prob_max_token_len_per_gpu': 16384,
                'disable_log_stats': True,
                'do_sample': True,
                'n': 1,
                'n_agent': args.n_agent,
                'over_sample_rate': 0,
                'multi_stage_wake_up': False,
                'engine_kwargs': {
                    'vllm': {},
                    'sglang': {}
                },
                'layered_summon': False,
                'val_kwargs': {
                    '_target_': 'verl.workers.config.SamplingConfig',
                    'top_k': -1,
                    'top_p': 1.0,
                    'temperature': 0,
                    'n': 1,
                    'do_sample': True
                },
                'multi_turn': {
                    '_target_': 'verl.workers.config.MultiTurnConfig',
                    'enable': False,
                    'max_assistant_turns': None,
                    'tool_config_path': None,
                    'max_user_turns': None,
                    'max_parallel_calls': 1,
                    'max_tool_response_length': 256,
                    'tool_response_truncate_side': 'middle',
                    'interaction_config_path': None,
                    'use_inference_chat_template': False,
                    'tokenization_sanity_check_mode': 'strict',
                    'format': 'hermes',
                    'num_repeat_rollouts': None
                },
                'calculate_log_probs': False,
                'agent': {
                    '_target_': 'verl.workers.config.AgentLoopConfig',
                    'num_workers': min(args.batch_size, 8),  # CRITICAL: Must divide batch_size evenly!
                    'default_agent_loop': 'single_turn_agent',
                    'agent_loop_config_path': None,
                    'custom_async_server': {
                        '_target_': 'verl.workers.config.CustomAsyncServerConfig',
                        'path': None,
                        'name': None
                    }
                },
                'update_weights_bucket_megabytes': 512,
                'trace': {
                    '_target_': 'verl.workers.config.TraceConfig',
                    'backend': None,
                    'token2text': False,
                    'max_samples_per_step_per_worker': None
                },
                'skip_rollout': False,
                'skip_dump_dir': '/tmp/rollout_dump',
                'skip_tokenizer_init': True,
                'enable_rollout_routing_replay': False,
                'profiler': {
                    '_target_': 'verl.utils.profiler.ProfilerConfig',
                    'tool': None,
                    'enable': False,
                    'all_ranks': False,
                    'ranks': [],
                    'save_path': None,
                    'tool_config': {
                        'nsys': {
                            '_target_': 'verl.utils.profiler.config.NsightToolConfig',
                            'discrete': False
                        },
                        'npu': {
                            '_target_': 'verl.utils.profiler.config.NPUToolConfig',
                            'contents': [],
                            'level': 'level0',
                            'analysis': True,
                            'discrete': False
                        },
                        'torch': {
                            '_target_': 'verl.utils.profiler.config.TorchProfilerToolConfig',
                            'step_start': 0,
                            'step_end': None
                        },
                        'torch_memory': {
                            '_target_': 'verl.utils.profiler.config.TorchMemoryToolConfig',
                            'trace_alloc_max_entries': 100000,
                            'stack_depth': 32
                        }
                    }
                },
                'prometheus': {
                    '_target_': 'verl.workers.config.PrometheusConfig',
                    'enable': False,
                    'port': 9090,
                    'file': '/tmp/ray/session_latest/metrics/prometheus/prometheus.yml',
                    'served_model_name': args.model_path
                }
            },
            'ref': {
                'log_prob_micro_batch_size_per_gpu': 1,
                'fsdp_config': {
                    'param_offload': False,
                    'fsdp_size': -1
                }
            }
        },
        # Add reward_model configuration (required by AgentLoopManager)
        'reward_model': {
            'enable': False,  # We don't use AgentLoopManager's reward model
            'enable_resource_pool': False,  # Disable resource pool for reward model
            'reward_manager': 'rm',
            'use_local_rm': True,
            'local_rm_path': args.local_rm_path,
            'local_rm_device': args.local_rm_device,
            'use_reward_loop': False,  # CRITICAL: Must be present for AgentLoopManager initialization
        },
        # Add data configuration (required by SingleTurnAgentLoop)
        'data': {
            'train_files': None,
            'val_files': None,
            'train_batch_size': args.batch_size,
            'max_prompt_length': args.max_prompt_length,
            'max_response_length': args.max_response_length,
            'apply_chat_template_kwargs': {},  # Additional kwargs for chat template
        },
        # Add trainer configuration (required by AgentLoopManager._initialize_llm_servers)
        'trainer': {
            'n_gpus_per_node': args.n_gpus,  # Number of GPUs per node
            'nnodes': 1,  # Single node for evaluation
            'project_name': 'dfar_eval',  # Project name for tracing
            'experiment_name': f'eval_{args.model_path.split("/")[-1]}',  # Experiment name
        }
    })
    
    # Extract actor_rollout_ref config for worker initialization
    config = full_config.actor_rollout_ref
    
    # Create resource pool (matching training script)
    resource_pool = RayResourcePool(
        process_on_nodes=[args.n_gpus],
        use_gpu=True,
        max_colocate_count=1,
        name_prefix='eval_pool'
    )
    
    # Create RayClassWithInitArgs (matching training script)
    actor_rollout_cls = RayClassWithInitArgs(
        cls=ray.remote(AsyncActorRolloutRefWorker),  # CRITICAL: Use Async version!
        config=config,  # Use actor_rollout_ref config for worker
        role='actor_rollout'
    )
    
    # Create colocated worker class (matching training script)
    class_dict = {'actor_rollout': actor_rollout_cls}
    worker_dict_cls = create_colocated_worker_cls(class_dict=class_dict)
    
    # Create worker group (matching training script)
    wg_dict = RayWorkerGroup(
        resource_pool=resource_pool,
        ray_cls_with_init=worker_dict_cls
    )
    
    # Spawn worker group
    spawn_wg = wg_dict.spawn(prefix_set=class_dict.keys())
    actor_rollout_wg = spawn_wg['actor_rollout']
    
    # Initialize model
    actor_rollout_wg.init_model()
    
    # CRITICAL: For async mode, we need to initialize AgentLoopManager
    # This initializes the vLLM async engine properly
    if full_config.actor_rollout_ref.rollout.mode == "async":
        from verl.experimental.agent_loop import AgentLoopManager
        
        print("Initializing AgentLoopManager for async vLLM engine...")
        async_rollout_manager = AgentLoopManager(
            config=full_config,  # Pass full config with reward_model
            worker_group=actor_rollout_wg,
            rm_resource_pool=None,  # DFAR uses its own reward manager
        )
        print("AgentLoopManager initialized successfully")
        
        # Return the async manager instead of the worker group
        return async_rollout_manager
    
    print(f"Initialized vLLM workers successfully")
    
    return actor_rollout_wg


def evaluate_batch(generation_manager: LLMGenerationManager,
                  batch: DataProto,
                  tokenizer,
                  reward_model: LocalRewardModel) -> Dict[str, Any]:
    """Evaluate a single batch using the agent generation loop."""
    
    # Set meta_info for generation (matching training script)
    batch.meta_info = {
        'eos_token_id': tokenizer.eos_token_id,
        'pad_token_id': tokenizer.pad_token_id,
        'recompute_log_prob': False,
        'do_sample': True,
        'validate': True,  # Set to True for evaluation mode
    }
    
    # Run agent generation loop
    print("  Running agent generation loop...")
    first_input_ids = batch.batch['input_ids'].clone().long()
    output = generation_manager.run_llm_loop(
        gen_batch=batch,
        initial_input_ids=first_input_ids
    )
    
    # Extract responses
    responses = output.batch['responses']
    responses_str = tokenizer.batch_decode(responses, skip_special_tokens=True)
    
    # Extract answers from responses
    answers = [extract_answer_from_response(resp) for resp in responses_str]
    
    # Extract retrieved images and convert to page identifiers (hash_pagenum format)
    retrieved_pages_list = []
    if 'retrievaled_images' in output.non_tensor_batch:
        for retrieved_images in output.non_tensor_batch['retrievaled_images']:
            # Extract page identifiers from image paths
            # Format: ./search_engine/corpus/img/hash_pagenum.jpg -> hash_pagenum
            pages = []
            if retrieved_images:
                for img_path in retrieved_images:
                    # Extract basename and remove .jpg extension
                    # Example: 054adbf8327de7348cba0375cbaea22cb7f80813_4.jpg -> 054adbf8327de7348cba0375cbaea22cb7f80813_4
                    import os
                    basename = os.path.basename(img_path.rstrip('/')).split(".jpg")[0]
                    pages.append(basename)
            retrieved_pages_list.append(pages)
    else:
        # No retrieved images available
        retrieved_pages_list = [[] for _ in range(len(answers))]
    
    # Extract action statistics (tool call counts)
    action_stats_list = []
    if 'action_stats' in output.non_tensor_batch:
        action_stats_list = output.non_tensor_batch['action_stats']
    else:
        # No action stats available - use empty dicts
        action_stats_list = [{} for _ in range(len(answers))]
    
    # Compute rewards
    print("  Computing rewards...")
    rewards = []
    for i in range(len(answers)):
        extra_info = output.non_tensor_batch['extra_info'][i]
        
        # Convert extra_info to dict if it's a numpy object or other type
        if not isinstance(extra_info, dict):
            if hasattr(extra_info, 'item'):  # numpy scalar
                extra_info = {}
            elif hasattr(extra_info, '__dict__'):
                extra_info = vars(extra_info)
            else:
                extra_info = {}
        
        query = extra_info.get('question', '')
        reference = extra_info.get('answer', '')
        generated = answers[i]
        
        score = reward_model.score(query, generated, reference)
        rewards.append(score)
        
        print(f"    Sample {i}: reward={score:.4f}, success={1 if score > 0.5 else 0}")
    
    # Compute success (reward > 0.5)
    successes = [1 if r > 0.5 else 0 for r in rewards]
    
    # Collect sample details for JSON output
    sample_details = []
    for i in range(len(answers)):
        extra_info = output.non_tensor_batch['extra_info'][i]
        query = extra_info.get('question', '')
        reference = extra_info.get('answer', '')
        generated = answers[i]
        score = rewards[i]
        sample_details.append({
            'sample_id': i,
            'query': query,
            'generated': generated,
            'reference': reference,
            'score': float(score)
        })
    
    return {
        'responses': responses_str,
        'answers': answers,
        'rewards': rewards,
        'successes': successes,
        'extra_info': output.non_tensor_batch['extra_info'],
        'retrieved_pages': retrieved_pages_list,
        'action_stats': action_stats_list,  # 新增：工具调用统计
        'sample_details': sample_details  # 新增：样本详细信息
    }


def main():
    args = parse_args()
    
    # If base_model_path is not specified, use model_path for both
    if args.base_model_path is None:
        args.base_model_path = args.model_path

    # API key fallback from env
    if args.use_api and not args.api_key:
        args.api_key = os.environ.get("API_KEY")

    # Resolve the actual model path for vLLM (may be checkpoint)
    if args.checkpoint_dir:
        model_path = resolve_model_path(args.base_model_path, args.checkpoint_dir, args.checkpoint_step)
    else:
        model_path = args.model_path
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Save configuration
    config_path = os.path.join(args.output_dir, 'eval_config.json')
    with open(config_path, 'w') as f:
        json.dump(vars(args), f, indent=2)
    print(f"Saved configuration to {config_path}")
    
    # Initialize Ray (only needed for local vLLM)
    if not args.use_api and not ray.is_initialized():
        print("Initializing Ray...")
        vllm_use_v1 = os.environ.get('VLLM_USE_V1', '1')
        vllm_attention_backend = os.environ.get('VLLM_ATTENTION_BACKEND', 'TRITON_ATTN')
        
        ray.init(
            include_dashboard=False,  # Disable dashboard to avoid port conflicts
            runtime_env={
                'env_vars': {
                    'TOKENIZERS_PARALLELISM': 'true',
                    'NCCL_DEBUG': 'WARN',
                    'VLLM_LOGGING_LEVEL': 'WARN',
                    'VLLM_USE_V1': vllm_use_v1,
                    'VLLM_ATTENTION_BACKEND': vllm_attention_backend,
                }
            }
        )
        print("Ray initialized")
    
    # Load tokenizer and processor from base model
    print(f"Loading tokenizer and processor from {args.base_model_path}...")
    tokenizer = hf_tokenizer(args.base_model_path)
    processor = hf_processor(args.base_model_path, use_fast=True)
    
    # Load reward model
    reward_model = LocalRewardModel(args.local_rm_path, args.local_rm_device)
    
    # Update args.model_path to use the resolved model path for vLLM initialization
    args.model_path = model_path
    
    if args.use_api:
        if not args.api_base_url or not args.api_model or not args.api_key:
            raise ValueError("use_api requires api_base_url, api_model, and api_key (or API_KEY env var)")
        print(f"Using API model: {args.api_model} @ {args.api_base_url}")
        actor_rollout_wg = ApiActorRollout(
            tokenizer=tokenizer,
            base_url=args.api_base_url,
            api_key=args.api_key,
            model=args.api_model,
            temperature=args.temperature,
            top_p=args.top_p,
            max_tokens=args.max_response_length,
            timeout=args.api_timeout,
            max_retries=args.api_max_retries,
        )
    else:
        print(f"Using model for vLLM: {args.model_path}")
        print(f"Using base model for tokenizer/processor: {args.base_model_path}")
        # Initialize vLLM workers
        actor_rollout_wg = initialize_vllm_workers(args, tokenizer, processor)
    
    # Initialize generation manager
    print("Initializing generation manager...")
    gen_config = GenerationConfig(
        max_turns=args.max_turns,
        max_prompt_length=args.max_prompt_length,
        num_gpus=args.n_gpus,
        n_agent=args.n_agent,
        search_url=args.search_url,
        max_model_len=args.max_model_len,
        first_turn_top_k=args.first_turn_top_k
    )
    
    generation_manager = LLMGenerationManager(
        processor=processor,
        actor_rollout_wg=actor_rollout_wg,
        config=gen_config,
        is_validation=True  # Set to True for evaluation mode
    )
    
    # Load dataset
    df = load_dataset(args.eval_data, args.max_samples)
    
    # Evaluation loop
    all_results = []
    all_sample_details = []  # 累积所有批次的样本详情
    total_samples = len(df)
    num_batches = (total_samples + args.batch_size - 1) // args.batch_size
    
    print(f"\n{'='*60}")
    print(f"Starting evaluation on {total_samples} samples")
    print(f"Batch size: {args.batch_size}, Number of batches: {num_batches}")
    print(f"{'='*60}\n")
    
    for batch_idx in tqdm(range(num_batches), desc="Evaluating batches"):
        start_idx = batch_idx * args.batch_size
        end_idx = min(start_idx + args.batch_size, total_samples)
        batch_indices = list(range(start_idx, end_idx))
        
        print(f"\nBatch {batch_idx + 1}/{num_batches}: samples {start_idx}-{end_idx-1}")
        
        # Prepare batch
        batch = prepare_batch_data(df, batch_indices, tokenizer, processor)
        
        # Evaluate batch
        try:
            batch_results = evaluate_batch(generation_manager, batch, tokenizer, reward_model)
            
            # 累积样本详情
            if 'sample_details' in batch_results:
                all_sample_details.extend(batch_results['sample_details'])
            
            # Store results
            for i, idx in enumerate(batch_indices):
                row = df.iloc[idx]
                extra_info = batch_results['extra_info'][i]
                
                extra_info = normalize_extra_info(extra_info)
                
                # Extract fields from extra_info
                question = str(extra_info.get('question') or '')
                reference_answer = str(extra_info.get('answer') or '')
                file_name = str(extra_info.get('file_name') or '')
                query_type = str(
                    extra_info.get('query_type')
                    or extra_info.get('reason_type')
                    or row.get('query_type')
                    or row.get('reason_type')
                    or ''
                )
                source_type = str(
                    extra_info.get('source_type')
                    or extra_info.get('content_type')
                    or row.get('source_type')
                    or row.get('content_type')
                    or ''
                )
                
                # Convert reference_page to hash_pagenum format
                reference_page_raw = extra_info.get('reference_page', []) if extra_info else []
                if hasattr(reference_page_raw, 'tolist'):
                    reference_page_raw = reference_page_raw.tolist()
                elif not isinstance(reference_page_raw, list):
                    reference_page_raw = [reference_page_raw] if reference_page_raw is not None else []
                
                # Format: file_hash_pagenum (e.g., "03c7d62afbcc088cad1c810c09a71df29a29c968_4")
                file_hash = file_name.split(".pdf")[0] if file_name else ""
                reference_page = [f"{file_hash}_{page}" for page in reference_page_raw] if file_hash else []
                
                # Get retrieved pages for this sample (already in hash_pagenum format)
                retrieved_pages = convert_to_json_serializable(
                    batch_results['retrieved_pages'][i] if i < len(batch_results['retrieved_pages']) else []
                )
                
                # Get tool call statistics for this sample
                tool_call_stats = convert_to_json_serializable(
                    batch_results['action_stats'][i] if i < len(batch_results['action_stats']) else {}
                )
                
                all_results.append({
                    'sample_id': int(idx),
                    'question': question,
                    'reference_answer': reference_answer,
                    'reference_page': reference_page,
                    'retrieved_pages': retrieved_pages,
                    'file_name': file_name,
                    'query_type': query_type,
                    'source_type': source_type,
                    'generated_answer': batch_results['answers'][i],
                    'full_response': batch_results['responses'][i][:500],  # Truncate for storage
                    'reward': float(batch_results['rewards'][i]),
                    'success': int(batch_results['successes'][i]),
                    'tool_call_stats': tool_call_stats,  # 新增：工具调用统计
                    'raw_extra_info': convert_to_json_serializable(extra_info)
                })
        except Exception as e:
            print(f"Error evaluating batch {batch_idx + 1}: {e}")
            import traceback
            traceback.print_exc()
            
            # Store error results
            for idx in batch_indices:
                row = df.iloc[idx]
                # Try to extract extra_info from row if available
                extra_info = row.get('extra_info', {})
                
                extra_info = normalize_extra_info(extra_info)
                
                # Extract fields from extra_info
                question = str(extra_info.get('question', '')) if extra_info else ''
                reference_answer = str(extra_info.get('answer', '')) if extra_info else ''
                file_name = str(extra_info.get('file_name', '')) if extra_info else ''
                query_type_raw = extra_info.get('query_type') or extra_info.get('reason_type') or ''
                source_type = str(extra_info.get('source_type') or extra_info.get('content_type') or '') if extra_info else ''
                query_type = normalize_query_type(query_type_raw)
                
                # Convert reference_page to hash_pagenum format
                reference_page_raw = extra_info.get('reference_page', []) if extra_info else []
                if hasattr(reference_page_raw, 'tolist'):
                    reference_page_raw = reference_page_raw.tolist()
                elif not isinstance(reference_page_raw, list):
                    reference_page_raw = [reference_page_raw] if reference_page_raw is not None else []
                
                file_hash = file_name.split(".pdf")[0] if file_name else ""
                reference_page = [f"{file_hash}_{page}" for page in reference_page_raw] if file_hash else []
                
                all_results.append({
                    'sample_id': int(idx),
                    'question': question,
                    'reference_answer': reference_answer,
                    'reference_page': reference_page,
                    'retrieved_pages': [],
                    'file_name': file_name,
                    'query_type': query_type,
                    'source_type': source_type,
                    'generated_answer': '',
                    'full_response': f'Error: {str(e)}',
                    'reward': 0.0,
                    'success': 0,
                    'tool_call_stats': {},  # 新增：错误情况下使用空字典
                    'error': str(e)
                })
    
    # Save results
    results_path = os.path.join(args.output_dir, 'results.json')
    with open(results_path, 'w') as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved detailed results to {results_path}")
    
    # Compute and save metrics
    rewards = [r['reward'] for r in all_results]
    successes = [r['success'] for r in all_results]
    
    # Compute retrieval hit rate
    retrieval_hits = []
    for result in all_results:
        retrieved_pages = result.get('retrieved_pages', [])
        reference_page = result.get('reference_page', [])
        
        # Check if retrieved_pages contains any reference_page
        # Both are in hash_pagenum format (e.g., "file_hash_4")
        if retrieved_pages and reference_page:
            # Use set intersection to check if any reference page was retrieved
            hit = bool(set(retrieved_pages) & set(reference_page))
            retrieval_hits.append(1 if hit else 0)
        elif not reference_page:
            # Skip samples without reference pages
            continue
        else:
            # No pages retrieved but reference exists
            retrieval_hits.append(0)

    dataset_name = Path(args.eval_data).stem.lower()
    
    metrics = {
        'total_samples': len(all_results),
        'mean_reward': float(np.mean(rewards)),
        'std_reward': float(np.std(rewards)),
        'success_rate': float(np.mean(successes)),
        'num_successes': int(np.sum(successes)),
        'evaluation_time': datetime.now().isoformat(),
        'config': {
            'model_path': args.model_path,
            'max_turns': args.max_turns,
            'batch_size': args.batch_size,
            'n_gpus': args.n_gpus
        }
    }

    # Dataset-specific success rates
    if 'vidoseek' in dataset_name or 'slidevqa' in dataset_name:
        query_types = ['single_hop', 'multi_hop']
        per_type = {}
        for qt in query_types:
            subset = [r['success'] for r in all_results if r.get('query_type') == qt]
            per_type[qt] = {
                'count': len(subset),
                'success_rate': float(np.mean(subset)) if subset else None
            }
        metrics['success_rate_by_query_type'] = per_type

    if 'mmlongdoc' in dataset_name or 'mmlongbench' in dataset_name:
        source_types = ['Text', 'Table', 'Chart', 'Figure', 'Layout']
        per_source = {}
        for st in source_types:
            # Note: source_type can be multi-value joined by '####' (e.g., "Text####Table")
            subset = [r['success'] for r in all_results if st in str(r.get('source_type', '')).split('####')]
            per_source[st] = {
                'count': len(subset),
                'success_rate': float(np.mean(subset)) if subset else None
            }
        metrics['success_rate_by_source_type'] = per_source
    
    # Add retrieval metrics if available
    if retrieval_hits:
        metrics['retrieval_hit_rate'] = float(np.mean(retrieval_hits))
        metrics['num_retrieval_hits'] = int(np.sum(retrieval_hits))
        metrics['num_retrieval_misses'] = len(retrieval_hits) - int(np.sum(retrieval_hits))
    else:
        metrics['retrieval_hit_rate'] = None
        metrics['num_retrieval_hits'] = None
        metrics['num_retrieval_misses'] = None
    
    # Compute aggregate tool usage statistics
    aggregate_tool_stats = {}
    tool_types = ['search', 'crop', 'ocr', 'answer', 'invalid']
    
    for tool_type in tool_types:
        counts = []
        for result in all_results:
            tool_stats = result.get('tool_call_stats', {})
            counts.append(tool_stats.get(tool_type, 0))
        
        if counts:
            aggregate_tool_stats[tool_type] = {
                'total': int(sum(counts)),
                'mean': float(np.mean(counts)),
                'std': float(np.std(counts)),
                'min': int(min(counts)),
                'max': int(max(counts))
            }
    
    # Add aggregate tool stats to metrics
    metrics['aggregate_tool_stats'] = aggregate_tool_stats
    
    metrics_path = os.path.join(args.output_dir, 'metrics.json')
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=2)
    
    # 保存所有样本详情到 JSON 文件
    if all_sample_details:
        sample_details_path = os.path.join(args.output_dir, 'sample_details.json')
        with open(sample_details_path, 'w', encoding='utf-8') as f:
            json.dump(all_sample_details, f, ensure_ascii=False, indent=2)
        print(f"Sample details saved to {sample_details_path} ({len(all_sample_details)} samples)")
    
    print(f"\n{'='*60}")
    print("Evaluation Metrics:")
    print(f"{'='*60}")
    print(f"Total Samples: {metrics['total_samples']}")
    print(f"Mean Reward: {metrics['mean_reward']:.4f} ± {metrics['std_reward']:.4f}")
    print(f"Success Rate (reward > 0.5): {metrics['success_rate']:.2%}")
    print(f"Number of Successes: {metrics['num_successes']}/{metrics['total_samples']}")
    
    # Display retrieval metrics if available
    if metrics['retrieval_hit_rate'] is not None:
        print(f"Retrieval Hit Rate: {metrics['retrieval_hit_rate']:.2%}")
        print(f"Retrieval Hits: {metrics['num_retrieval_hits']}/{metrics['num_retrieval_hits'] + metrics['num_retrieval_misses']}")
    
    print(f"{'='*60}")
    print(f"\nMetrics saved to {metrics_path}")
    
    print(f"\nEvaluation complete! All results saved to {args.output_dir}")
    
    # Shutdown Ray
    if not args.use_api:
        ray.shutdown()


if __name__ == "__main__":
    main()