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
Curriculum Learning Scheduler for Progressive Reward Weighting.

This module implements a sigmoid-based scheduling strategy for dynamically adjusting
reward component weights during training across three phases:
- Early phase (progress < tau1): Focus on format correctness and basic retrieval
- Mid phase (tau1 <= progress < tau2): Shift to model evaluation quality
- Late phase (progress >= tau2): Emphasize tool usage and fine-tuning

The transition between phases is smooth, controlled by sigmoid functions with
adjustable steepness parameter k.
"""

import numpy as np
from typing import Dict, Tuple, Optional
from dataclasses import dataclass


@dataclass
class CurriculumWeights:
    """Container for reward component weights at a given training progress."""
    model: float      # Weight for model evaluation score (RM score)
    format: float     # Weight for format correctness score
    tools: float      # Weight for tool usage score
    ndcg: float       # Weight for retrieval quality (nDCG)
    
    def to_dict(self) -> Dict[str, float]:
        return {
            'model': self.model,
            'format': self.format,
            'tools': self.tools,
            'ndcg': self.ndcg
        }


@dataclass
class StageWeights:
    """Anchor weights for three training stages."""
    w0: CurriculumWeights  # Early stage anchor
    w1: CurriculumWeights  # Mid stage anchor
    w2: CurriculumWeights  # Late stage anchor


class CurriculumScheduler:
    """
    Sigmoid-based curriculum learning scheduler for reward weight scheduling.
    
    This scheduler implements a two-transition sigmoid interpolation strategy:
    - From early stage (w0) to mid stage (w1) around progress = tau1
    - From mid stage (w1) to late stage (w2) around progress = tau2
    
    The transition smoothness is controlled by parameter k (steepness).
    
    Attributes:
        tau1: First transition point (default: 0.25)
        tau2: Second transition point (default: 0.80)
        k: Sigmoid steepness parameter (default: 12)
        stage_weights: Anchor weights for three stages
    """
    
    def __init__(
        self,
        tau1: float = 0.25,
        tau2: float = 0.80,
        k: float = 12.0,
        w0_model: float = 0.50,
        w0_format: float = 0.20,
        w0_tools: float = 0.10,
        w0_ndcg: float = 0.20,
        w1_model: float = 0.70,
        w1_format: float = 0.10,
        w1_tools: float = 0.10,
        w1_ndcg: float = 0.10,
        w2_model: float = 0.70,
        w2_format: float = 0.10,
        w2_tools: float = 0.15,
        w2_ndcg: float = 0.05,
    ):
        """
        Initialize the curriculum scheduler.
        
        Args:
            tau1: First transition point (early -> mid), default 0.25
            tau2: Second transition point (mid -> late), default 0.80
            k: Sigmoid steepness, higher = sharper transition, default 12
            w0_*: Early stage anchor weights
            w1_*: Mid stage anchor weights
            w2_*: Late stage anchor weights
        """
        self.tau1 = tau1
        self.tau2 = tau2
        self.k = k
        
        self.stage_weights = StageWeights(
            w0=CurriculumWeights(
                model=w0_model,
                format=w0_format,
                tools=w0_tools,
                ndcg=w0_ndcg
            ),
            w1=CurriculumWeights(
                model=w1_model,
                format=w1_format,
                tools=w1_tools,
                ndcg=w1_ndcg
            ),
            w2=CurriculumWeights(
                model=w2_model,
                format=w2_format,
                tools=w2_tools,
                ndcg=w2_ndcg
            )
        )
        
        # Validate that weights sum to 1
        self._validate_weights()
    
    def _validate_weights(self) -> None:
        """Validate that all stage weights sum to 1.0 (within tolerance)."""
        for stage_name, weights in [('w0', self.stage_weights.w0),
                                     ('w1', self.stage_weights.w1),
                                     ('w2', self.stage_weights.w2)]:
            total = weights.model + weights.format + weights.tools + weights.ndcg
            if not np.isclose(total, 1.0, atol=1e-6):
                raise ValueError(
                    f"{stage_name} weights must sum to 1.0, got {total:.4f}. "
                    f"(model={weights.model}, format={weights.format}, "
                    f"tools={weights.tools}, ndcg={weights.ndcg})"
                )
    
    def _sigmoid(self, x: float, center: float, k: float) -> float:
        """
        Compute sigmoid function centered at `center` with steepness `k`.
        
        The sigmoid function is: σ(x) = 1 / (1 + exp(-k * (x - center)))
        
        Args:
            x: Input value (training progress)
            center: Center point of the sigmoid transition
            k: Steepness parameter
            
        Returns:
            Sigmoid value in range (0, 1)
        """
        return 1.0 / (1.0 + np.exp(-k * (x - center)))
    
    def _interpolate_weight(
        self,
        progress: float,
        w_early: float,
        w_mid: float,
        w_late: float
    ) -> float:
        """
        Interpolate a single weight component across three stages.
        
        Uses sigmoid-based blending:
        - w(progress) = (1-σ1) * w_early + (σ1-σ2) * w_mid + σ2 * w_late
        where σ1 = sigmoid(progress, tau1, k) and σ2 = sigmoid(progress, tau2, k)
        
        Args:
            progress: Current training progress in [0, 1]
            w_early: Early stage anchor weight
            w_mid: Mid stage anchor weight
            w_late: Late stage anchor weight
            
        Returns:
            Interpolated weight for the component
        """
        # Compute sigmoid values for both transitions
        sig1 = self._sigmoid(progress, self.tau1, self.k)
        sig2 = self._sigmoid(progress, self.tau2, self.k)
        
        # Three-stage interpolation
        # (1 - sig1): weight for early stage (decreases as progress increases)
        # (sig1 - sig2): weight for mid stage (peaks around tau1 to tau2)
        # sig2: weight for late stage (increases as progress increases)
        weight = (1 - sig1) * w_early + (sig1 - sig2) * w_mid + sig2 * w_late
        
        return weight
    
    def get_weights(self, progress: float) -> CurriculumWeights:
        """
        Get reward component weights for a given training progress.
        
        Args:
            progress: Training progress in [0, 1], where:
                      - 0 = start of training
                      - 1 = end of training
                      
        Returns:
            CurriculumWeights object with interpolated weights
            
        Example:
            >>> scheduler = CurriculumScheduler()
            >>> weights = scheduler.get_weights(0.1)  # Early training
            >>> weights.model  # ~0.50 (early stage emphasis)
        """
        # Clamp progress to [0, 1]
        progress = np.clip(progress, 0.0, 1.0)
        
        # Interpolate each component
        model = self._interpolate_weight(
            progress,
            self.stage_weights.w0.model,
            self.stage_weights.w1.model,
            self.stage_weights.w2.model
        )
        
        format_weight = self._interpolate_weight(
            progress,
            self.stage_weights.w0.format,
            self.stage_weights.w1.format,
            self.stage_weights.w2.format
        )
        
        tools = self._interpolate_weight(
            progress,
            self.stage_weights.w0.tools,
            self.stage_weights.w1.tools,
            self.stage_weights.w2.tools
        )
        
        ndcg = self._interpolate_weight(
            progress,
            self.stage_weights.w0.ndcg,
            self.stage_weights.w1.ndcg,
            self.stage_weights.w2.ndcg
        )
        
        # Normalize to ensure sum = 1.0 (handle floating point errors)
        total = model + format_weight + tools + ndcg
        if not np.isclose(total, 1.0, atol=1e-6):
            model /= total
            format_weight /= total
            tools /= total
            ndcg /= total
        
        return CurriculumWeights(
            model=model,
            format=format_weight,
            tools=tools,
            ndcg=ndcg
        )
    
    def get_stage_info(self, progress: float) -> Tuple[str, float]:
        """
        Get the current training stage name and confidence.
        
        Args:
            progress: Training progress in [0, 1]
            
        Returns:
            Tuple of (stage_name, confidence) where:
            - stage_name: 'early', 'mid', or 'late'
            - confidence: How strongly in this stage (0.5 to 1.0)
        """
        sig1 = self._sigmoid(progress, self.tau1, self.k)
        sig2 = self._sigmoid(progress, self.tau2, self.k)
        
        # Determine dominant stage
        early_weight = 1 - sig1
        mid_weight = sig1 - sig2
        late_weight = sig2
        
        weights = [
            ('early', early_weight),
            ('mid', mid_weight),
            ('late', late_weight)
        ]
        
        # Find the stage with highest weight
        stage, confidence = max(weights, key=lambda x: x[1])
        
        # Normalize confidence to [0.5, 1.0] range for interpretability
        # (since max of 3 weights is always >= 1/3)
        confidence = 0.5 + 0.5 * confidence
        
        return stage, confidence
    
    def log_schedule(self, n_points: int = 20) -> str:
        """
        Generate a log message showing the weight schedule across training.
        
        Args:
            n_points: Number of points to sample
            
        Returns:
            Formatted string showing weight progression
        """
        lines = []
        lines.append("Curriculum Learning Weight Schedule:")
        lines.append("=" * 80)
        lines.append(f"{'Progress':>10} | {'Stage':>8} | {'Model':>8} | {'Format':>8} | {'Tools':>8} | {'nDCG':>8}")
        lines.append("-" * 80)
        
        for i in range(n_points + 1):
            progress = i / n_points
            weights = self.get_weights(progress)
            stage, _ = self.get_stage_info(progress)
            
            lines.append(
                f"{progress:>10.2f} | {stage:>8} | "
                f"{weights.model:>8.3f} | {weights.format:>8.3f} | "
                f"{weights.tools:>8.3f} | {weights.ndcg:>8.3f}"
            )
        
        lines.append("=" * 80)
        return "\n".join(lines)


def create_scheduler_from_config(config: dict) -> CurriculumScheduler:
    """
    Create a CurriculumScheduler from a configuration dictionary.
    
    Args:
        config: Dictionary with curriculum learning parameters
                Expected structure:
                {
                    'tau1': float,
                    'tau2': float,
                    'k': float,
                    'w0': {'model': float, 'format': float, 'tools': float, 'ndcg': float},
                    'w1': {...},
                    'w2': {...}
                }
                
    Returns:
        Configured CurriculumScheduler instance
    """
    if not config:
        # Return default scheduler if no config provided
        return CurriculumScheduler()
    
    return CurriculumScheduler(
        tau1=config.get('tau1', 0.25),
        tau2=config.get('tau2', 0.80),
        k=config.get('k', 12.0),
        w0_model=config.get('w0', {}).get('model', 0.50),
        w0_format=config.get('w0', {}).get('format', 0.20),
        w0_tools=config.get('w0', {}).get('tools', 0.10),
        w0_ndcg=config.get('w0', {}).get('ndcg', 0.20),
        w1_model=config.get('w1', {}).get('model', 0.70),
        w1_format=config.get('w1', {}).get('format', 0.10),
        w1_tools=config.get('w1', {}).get('tools', 0.10),
        w1_ndcg=config.get('w1', {}).get('ndcg', 0.10),
        w2_model=config.get('w2', {}).get('model', 0.70),
        w2_format=config.get('w2', {}).get('format', 0.10),
        w2_tools=config.get('w2', {}).get('tools', 0.15),
        w2_ndcg=config.get('w2', {}).get('ndcg', 0.05),
    )
