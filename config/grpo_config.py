"""
GRPO (Group Relative Policy Optimization) Training Configuration

This configuration file contains all hyperparameters and settings for training
a reasoning model using GRPO with Tunix.
"""

from dataclasses import dataclass, field
from typing import Optional, List


@dataclass
class GRPOConfig:
    """Configuration for GRPO training."""
    
    # Model Configuration
    model_name: str = "google/gemma-2-2b"  # or "google/gemma-3-1b"
    model_revision: Optional[str] = None
    load_in_8bit: bool = False  # Use 8-bit quantization
    use_flash_attention: bool = True
    
    # Generation Configuration
    max_new_tokens: int = 512  # Max tokens for reasoning + answer
    temperature: float = 0.7
    top_p: float = 0.9
    top_k: int = 50
    do_sample: bool = True
    num_beams: int = 1
    
    # GRPO Specific
    num_samples_per_prompt: int = 4  # Number of outputs to sample per prompt
    group_size: int = 4  # Size of groups for relative comparison
    
    # Training Hyperparameters
    learning_rate: float = 1e-5
    batch_size: int = 8  # Per device batch size
    gradient_accumulation_steps: int = 4
    num_train_epochs: int = 3
    max_steps: int = -1  # -1 means use num_train_epochs
    warmup_steps: int = 100
    warmup_ratio: float = 0.1
    
    # Optimization
    optimizer: str = "adamw"
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    adam_beta1: float = 0.9
    adam_beta2: float = 0.999
    adam_epsilon: float = 1e-8
    
    # RL Specific
    kl_coefficient: float = 0.1  # KL divergence penalty
    clip_range: float = 0.2  # PPO-style clipping
    value_loss_coefficient: float = 0.5
    entropy_coefficient: float = 0.01
    gamma: float = 1.0  # Discount factor (1.0 for single-step)
    
    # Reward Function Weights
    reward_format_weight: float = 0.2  # Format compliance
    reward_reasoning_weight: float = 0.4  # Reasoning quality
    reward_correctness_weight: float = 0.3  # Answer correctness
    reward_conciseness_weight: float = 0.1  # Conciseness
    
    # Data Configuration
    train_dataset_path: str = "data/processed/train.jsonl"
    eval_dataset_path: str = "data/processed/eval.jsonl"
    max_train_samples: Optional[int] = None
    max_eval_samples: Optional[int] = 1000
    
    # Checkpointing
    output_dir: str = "outputs/checkpoints"
    save_strategy: str = "steps"  # "steps" or "epoch"
    save_steps: int = 500
    save_total_limit: int = 3  # Keep only last 3 checkpoints
    load_best_model_at_end: bool = True
    
    # Evaluation
    evaluation_strategy: str = "steps"
    eval_steps: int = 500
    metric_for_best_model: str = "eval_reward"
    greater_is_better: bool = True
    
    # Logging
    logging_dir: str = "outputs/logs"
    logging_strategy: str = "steps"
    logging_steps: int = 10
    report_to: List[str] = field(default_factory=lambda: ["tensorboard", "wandb"])
    run_name: Optional[str] = None
    
    # TPU Configuration
    tpu_num_cores: int = 8
    use_tpu: bool = True
    
    # Reproducibility
    seed: int = 42
    
    # Mixed Precision
    fp16: bool = False
    bf16: bool = True  # Use bfloat16 on TPU
    
    # Debugging
    debug_mode: bool = False
    max_debug_samples: int = 10


# Preset configurations for different scenarios

GEMMA2_2B_QUICK = GRPOConfig(
    model_name="google/gemma-2-2b",
    batch_size=16,
    num_train_epochs=1,
    max_new_tokens=256,
    save_steps=1000,
    eval_steps=1000,
)

GEMMA3_1B_QUICK = GRPOConfig(
    model_name="google/gemma-3-1b",
    batch_size=32,
    num_train_epochs=1,
    max_new_tokens=256,
    save_steps=1000,
    eval_steps=1000,
)

GEMMA2_2B_FULL = GRPOConfig(
    model_name="google/gemma-2-2b",
    batch_size=8,
    gradient_accumulation_steps=4,
    num_train_epochs=3,
    max_new_tokens=512,
    save_steps=500,
    eval_steps=500,
)

GEMMA3_1B_FULL = GRPOConfig(
    model_name="google/gemma-3-1b",
    batch_size=16,
    gradient_accumulation_steps=2,
    num_train_epochs=3,
    max_new_tokens=512,
    save_steps=500,
    eval_steps=500,
)

# Math-focused configuration
MATH_REASONING_CONFIG = GRPOConfig(
    model_name="google/gemma-2-2b",
    reward_correctness_weight=0.5,  # Higher weight on correctness for math
    reward_reasoning_weight=0.35,
    temperature=0.6,  # Lower temperature for more focused reasoning
    num_samples_per_prompt=8,  # More samples for better exploration
)

# Creative tasks configuration
CREATIVE_CONFIG = GRPOConfig(
    model_name="google/gemma-2-2b",
    reward_correctness_weight=0.1,  # Lower weight (no ground truth)
    reward_reasoning_weight=0.6,  # Higher weight on reasoning quality
    temperature=0.9,  # Higher temperature for creativity
    top_p=0.95,
)


def get_config(config_name: str = "default") -> GRPOConfig:
    """Get a configuration by name."""
    configs = {
        "default": GRPOConfig(),
        "gemma2_quick": GEMMA2_2B_QUICK,
        "gemma3_quick": GEMMA3_1B_QUICK,
        "gemma2_full": GEMMA2_2B_FULL,
        "gemma3_full": GEMMA3_1B_FULL,
        "math": MATH_REASONING_CONFIG,
        "creative": CREATIVE_CONFIG,
    }
    return configs.get(config_name, GRPOConfig())
