"""
Data Configuration

Configuration for datasets, prompts, and data processing.
"""

from dataclasses import dataclass, field
from typing import List, Dict, Optional


@dataclass
class DataConfig:
    """Configuration for data loading and processing."""
    
    # Dataset Sources
    datasets: List[Dict[str, str]] = field(default_factory=lambda: [
        {
            "name": "gsm8k",
            "split": "train",
            "path": "gsm8k",
            "domain": "math",
            "weight": 0.3,
        },
        {
            "name": "math",
            "split": "train",
            "path": "hendrycks/math",
            "domain": "math",
            "weight": 0.2,
        },
        {
            "name": "arc_challenge",
            "split": "train",
            "path": "allenai/ai2_arc",
            "subset": "ARC-Challenge",
            "domain": "reasoning",
            "weight": 0.2,
        },
        {
            "name": "humaneval",
            "split": "train",
            "path": "openai/humaneval",
            "domain": "code",
            "weight": 0.15,
        },
        {
            "name": "creative_writing",
            "split": "train",
            "path": "data/custom/creative_prompts.jsonl",
            "domain": "creative",
            "weight": 0.15,
        },
    ])
    
    # Data Processing
    max_input_length: int = 512
    max_output_length: int = 512
    max_total_length: int = 1024
    
    # Data Augmentation
    use_augmentation: bool = True
    augmentation_strategies: List[str] = field(default_factory=lambda: [
        "paraphrase_question",
        "add_context",
        "vary_format",
    ])
    
    # Prompt Engineering
    system_prompt: str = (
        "You are a helpful AI assistant that thinks step-by-step. "
        "Always show your reasoning process before providing the final answer. "
        "Format your response as:\n"
        "<reasoning>Your step-by-step thinking process</reasoning>\n"
        "<answer>Your final answer</answer>"
    )
    
    # Few-shot Examples
    num_few_shot_examples: int = 2
    use_few_shot: bool = True
    
    # Data Filtering
    min_reasoning_length: int = 50  # Minimum characters in reasoning
    max_reasoning_length: int = 2000  # Maximum characters in reasoning
    filter_invalid_format: bool = True
    
    # Train/Val Split
    validation_split: float = 0.1
    test_split: float = 0.05
    
    # Caching
    cache_dir: str = "data/cache"
    use_cache: bool = True
    
    # Preprocessing
    lowercase: bool = False
    remove_extra_whitespace: bool = True
    normalize_numbers: bool = False


# Domain-specific prompts
DOMAIN_PROMPTS = {
    "math": {
        "system": (
            "You are a math tutor. Solve the problem step-by-step, showing all your work. "
            "Format your response as:\n"
            "<reasoning>Show your step-by-step solution</reasoning>\n"
            "<answer>Provide the final numerical answer</answer>"
        ),
        "examples": [
            {
                "question": "If John has 5 apples and buys 3 more, how many apples does he have?",
                "response": (
                    "<reasoning>\n"
                    "Let me solve this step by step:\n"
                    "1. John starts with 5 apples\n"
                    "2. He buys 3 more apples\n"
                    "3. Total apples = 5 + 3 = 8\n"
                    "</reasoning>\n"
                    "<answer>8</answer>"
                ),
            },
        ],
    },
    "code": {
        "system": (
            "You are a programming expert. Explain your approach before writing code. "
            "Format your response as:\n"
            "<reasoning>Explain your approach and algorithm</reasoning>\n"
            "<answer>Provide the code solution</answer>"
        ),
        "examples": [
            {
                "question": "Write a function to check if a number is prime.",
                "response": (
                    "<reasoning>\n"
                    "To check if a number is prime:\n"
                    "1. Handle edge cases (numbers ≤ 1 are not prime)\n"
                    "2. Check if divisible by 2\n"
                    "3. Check odd divisors up to √n\n"
                    "4. If no divisors found, it's prime\n"
                    "</reasoning>\n"
                    "<answer>\n"
                    "def is_prime(n):\n"
                    "    if n <= 1:\n"
                    "        return False\n"
                    "    if n == 2:\n"
                    "        return True\n"
                    "    if n % 2 == 0:\n"
                    "        return False\n"
                    "    for i in range(3, int(n**0.5) + 1, 2):\n"
                    "        if n % i == 0:\n"
                    "            return False\n"
                    "    return True\n"
                    "</answer>"
                ),
            },
        ],
    },
    "reasoning": {
        "system": (
            "You are a logical reasoning expert. Think through the problem carefully. "
            "Format your response as:\n"
            "<reasoning>Show your logical reasoning process</reasoning>\n"
            "<answer>Provide your conclusion</answer>"
        ),
        "examples": [],
    },
    "creative": {
        "system": (
            "You are a creative writing assistant. Explain your creative process. "
            "Format your response as:\n"
            "<reasoning>Explain your creative approach and choices</reasoning>\n"
            "<answer>Provide your creative output</answer>"
        ),
        "examples": [],
    },
}


# Example dataset entries
EXAMPLE_DATA_FORMAT = {
    "id": "example_001",
    "domain": "math",
    "difficulty": "easy",
    "question": "What is 15% of 80?",
    "reasoning": (
        "To find 15% of 80:\n"
        "1. Convert percentage to decimal: 15% = 0.15\n"
        "2. Multiply: 0.15 × 80 = 12\n"
        "Therefore, 15% of 80 is 12."
    ),
    "answer": "12",
    "metadata": {
        "source": "gsm8k",
        "verified": True,
        "reasoning_steps": 2,
    },
}


def get_domain_prompt(domain: str) -> Dict[str, str]:
    """Get the prompt template for a specific domain."""
    return DOMAIN_PROMPTS.get(domain, DOMAIN_PROMPTS["reasoning"])


def format_prompt(question: str, domain: str = "reasoning", few_shot: bool = True) -> str:
    """Format a question into a complete prompt."""
    domain_config = get_domain_prompt(domain)
    
    prompt_parts = [domain_config["system"], "\n\n"]
    
    if few_shot and domain_config["examples"]:
        prompt_parts.append("Here are some examples:\n\n")
        for i, example in enumerate(domain_config["examples"], 1):
            prompt_parts.append(f"Example {i}:\n")
            prompt_parts.append(f"Question: {example['question']}\n")
            prompt_parts.append(f"Response: {example['response']}\n\n")
    
    prompt_parts.append(f"Now solve this problem:\n")
    prompt_parts.append(f"Question: {question}\n")
    prompt_parts.append("Response:")
    
    return "".join(prompt_parts)
