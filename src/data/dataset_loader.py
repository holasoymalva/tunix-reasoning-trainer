"""
Dataset Loader

Load and prepare datasets for training reasoning models.
"""

import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import random

from datasets import load_dataset as hf_load_dataset, Dataset, DatasetDict
import pandas as pd
from tqdm import tqdm

from config.data_config import DataConfig, format_prompt


class ReasoningDatasetLoader:
    """Load and prepare datasets for reasoning training."""
    
    def __init__(self, config: Optional[DataConfig] = None):
        """Initialize the dataset loader.
        
        Args:
            config: Data configuration object
        """
        self.config = config or DataConfig()
        self.datasets = {}
        
    def load_gsm8k(self) -> Dataset:
        """Load GSM8K math reasoning dataset."""
        print("Loading GSM8K dataset...")
        dataset = hf_load_dataset("gsm8k", "main", split="train")
        
        processed_data = []
        for item in tqdm(dataset, desc="Processing GSM8K"):
            # Extract question and answer
            question = item["question"]
            answer_text = item["answer"]
            
            # Parse the answer (GSM8K format: reasoning #### final_answer)
            if "####" in answer_text:
                reasoning, answer = answer_text.split("####")
                reasoning = reasoning.strip()
                answer = answer.strip()
            else:
                reasoning = answer_text
                answer = ""
            
            processed_data.append({
                "id": f"gsm8k_{len(processed_data)}",
                "domain": "math",
                "question": question,
                "reasoning": reasoning,
                "answer": answer,
                "prompt": format_prompt(question, domain="math"),
                "target": f"<reasoning>\n{reasoning}\n</reasoning>\n<answer>{answer}</answer>",
            })
        
        return Dataset.from_list(processed_data)
    
    def load_math_dataset(self) -> Dataset:
        """Load MATH dataset."""
        print("Loading MATH dataset...")
        try:
            dataset = hf_load_dataset("hendrycks/math", split="train")
        except:
            print("Could not load MATH dataset, skipping...")
            return Dataset.from_list([])
        
        processed_data = []
        for item in tqdm(dataset, desc="Processing MATH"):
            question = item["problem"]
            solution = item["solution"]
            answer = item.get("answer", "")
            
            processed_data.append({
                "id": f"math_{len(processed_data)}",
                "domain": "math",
                "question": question,
                "reasoning": solution,
                "answer": answer,
                "prompt": format_prompt(question, domain="math"),
                "target": f"<reasoning>\n{solution}\n</reasoning>\n<answer>{answer}</answer>",
            })
        
        return Dataset.from_list(processed_data)
    
    def load_arc_challenge(self) -> Dataset:
        """Load ARC Challenge dataset."""
        print("Loading ARC Challenge dataset...")
        dataset = hf_load_dataset("allenai/ai2_arc", "ARC-Challenge", split="train")
        
        processed_data = []
        for item in tqdm(dataset, desc="Processing ARC"):
            question = item["question"]
            choices = item["choices"]
            answer_key = item["answerKey"]
            
            # Format choices
            choices_text = "\n".join([
                f"{label}. {text}" 
                for label, text in zip(choices["label"], choices["text"])
            ])
            full_question = f"{question}\n\nChoices:\n{choices_text}"
            
            # Find the correct answer text
            try:
                answer_idx = choices["label"].index(answer_key)
                answer_text = choices["text"][answer_idx]
            except:
                answer_text = answer_key
            
            # Generate reasoning (placeholder - would need actual reasoning)
            reasoning = f"Analyzing the question and choices:\n{choices_text}\n\nThe correct answer is {answer_key} because it best answers the question."
            
            processed_data.append({
                "id": f"arc_{len(processed_data)}",
                "domain": "reasoning",
                "question": full_question,
                "reasoning": reasoning,
                "answer": answer_text,
                "prompt": format_prompt(full_question, domain="reasoning"),
                "target": f"<reasoning>\n{reasoning}\n</reasoning>\n<answer>{answer_text}</answer>",
            })
        
        return Dataset.from_list(processed_data)
    
    def load_custom_dataset(self, path: str) -> Dataset:
        """Load a custom JSONL dataset.
        
        Args:
            path: Path to JSONL file
            
        Returns:
            Loaded dataset
        """
        print(f"Loading custom dataset from {path}...")
        
        if not os.path.exists(path):
            print(f"File {path} not found, creating example dataset...")
            return self.create_example_dataset()
        
        data = []
        with open(path, "r") as f:
            for line in f:
                item = json.loads(line)
                data.append(item)
        
        return Dataset.from_list(data)
    
    def create_example_dataset(self) -> Dataset:
        """Create example dataset for creative writing."""
        examples = [
            {
                "id": "creative_001",
                "domain": "creative",
                "question": "Write a short poem about autumn leaves.",
                "reasoning": (
                    "For this poem, I'll focus on:\n"
                    "1. Visual imagery of falling leaves\n"
                    "2. Colors associated with autumn (red, gold, orange)\n"
                    "3. The sense of change and transition\n"
                    "4. A gentle, reflective tone"
                ),
                "answer": (
                    "Golden leaves dance in the breeze,\n"
                    "Painting pathways through the trees.\n"
                    "Crimson, amber, rust, and red,\n"
                    "Nature's quilt upon the bed."
                ),
            },
            {
                "id": "creative_002",
                "domain": "creative",
                "question": "Explain why the sky is blue in simple terms.",
                "reasoning": (
                    "To explain this simply:\n"
                    "1. Start with sunlight containing all colors\n"
                    "2. Explain scattering of light\n"
                    "3. Blue light scatters more than other colors\n"
                    "4. Use an analogy for clarity"
                ),
                "answer": (
                    "The sky is blue because of how sunlight interacts with our atmosphere. "
                    "Sunlight contains all colors of the rainbow. When it enters Earth's atmosphere, "
                    "it bumps into tiny air molecules. Blue light has shorter waves that scatter more "
                    "easily than other colors, spreading across the sky. It's like throwing a handful "
                    "of different sized balls - the smaller ones bounce around more!"
                ),
            },
        ]
        
        for item in examples:
            item["prompt"] = format_prompt(item["question"], domain=item["domain"])
            item["target"] = f"<reasoning>\n{item['reasoning']}\n</reasoning>\n<answer>{item['answer']}</answer>"
        
        return Dataset.from_list(examples)
    
    def load_all_datasets(self) -> Dict[str, Dataset]:
        """Load all configured datasets.
        
        Returns:
            Dictionary mapping dataset names to Dataset objects
        """
        datasets = {}
        
        for dataset_config in self.config.datasets:
            name = dataset_config["name"]
            
            try:
                if name == "gsm8k":
                    datasets[name] = self.load_gsm8k()
                elif name == "math":
                    datasets[name] = self.load_math_dataset()
                elif name == "arc_challenge":
                    datasets[name] = self.load_arc_challenge()
                elif name == "creative_writing":
                    datasets[name] = self.create_example_dataset()
                else:
                    # Try loading as custom dataset
                    datasets[name] = self.load_custom_dataset(dataset_config["path"])
                
                print(f"Loaded {name}: {len(datasets[name])} examples")
            except Exception as e:
                print(f"Error loading {name}: {e}")
                continue
        
        return datasets
    
    def combine_datasets(
        self, 
        datasets: Dict[str, Dataset],
        weights: Optional[Dict[str, float]] = None
    ) -> Dataset:
        """Combine multiple datasets with optional weighting.
        
        Args:
            datasets: Dictionary of datasets
            weights: Optional weights for each dataset
            
        Returns:
            Combined dataset
        """
        if weights is None:
            # Use weights from config
            weights = {
                ds["name"]: ds.get("weight", 1.0)
                for ds in self.config.datasets
            }
        
        all_data = []
        
        for name, dataset in datasets.items():
            weight = weights.get(name, 1.0)
            
            # Sample based on weight
            n_samples = int(len(dataset) * weight)
            if n_samples > len(dataset):
                # Oversample
                sampled = random.choices(list(dataset), k=n_samples)
            else:
                # Subsample
                sampled = random.sample(list(dataset), k=n_samples)
            
            all_data.extend(sampled)
        
        # Shuffle combined data
        random.shuffle(all_data)
        
        return Dataset.from_list(all_data)
    
    def split_dataset(
        self, 
        dataset: Dataset,
        train_ratio: float = 0.85,
        val_ratio: float = 0.1,
        test_ratio: float = 0.05,
        seed: int = 42
    ) -> DatasetDict:
        """Split dataset into train/val/test.
        
        Args:
            dataset: Dataset to split
            train_ratio: Proportion for training
            val_ratio: Proportion for validation
            test_ratio: Proportion for testing
            seed: Random seed
            
        Returns:
            DatasetDict with train/val/test splits
        """
        assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6
        
        # First split: train vs (val + test)
        train_test = dataset.train_test_split(
            test_size=(val_ratio + test_ratio),
            seed=seed
        )
        
        # Second split: val vs test
        val_test = train_test["test"].train_test_split(
            test_size=test_ratio / (val_ratio + test_ratio),
            seed=seed
        )
        
        return DatasetDict({
            "train": train_test["train"],
            "validation": val_test["train"],
            "test": val_test["test"],
        })


def load_dataset(
    dataset_name: str,
    config: Optional[DataConfig] = None
) -> Dataset:
    """Load a single dataset by name.
    
    Args:
        dataset_name: Name of the dataset
        config: Data configuration
        
    Returns:
        Loaded dataset
    """
    loader = ReasoningDatasetLoader(config)
    
    if dataset_name == "gsm8k":
        return loader.load_gsm8k()
    elif dataset_name == "math":
        return loader.load_math_dataset()
    elif dataset_name == "arc_challenge":
        return loader.load_arc_challenge()
    else:
        return loader.load_custom_dataset(dataset_name)


def prepare_datasets(
    output_dir: str = "data/processed",
    config: Optional[DataConfig] = None
) -> DatasetDict:
    """Prepare all datasets for training.
    
    Args:
        output_dir: Directory to save processed datasets
        config: Data configuration
        
    Returns:
        DatasetDict with train/val/test splits
    """
    loader = ReasoningDatasetLoader(config)
    
    # Load all datasets
    datasets = loader.load_all_datasets()
    
    # Combine datasets
    combined = loader.combine_datasets(datasets)
    
    # Split into train/val/test
    splits = loader.split_dataset(combined)
    
    # Save to disk
    os.makedirs(output_dir, exist_ok=True)
    
    for split_name, split_data in splits.items():
        output_path = os.path.join(output_dir, f"{split_name}.jsonl")
        
        with open(output_path, "w") as f:
            for item in split_data:
                f.write(json.dumps(item) + "\n")
        
        print(f"Saved {split_name}: {len(split_data)} examples to {output_path}")
    
    return splits


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Prepare datasets for training")
    parser.add_argument("--output", type=str, default="data/processed", help="Output directory")
    args = parser.parse_args()
    
    # Prepare datasets
    splits = prepare_datasets(output_dir=args.output)
    
    print("\nDataset preparation complete!")
    print(f"Train: {len(splits['train'])} examples")
    print(f"Validation: {len(splits['validation'])} examples")
    print(f"Test: {len(splits['test'])} examples")
