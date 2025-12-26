"""
Data Augmentation

Strategies for augmenting training data to improve model robustness.
"""

import random
from typing import List, Dict, Optional
import re


class DataAugmenter:
    """Augment training data with various strategies."""
    
    def __init__(self, seed: int = 42):
        """Initialize augmenter.
        
        Args:
            seed: Random seed for reproducibility
        """
        random.seed(seed)
        self.strategies = {
            'paraphrase_question': self.paraphrase_question,
            'add_context': self.add_context,
            'vary_format': self.vary_format,
            'simplify_language': self.simplify_language,
        }
    
    def augment(
        self,
        data: List[Dict],
        strategies: Optional[List[str]] = None,
        augmentation_factor: float = 0.5
    ) -> List[Dict]:
        """Augment a dataset.
        
        Args:
            data: List of data examples
            strategies: List of augmentation strategies to apply
            augmentation_factor: Fraction of data to augment
            
        Returns:
            Augmented dataset
        """
        if strategies is None:
            strategies = list(self.strategies.keys())
        
        augmented = list(data)  # Start with original data
        
        # Sample examples to augment
        n_to_augment = int(len(data) * augmentation_factor)
        examples_to_augment = random.sample(data, min(n_to_augment, len(data)))
        
        for example in examples_to_augment:
            # Apply random strategy
            strategy = random.choice(strategies)
            augmented_example = self.strategies[strategy](example)
            
            if augmented_example:
                augmented.append(augmented_example)
        
        return augmented
    
    def paraphrase_question(self, example: Dict) -> Optional[Dict]:
        """Paraphrase the question while keeping the same meaning.
        
        Args:
            example: Data example
            
        Returns:
            Augmented example
        """
        question = example.get('question', '')
        
        # Simple paraphrasing rules
        paraphrases = {
            'What is': 'Calculate',
            'How many': 'Determine the number of',
            'Find': 'Determine',
            'Solve': 'Find the solution to',
            'Calculate': 'Compute',
        }
        
        new_question = question
        for original, replacement in paraphrases.items():
            if original in question:
                new_question = question.replace(original, replacement, 1)
                break
        
        if new_question == question:
            return None  # No paraphrase found
        
        # Create augmented example
        augmented = example.copy()
        augmented['question'] = new_question
        augmented['id'] = f"{example.get('id', 'unknown')}_paraphrase"
        
        # Update prompt if it exists
        if 'prompt' in augmented:
            augmented['prompt'] = augmented['prompt'].replace(question, new_question)
        
        return augmented
    
    def add_context(self, example: Dict) -> Optional[Dict]:
        """Add contextual information to the question.
        
        Args:
            example: Data example
            
        Returns:
            Augmented example
        """
        question = example.get('question', '')
        domain = example.get('domain', 'general')
        
        # Context templates by domain
        contexts = {
            'math': [
                "In a math class, students are asked: ",
                "A teacher poses this problem: ",
                "Consider the following math problem: ",
            ],
            'code': [
                "As a programming exercise, ",
                "In a coding interview, you're asked: ",
                "For a software project, you need to: ",
            ],
            'reasoning': [
                "Think carefully about this: ",
                "Consider the following scenario: ",
                "Analyze this situation: ",
            ],
        }
        
        domain_contexts = contexts.get(domain, contexts['reasoning'])
        context = random.choice(domain_contexts)
        
        # Create augmented example
        augmented = example.copy()
        augmented['question'] = context + question
        augmented['id'] = f"{example.get('id', 'unknown')}_context"
        
        # Update prompt if it exists
        if 'prompt' in augmented:
            augmented['prompt'] = augmented['prompt'].replace(question, context + question)
        
        return augmented
    
    def vary_format(self, example: Dict) -> Optional[Dict]:
        """Vary the formatting of the question.
        
        Args:
            example: Data example
            
        Returns:
            Augmented example
        """
        question = example.get('question', '')
        
        # Random formatting variations
        variations = [
            lambda q: q.replace('?', ''),  # Remove question mark
            lambda q: q + '?',  # Add question mark if missing
            lambda q: q.capitalize(),  # Capitalize
            lambda q: q.lower(),  # Lowercase
        ]
        
        variation = random.choice(variations)
        new_question = variation(question)
        
        if new_question == question:
            return None
        
        # Create augmented example
        augmented = example.copy()
        augmented['question'] = new_question
        augmented['id'] = f"{example.get('id', 'unknown')}_format"
        
        # Update prompt if it exists
        if 'prompt' in augmented:
            augmented['prompt'] = augmented['prompt'].replace(question, new_question)
        
        return augmented
    
    def simplify_language(self, example: Dict) -> Optional[Dict]:
        """Simplify the language in the question.
        
        Args:
            example: Data example
            
        Returns:
            Augmented example
        """
        question = example.get('question', '')
        
        # Simple word replacements
        simplifications = {
            'determine': 'find',
            'calculate': 'find',
            'compute': 'find',
            'obtain': 'get',
            'utilize': 'use',
            'demonstrate': 'show',
        }
        
        new_question = question
        for complex_word, simple_word in simplifications.items():
            new_question = re.sub(
                r'\b' + complex_word + r'\b',
                simple_word,
                new_question,
                flags=re.IGNORECASE
            )
        
        if new_question == question:
            return None
        
        # Create augmented example
        augmented = example.copy()
        augmented['question'] = new_question
        augmented['id'] = f"{example.get('id', 'unknown')}_simple"
        
        # Update prompt if it exists
        if 'prompt' in augmented:
            augmented['prompt'] = augmented['prompt'].replace(question, new_question)
        
        return augmented


def augment_data(
    data: List[Dict],
    strategies: Optional[List[str]] = None,
    augmentation_factor: float = 0.5,
    seed: int = 42
) -> List[Dict]:
    """Augment training data.
    
    Args:
        data: List of data examples
        strategies: List of augmentation strategies
        augmentation_factor: Fraction of data to augment
        seed: Random seed
        
    Returns:
        Augmented dataset
    """
    augmenter = DataAugmenter(seed=seed)
    return augmenter.augment(data, strategies, augmentation_factor)


# Example usage
if __name__ == "__main__":
    # Test augmentation
    example_data = [
        {
            'id': 'test_001',
            'domain': 'math',
            'question': 'What is 5 + 3?',
            'answer': '8',
        },
        {
            'id': 'test_002',
            'domain': 'code',
            'question': 'Write a function to reverse a string',
            'answer': 'def reverse(s): return s[::-1]',
        },
    ]
    
    augmenter = DataAugmenter()
    augmented = augmenter.augment(example_data, augmentation_factor=1.0)
    
    print(f"Original: {len(example_data)} examples")
    print(f"Augmented: {len(augmented)} examples")
    print("\nAugmented examples:")
    for item in augmented[len(example_data):]:
        print(f"  {item['id']}: {item['question']}")
