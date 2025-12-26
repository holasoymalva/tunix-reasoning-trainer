"""
Reward Functions

Custom reward functions for evaluating model outputs during GRPO training.
"""

import re
from typing import Dict, List, Optional, Tuple
import numpy as np


class RewardFunction:
    """Base class for reward functions."""
    
    def __call__(self, prompt: str, response: str, ground_truth: Optional[str] = None) -> float:
        """Compute reward for a response.
        
        Args:
            prompt: Input prompt
            response: Model response
            ground_truth: Optional ground truth answer
            
        Returns:
            Reward score (higher is better)
        """
        raise NotImplementedError


class FormatComplianceReward(RewardFunction):
    """Reward for following the required output format."""
    
    def __call__(self, prompt: str, response: str, ground_truth: Optional[str] = None) -> float:
        """Check if response follows <reasoning>...</reasoning><answer>...</answer> format."""
        score = 0.0
        
        # Check for reasoning tags
        has_reasoning_start = "<reasoning>" in response
        has_reasoning_end = "</reasoning>" in response
        
        # Check for answer tags
        has_answer_start = "<answer>" in response
        has_answer_end = "</answer>" in response
        
        # Check proper ordering
        if has_reasoning_start and has_reasoning_end and has_answer_start and has_answer_end:
            reasoning_start = response.index("<reasoning>")
            reasoning_end = response.index("</reasoning>")
            answer_start = response.index("<answer>")
            answer_end = response.index("</answer>")
            
            # Reasoning should come before answer
            proper_order = reasoning_end < answer_start
            
            # Tags should be properly nested
            proper_nesting = (reasoning_start < reasoning_end) and (answer_start < answer_end)
            
            if proper_order and proper_nesting:
                score = 1.0
                
                # Extract content
                reasoning_content = response[reasoning_start + 11:reasoning_end].strip()
                answer_content = response[answer_start + 8:answer_end].strip()
                
                # Bonus for non-empty content
                if reasoning_content and answer_content:
                    score += 0.5
                
                # Penalty for extraneous text outside tags
                before_reasoning = response[:reasoning_start].strip()
                after_answer = response[answer_end + 9:].strip()
                
                if not before_reasoning and not after_answer:
                    score += 0.5
            else:
                score = 0.3  # Partial credit for having tags
        elif has_reasoning_start or has_answer_start:
            score = 0.1  # Minimal credit for attempting format
        
        return score


class ReasoningQualityReward(RewardFunction):
    """Reward for quality of reasoning trace."""
    
    def __init__(self, min_length: int = 50, max_length: int = 2000):
        self.min_length = min_length
        self.max_length = max_length
    
    def __call__(self, prompt: str, response: str, ground_truth: Optional[str] = None) -> float:
        """Evaluate reasoning quality."""
        score = 0.0
        
        # Extract reasoning
        if "<reasoning>" not in response or "</reasoning>" not in response:
            return 0.0
        
        start = response.index("<reasoning>") + 11
        end = response.index("</reasoning>")
        reasoning = response[start:end].strip()
        
        if not reasoning:
            return 0.0
        
        # 1. Length check (not too short, not too long)
        length = len(reasoning)
        if self.min_length <= length <= self.max_length:
            score += 0.3
        elif length < self.min_length:
            score += 0.1 * (length / self.min_length)
        else:
            score += 0.3 * (self.max_length / length)
        
        # 2. Structure indicators (steps, numbered lists, etc.)
        structure_patterns = [
            r'\d+\.',  # Numbered lists (1., 2., etc.)
            r'Step \d+',  # Step 1, Step 2, etc.
            r'First,|Second,|Third,|Finally,',  # Sequential markers
            r'\n-',  # Bullet points
        ]
        
        structure_score = 0.0
        for pattern in structure_patterns:
            if re.search(pattern, reasoning, re.IGNORECASE):
                structure_score += 0.05
        
        score += min(structure_score, 0.2)
        
        # 3. Logical connectors
        connectors = [
            'therefore', 'because', 'since', 'thus', 'hence',
            'so', 'then', 'if', 'when', 'given that',
            'this means', 'as a result', 'consequently'
        ]
        
        connector_count = sum(1 for c in connectors if c in reasoning.lower())
        score += min(connector_count * 0.05, 0.2)
        
        # 4. Calculation/equation indicators (for math/science)
        if re.search(r'[=+\-*/]', reasoning):
            score += 0.1
        
        # 5. Explanation quality (sentence count)
        sentences = re.split(r'[.!?]+', reasoning)
        sentence_count = len([s for s in sentences if s.strip()])
        
        if 3 <= sentence_count <= 15:
            score += 0.2
        elif sentence_count > 0:
            score += 0.1
        
        return min(score, 1.0)


class AnswerCorrectnessReward(RewardFunction):
    """Reward for answer correctness (when ground truth is available)."""
    
    def __init__(self, fuzzy_match: bool = True):
        self.fuzzy_match = fuzzy_match
    
    def __call__(self, prompt: str, response: str, ground_truth: Optional[str] = None) -> float:
        """Evaluate answer correctness."""
        if ground_truth is None:
            return 0.5  # Neutral score when no ground truth
        
        # Extract answer
        if "<answer>" not in response or "</answer>" not in response:
            return 0.0
        
        start = response.index("<answer>") + 8
        end = response.index("</answer>")
        answer = response[start:end].strip()
        
        if not answer:
            return 0.0
        
        # Normalize for comparison
        answer_normalized = self._normalize(answer)
        gt_normalized = self._normalize(ground_truth)
        
        # Exact match
        if answer_normalized == gt_normalized:
            return 1.0
        
        # Fuzzy matching
        if self.fuzzy_match:
            # Check if answer contains ground truth or vice versa
            if gt_normalized in answer_normalized or answer_normalized in gt_normalized:
                return 0.8
            
            # Check for numerical answers
            answer_num = self._extract_number(answer)
            gt_num = self._extract_number(ground_truth)
            
            if answer_num is not None and gt_num is not None:
                # Allow small numerical differences
                if abs(answer_num - gt_num) < 0.01:
                    return 1.0
                elif abs(answer_num - gt_num) / max(abs(gt_num), 1) < 0.05:
                    return 0.9
            
            # Partial string match
            from difflib import SequenceMatcher
            similarity = SequenceMatcher(None, answer_normalized, gt_normalized).ratio()
            if similarity > 0.8:
                return similarity
        
        return 0.0
    
    def _normalize(self, text: str) -> str:
        """Normalize text for comparison."""
        # Remove extra whitespace
        text = ' '.join(text.split())
        # Lowercase
        text = text.lower()
        # Remove common punctuation
        text = re.sub(r'[.,;:!?]', '', text)
        return text.strip()
    
    def _extract_number(self, text: str) -> Optional[float]:
        """Extract a number from text."""
        # Try to find a number
        match = re.search(r'-?\d+\.?\d*', text)
        if match:
            try:
                return float(match.group())
            except:
                pass
        return None


class ConcisenessReward(RewardFunction):
    """Reward for concise but complete reasoning."""
    
    def __init__(self, target_length: int = 300, tolerance: int = 200):
        self.target_length = target_length
        self.tolerance = tolerance
    
    def __call__(self, prompt: str, response: str, ground_truth: Optional[str] = None) -> float:
        """Evaluate conciseness."""
        # Extract reasoning
        if "<reasoning>" not in response or "</reasoning>" not in response:
            return 0.0
        
        start = response.index("<reasoning>") + 11
        end = response.index("</reasoning>")
        reasoning = response[start:end].strip()
        
        length = len(reasoning)
        
        # Optimal length range
        if abs(length - self.target_length) <= self.tolerance:
            return 1.0
        
        # Penalize for being too far from target
        distance = abs(length - self.target_length)
        penalty = distance / (self.target_length + self.tolerance)
        
        return max(0.0, 1.0 - penalty)


class CompositeReward(RewardFunction):
    """Composite reward combining multiple reward functions."""
    
    def __init__(
        self,
        format_weight: float = 0.2,
        reasoning_weight: float = 0.4,
        correctness_weight: float = 0.3,
        conciseness_weight: float = 0.1,
    ):
        """Initialize composite reward.
        
        Args:
            format_weight: Weight for format compliance
            reasoning_weight: Weight for reasoning quality
            correctness_weight: Weight for answer correctness
            conciseness_weight: Weight for conciseness
        """
        self.format_reward = FormatComplianceReward()
        self.reasoning_reward = ReasoningQualityReward()
        self.correctness_reward = AnswerCorrectnessReward()
        self.conciseness_reward = ConcisenessReward()
        
        self.weights = {
            'format': format_weight,
            'reasoning': reasoning_weight,
            'correctness': correctness_weight,
            'conciseness': conciseness_weight,
        }
        
        # Normalize weights
        total = sum(self.weights.values())
        self.weights = {k: v / total for k, v in self.weights.items()}
    
    def __call__(
        self,
        prompt: str,
        response: str,
        ground_truth: Optional[str] = None
    ) -> float:
        """Compute composite reward."""
        scores = {
            'format': self.format_reward(prompt, response, ground_truth),
            'reasoning': self.reasoning_reward(prompt, response, ground_truth),
            'correctness': self.correctness_reward(prompt, response, ground_truth),
            'conciseness': self.conciseness_reward(prompt, response, ground_truth),
        }
        
        # Weighted sum
        total_reward = sum(
            scores[component] * self.weights[component]
            for component in scores
        )
        
        return total_reward
    
    def get_detailed_scores(
        self,
        prompt: str,
        response: str,
        ground_truth: Optional[str] = None
    ) -> Dict[str, float]:
        """Get detailed breakdown of scores."""
        scores = {
            'format': self.format_reward(prompt, response, ground_truth),
            'reasoning': self.reasoning_reward(prompt, response, ground_truth),
            'correctness': self.correctness_reward(prompt, response, ground_truth),
            'conciseness': self.conciseness_reward(prompt, response, ground_truth),
        }
        
        scores['total'] = sum(
            scores[component] * self.weights[component]
            for component in ['format', 'reasoning', 'correctness', 'conciseness']
        )
        
        return scores


def create_reward_function(
    format_weight: float = 0.2,
    reasoning_weight: float = 0.4,
    correctness_weight: float = 0.3,
    conciseness_weight: float = 0.1,
) -> CompositeReward:
    """Create a composite reward function with specified weights.
    
    Args:
        format_weight: Weight for format compliance
        reasoning_weight: Weight for reasoning quality
        correctness_weight: Weight for answer correctness
        conciseness_weight: Weight for conciseness
        
    Returns:
        CompositeReward instance
    """
    return CompositeReward(
        format_weight=format_weight,
        reasoning_weight=reasoning_weight,
        correctness_weight=correctness_weight,
        conciseness_weight=conciseness_weight,
    )


# Example usage
if __name__ == "__main__":
    # Test the reward functions
    prompt = "What is 2 + 2?"
    
    good_response = """<reasoning>
To solve this:
1. We need to add 2 and 2
2. 2 + 2 = 4
</reasoning>
<answer>4</answer>"""
    
    bad_response = "The answer is 4"
    
    reward_fn = create_reward_function()
    
    print("Good response scores:")
    scores = reward_fn.get_detailed_scores(prompt, good_response, ground_truth="4")
    for component, score in scores.items():
        print(f"  {component}: {score:.3f}")
    
    print("\nBad response scores:")
    scores = reward_fn.get_detailed_scores(prompt, bad_response, ground_truth="4")
    for component, score in scores.items():
        print(f"  {component}: {score:.3f}")
