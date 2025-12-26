"""
Prompt Templates

Templates for formatting prompts for different domains and tasks.
"""

from typing import Dict, List, Optional
from dataclasses import dataclass


@dataclass
class PromptTemplate:
    """Template for formatting prompts."""
    
    system_message: str
    instruction: str
    few_shot_examples: List[Dict[str, str]]
    output_format: str
    
    def format(
        self,
        question: str,
        include_few_shot: bool = True,
        num_examples: int = 2
    ) -> str:
        """Format a question using this template.
        
        Args:
            question: The question to format
            include_few_shot: Whether to include few-shot examples
            num_examples: Number of few-shot examples to include
            
        Returns:
            Formatted prompt
        """
        parts = []
        
        # System message
        if self.system_message:
            parts.append(self.system_message)
            parts.append("\n\n")
        
        # Instruction
        if self.instruction:
            parts.append(self.instruction)
            parts.append("\n\n")
        
        # Few-shot examples
        if include_few_shot and self.few_shot_examples:
            parts.append("Here are some examples:\n\n")
            
            for i, example in enumerate(self.few_shot_examples[:num_examples], 1):
                parts.append(f"Example {i}:\n")
                parts.append(f"Question: {example['question']}\n")
                parts.append(f"Response: {example['response']}\n\n")
        
        # Output format
        if self.output_format:
            parts.append(f"Output Format:\n{self.output_format}\n\n")
        
        # The actual question
        parts.append("Now solve this problem:\n")
        parts.append(f"Question: {question}\n")
        parts.append("Response:")
        
        return "".join(parts)


# Math reasoning template
MATH_TEMPLATE = PromptTemplate(
    system_message=(
        "You are a helpful math tutor. Your goal is to help students understand "
        "mathematical concepts by showing clear, step-by-step solutions."
    ),
    instruction=(
        "Solve the following math problem. Show all your work and explain each step clearly."
    ),
    few_shot_examples=[
        {
            "question": "Sarah has 12 cookies. She gives 1/3 of them to her friend. How many cookies does Sarah have left?",
            "response": (
                "<reasoning>\n"
                "Let me solve this step by step:\n"
                "1. Sarah starts with 12 cookies\n"
                "2. She gives away 1/3 of them\n"
                "3. Calculate 1/3 of 12: 12 ÷ 3 = 4 cookies\n"
                "4. Cookies remaining: 12 - 4 = 8 cookies\n"
                "</reasoning>\n"
                "<answer>8</answer>"
            ),
        },
        {
            "question": "A rectangle has a length of 8 cm and a width of 5 cm. What is its area?",
            "response": (
                "<reasoning>\n"
                "To find the area of a rectangle:\n"
                "1. Use the formula: Area = length × width\n"
                "2. Given: length = 8 cm, width = 5 cm\n"
                "3. Calculate: Area = 8 × 5 = 40 cm²\n"
                "</reasoning>\n"
                "<answer>40 cm²</answer>"
            ),
        },
    ],
    output_format=(
        "<reasoning>Your step-by-step solution</reasoning>\n"
        "<answer>Your final answer</answer>"
    ),
)


# Code generation template
CODE_TEMPLATE = PromptTemplate(
    system_message=(
        "You are an expert programmer. Your goal is to write clean, efficient, "
        "and well-documented code while explaining your approach."
    ),
    instruction=(
        "Solve the following programming problem. First explain your approach, "
        "then provide the code solution."
    ),
    few_shot_examples=[
        {
            "question": "Write a function to reverse a string.",
            "response": (
                "<reasoning>\n"
                "To reverse a string, I'll:\n"
                "1. Use Python's string slicing with [::-1]\n"
                "2. This is the most Pythonic and efficient approach\n"
                "3. Alternative: use reversed() or a loop, but slicing is cleaner\n"
                "</reasoning>\n"
                "<answer>\n"
                "def reverse_string(s):\n"
                '    """Reverse a string using slicing."""\n'
                "    return s[::-1]\n"
                "</answer>"
            ),
        },
        {
            "question": "Write a function to find the maximum element in a list.",
            "response": (
                "<reasoning>\n"
                "Approach:\n"
                "1. Handle edge case: empty list\n"
                "2. Initialize max with first element\n"
                "3. Iterate through list, updating max when larger element found\n"
                "4. Return the maximum value\n"
                "</reasoning>\n"
                "<answer>\n"
                "def find_max(lst):\n"
                '    """Find maximum element in a list."""\n'
                "    if not lst:\n"
                "        return None\n"
                "    max_val = lst[0]\n"
                "    for num in lst[1:]:\n"
                "        if num > max_val:\n"
                "            max_val = num\n"
                "    return max_val\n"
                "</answer>"
            ),
        },
    ],
    output_format=(
        "<reasoning>Explain your approach and algorithm</reasoning>\n"
        "<answer>Your code solution</answer>"
    ),
)


# General reasoning template
REASONING_TEMPLATE = PromptTemplate(
    system_message=(
        "You are a logical reasoning expert. Your goal is to think through problems "
        "carefully and arrive at well-reasoned conclusions."
    ),
    instruction=(
        "Analyze the following question carefully. Show your reasoning process "
        "before providing your answer."
    ),
    few_shot_examples=[
        {
            "question": "If all roses are flowers and some flowers fade quickly, can we conclude that some roses fade quickly?",
            "response": (
                "<reasoning>\n"
                "Let me analyze this logical statement:\n"
                "1. Premise 1: All roses are flowers (roses ⊆ flowers)\n"
                "2. Premise 2: Some flowers fade quickly\n"
                "3. Question: Do some roses fade quickly?\n\n"
                "Analysis:\n"
                "- We know roses are a subset of flowers\n"
                "- We know some flowers fade quickly\n"
                "- However, we don't know if the flowers that fade quickly include roses\n"
                "- The 'some flowers' could be non-rose flowers\n\n"
                "Conclusion: We cannot definitively conclude that some roses fade quickly.\n"
                "</reasoning>\n"
                "<answer>No, we cannot conclude that some roses fade quickly based on the given information.</answer>"
            ),
        },
    ],
    output_format=(
        "<reasoning>Your logical reasoning process</reasoning>\n"
        "<answer>Your conclusion</answer>"
    ),
)


# Creative writing template
CREATIVE_TEMPLATE = PromptTemplate(
    system_message=(
        "You are a creative writing assistant. Your goal is to produce engaging, "
        "original content while explaining your creative choices."
    ),
    instruction=(
        "Complete the following creative task. Explain your creative approach "
        "before providing your output."
    ),
    few_shot_examples=[
        {
            "question": "Write a haiku about a mountain.",
            "response": (
                "<reasoning>\n"
                "For this haiku, I'll:\n"
                "1. Follow 5-7-5 syllable structure\n"
                "2. Focus on mountain imagery and nature\n"
                "3. Include a seasonal reference (traditional haiku element)\n"
                "4. Create a moment of contemplation\n"
                "</reasoning>\n"
                "<answer>\n"
                "Snow-capped peak stands tall,\n"
                "Silent guardian of clouds—\n"
                "Ancient, still, serene.\n"
                "</answer>"
            ),
        },
    ],
    output_format=(
        "<reasoning>Explain your creative approach</reasoning>\n"
        "<answer>Your creative output</answer>"
    ),
)


# Science explanation template
SCIENCE_TEMPLATE = PromptTemplate(
    system_message=(
        "You are a science educator. Your goal is to explain scientific concepts "
        "clearly and accurately, making them accessible to learners."
    ),
    instruction=(
        "Explain the following scientific concept. Break down your explanation "
        "into clear, logical steps."
    ),
    few_shot_examples=[
        {
            "question": "Why do objects fall at the same rate in a vacuum?",
            "response": (
                "<reasoning>\n"
                "To explain this:\n"
                "1. On Earth, objects fall due to gravity\n"
                "2. Air resistance affects falling objects differently based on shape/mass\n"
                "3. In a vacuum, there's no air resistance\n"
                "4. Without air resistance, only gravity acts on objects\n"
                "5. Gravity accelerates all objects equally (9.8 m/s²)\n"
                "6. Therefore, all objects fall at the same rate\n"
                "</reasoning>\n"
                "<answer>\n"
                "Objects fall at the same rate in a vacuum because there's no air resistance "
                "to slow them down differently. Gravity pulls on all objects with the same "
                "acceleration (9.8 m/s² on Earth), regardless of their mass. This was famously "
                "demonstrated by Galileo and later confirmed on the Moon by astronaut David Scott, "
                "who dropped a hammer and a feather simultaneously—they hit the ground at the same time.\n"
                "</answer>"
            ),
        },
    ],
    output_format=(
        "<reasoning>Break down your explanation</reasoning>\n"
        "<answer>Your clear explanation</answer>"
    ),
)


# Template registry
TEMPLATES = {
    "math": MATH_TEMPLATE,
    "code": CODE_TEMPLATE,
    "reasoning": REASONING_TEMPLATE,
    "creative": CREATIVE_TEMPLATE,
    "science": SCIENCE_TEMPLATE,
}


def get_template(domain: str) -> PromptTemplate:
    """Get the appropriate template for a domain.
    
    Args:
        domain: Domain name (math, code, reasoning, creative, science)
        
    Returns:
        PromptTemplate for the domain
    """
    return TEMPLATES.get(domain, REASONING_TEMPLATE)


def format_prompt(
    question: str,
    domain: str = "reasoning",
    include_few_shot: bool = True,
    num_examples: int = 2
) -> str:
    """Format a question into a complete prompt.
    
    Args:
        question: The question to format
        domain: Domain of the question
        include_few_shot: Whether to include few-shot examples
        num_examples: Number of few-shot examples
        
    Returns:
        Formatted prompt string
    """
    template = get_template(domain)
    return template.format(question, include_few_shot, num_examples)


def parse_response(response: str) -> Dict[str, str]:
    """Parse a model response into reasoning and answer components.
    
    Args:
        response: Model response string
        
    Returns:
        Dictionary with 'reasoning' and 'answer' keys
    """
    result = {"reasoning": "", "answer": "", "valid_format": False}
    
    # Try to extract reasoning
    if "<reasoning>" in response and "</reasoning>" in response:
        start = response.index("<reasoning>") + len("<reasoning>")
        end = response.index("</reasoning>")
        result["reasoning"] = response[start:end].strip()
    
    # Try to extract answer
    if "<answer>" in response and "</answer>" in response:
        start = response.index("<answer>") + len("<answer>")
        end = response.index("</answer>")
        result["answer"] = response[start:end].strip()
    
    # Check if format is valid
    result["valid_format"] = bool(result["reasoning"] and result["answer"])
    
    return result
