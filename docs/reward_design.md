# Reward Function Design

## Philosophy

Our reward function is designed to encourage models to:
1. **Follow the required format** (`<reasoning>...</reasoning><answer>...</answer>`)
2. **Show clear, logical reasoning** with step-by-step thinking
3. **Arrive at correct answers** when ground truth is available
4. **Be concise yet complete** in their explanations

## Composite Reward Structure

The total reward is a weighted combination of four components:

```
Total Reward = 0.2 × Format + 0.4 × Reasoning + 0.3 × Correctness + 0.1 × Conciseness
```

### Why These Weights?

- **Format (20%)**: Essential but binary - either correct or not
- **Reasoning (40%)**: Most important - the core of "showing work"
- **Correctness (30%)**: Important but not always verifiable
- **Conciseness (10%)**: Nice to have, prevents verbosity

## Component Breakdown

### 1. Format Compliance Reward (20%)

**Purpose**: Ensure outputs follow the required XML-like format.

**Scoring**:
- 0.0: No format tags present
- 0.1: Some tags present but incomplete
- 0.3: All tags present but incorrect ordering
- 1.0: Perfect format with proper nesting
- +0.5: Bonus for non-empty content
- +0.5: Bonus for no extraneous text

**Implementation**:
```python
def format_reward(response):
    has_reasoning = "<reasoning>" in response and "</reasoning>" in response
    has_answer = "<answer>" in response and "</answer>" in response
    
    if has_reasoning and has_answer:
        # Check ordering and nesting
        if proper_order and proper_nesting:
            score = 1.0
            if non_empty_content:
                score += 0.5
            if no_extraneous_text:
                score += 0.5
            return min(score, 2.0) / 2.0  # Normalize to [0, 1]
    
    return partial_score
```

**Why It Matters**:
- Enables consistent parsing of model outputs
- Required for evaluation
- Makes outputs more interpretable

### 2. Reasoning Quality Reward (40%)

**Purpose**: Evaluate the quality and clarity of the reasoning process.

**Scoring Criteria**:

1. **Length Appropriateness (30%)**:
   - Too short (<50 chars): Incomplete reasoning
   - Optimal (50-2000 chars): Good explanation
   - Too long (>2000 chars): Verbose, unfocused

2. **Structure (20%)**:
   - Numbered lists (1., 2., 3.)
   - Step markers (Step 1, Step 2)
   - Sequential markers (First, Second, Finally)
   - Bullet points

3. **Logical Connectors (20%)**:
   - Causal: because, since, therefore, thus
   - Sequential: then, next, after
   - Conditional: if, when, given that
   - Conclusive: so, hence, consequently

4. **Domain-Specific Elements (10%)**:
   - Math: equations, calculations (=, +, -, ×, ÷)
   - Code: syntax elements, algorithms
   - Science: technical terms, processes

5. **Sentence Quality (20%)**:
   - Optimal: 3-15 sentences
   - Too few: Incomplete explanation
   - Too many: Overly verbose

**Implementation**:
```python
def reasoning_quality_reward(reasoning):
    score = 0.0
    
    # Length check
    if 50 <= len(reasoning) <= 2000:
        score += 0.3
    
    # Structure indicators
    if has_numbered_list(reasoning):
        score += 0.05
    if has_step_markers(reasoning):
        score += 0.05
    # ... more structure checks
    
    # Logical connectors
    connector_count = count_connectors(reasoning)
    score += min(connector_count * 0.05, 0.2)
    
    # Domain-specific
    if has_calculations(reasoning):
        score += 0.1
    
    # Sentence count
    sentences = count_sentences(reasoning)
    if 3 <= sentences <= 15:
        score += 0.2
    
    return min(score, 1.0)
```

**Why It Matters**:
- Core objective: teaching models to reason
- Differentiates good from mediocre explanations
- Encourages structured thinking

### 3. Answer Correctness Reward (30%)

**Purpose**: Verify the final answer is correct (when ground truth available).

**Scoring**:
- 1.0: Exact match
- 0.8: Fuzzy match (answer contains ground truth)
- 0.9: Numerical match within 5% tolerance
- 0.8+: High string similarity (>80%)
- 0.5: No ground truth available (neutral)
- 0.0: Incorrect answer

**Matching Strategies**:

1. **Exact Match**:
   ```python
   normalize(answer) == normalize(ground_truth)
   ```

2. **Substring Match**:
   ```python
   ground_truth in answer or answer in ground_truth
   ```

3. **Numerical Match**:
   ```python
   extract_number(answer) ≈ extract_number(ground_truth)
   ```

4. **Fuzzy String Match**:
   ```python
   SequenceMatcher(answer, ground_truth).ratio() > 0.8
   ```

**Normalization**:
- Lowercase
- Remove extra whitespace
- Remove punctuation
- Trim

**Why It Matters**:
- Ensures model learns correct reasoning patterns
- Provides strong signal for verifiable domains
- Balances with reasoning quality

### 4. Conciseness Reward (10%)

**Purpose**: Encourage efficient reasoning without unnecessary verbosity.

**Scoring**:
- Target length: 300 characters
- Tolerance: ±200 characters
- 1.0: Within optimal range (100-500 chars)
- Decreasing: As distance from target increases

**Formula**:
```python
def conciseness_reward(reasoning):
    target = 300
    tolerance = 200
    length = len(reasoning)
    
    if abs(length - target) <= tolerance:
        return 1.0
    
    distance = abs(length - target)
    penalty = distance / (target + tolerance)
    return max(0.0, 1.0 - penalty)
```

**Why It Matters**:
- Prevents overly verbose explanations
- Encourages focused reasoning
- Improves user experience

## Domain-Specific Adjustments

### Math Problems
```python
format_weight = 0.2
reasoning_weight = 0.35
correctness_weight = 0.40  # Higher - answers are verifiable
conciseness_weight = 0.05
```

### Creative Writing
```python
format_weight = 0.2
reasoning_weight = 0.60  # Higher - process matters more
correctness_weight = 0.10  # Lower - no ground truth
conciseness_weight = 0.10
```

### Code Generation
```python
format_weight = 0.2
reasoning_weight = 0.40
correctness_weight = 0.35  # Can test code
conciseness_weight = 0.05
```

## Reward Shaping Techniques

### 1. Curriculum Learning

Start with easier examples, gradually increase difficulty:

```python
# Early training: Higher format weight
epoch_1_weights = (0.4, 0.3, 0.2, 0.1)

# Mid training: Balance
epoch_2_weights = (0.2, 0.4, 0.3, 0.1)

# Late training: Focus on quality
epoch_3_weights = (0.1, 0.5, 0.3, 0.1)
```

### 2. Adaptive Weighting

Adjust weights based on model performance:

```python
if format_compliance < 0.8:
    format_weight *= 1.5  # Increase emphasis
if reasoning_quality > 0.9:
    reasoning_weight *= 0.8  # Decrease emphasis
```

### 3. Bonus Rewards

Additional rewards for exceptional outputs:

- **Exceptional reasoning**: +0.1 if reasoning_score > 0.95
- **Perfect format**: +0.05 if format_score == 1.0
- **Correct + well-explained**: +0.1 if both > 0.9

## Evaluation Metrics

Track these metrics during training:

1. **Average Reward**: Overall model performance
2. **Format Compliance Rate**: % of outputs with correct format
3. **Reasoning Quality**: Average reasoning score
4. **Answer Accuracy**: % correct (when verifiable)
5. **Reward Distribution**: Histogram of rewards

## Common Issues and Solutions

### Issue: Model ignores format

**Solution**:
- Increase format_weight to 0.3-0.4
- Add supervised pre-training on formatted examples
- Use more few-shot examples

### Issue: Reasoning too verbose

**Solution**:
- Increase conciseness_weight to 0.2
- Decrease target_length to 200
- Add penalty for excessive length

### Issue: Correct answers but poor reasoning

**Solution**:
- Increase reasoning_weight to 0.5
- Decrease correctness_weight to 0.2
- Add reasoning quality examples to training data

### Issue: Good reasoning but wrong answers

**Solution**:
- Increase correctness_weight to 0.4
- Add more verifiable examples
- Check data quality

## References

- [Rubrics as Rewards](https://arxiv.org/abs/2410.19105)
- [RLVR Paper](https://arxiv.org/abs/2410.19105)
- [Reward Modeling Best Practices](https://arxiv.org/abs/2204.05862)
