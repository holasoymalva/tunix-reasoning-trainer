# Training Strategy

## Overview

Our training strategy for teaching LLMs to show their work combines **Group Relative Policy Optimization (GRPO)** with carefully designed reward functions and data curation.

## GRPO Algorithm

### What is GRPO?

GRPO is a reinforcement learning algorithm specifically designed for language model fine-tuning. It improves upon standard REINFORCE by:

1. **Group-based sampling**: For each prompt, sample multiple outputs (typically 4-8)
2. **Relative rewards**: Compute rewards relative to the group mean, reducing variance
3. **Stable updates**: More stable gradient estimates compared to absolute rewards

### Why GRPO for Reasoning?

- **Exploration**: Multiple samples per prompt encourage diverse reasoning approaches
- **Variance reduction**: Relative rewards make training more stable
- **Efficiency**: Works well with limited compute (single TPU session)
- **Quality**: Naturally encourages better outputs through comparison

## Training Pipeline

### Phase 1: Data Preparation (30 minutes)

1. **Load datasets**:
   - GSM8K (math reasoning)
   - MATH dataset (advanced math)
   - ARC Challenge (general reasoning)
   - Custom creative prompts

2. **Process and format**:
   - Convert to prompt-response pairs
   - Add domain-specific instructions
   - Include few-shot examples
   - Format targets with `<reasoning>` and `<answer>` tags

3. **Augmentation**:
   - Paraphrase questions
   - Add contextual information
   - Vary formatting
   - Increase dataset size by 50%

4. **Split**:
   - Train: 85%
   - Validation: 10%
   - Test: 5%

### Phase 2: Model Initialization (15 minutes)

1. **Load base model**:
   - Gemma2 2B or Gemma3 1B
   - Use bfloat16 for TPU efficiency
   - Enable flash attention for speed

2. **Setup tokenizer**:
   - Add special tokens if needed
   - Configure padding and truncation

3. **Initialize optimizer**:
   - AdamW with weight decay
   - Learning rate: 1e-5
   - Warmup: 100 steps

### Phase 3: GRPO Training (6-7 hours)

For each training step:

1. **Sample prompts** from training data (batch_size=8)

2. **Generate outputs**:
   - Sample 4 outputs per prompt
   - Temperature: 0.7
   - Max tokens: 512

3. **Compute rewards**:
   - Format compliance: 20%
   - Reasoning quality: 40%
   - Answer correctness: 30%
   - Conciseness: 10%

4. **Calculate advantages**:
   - Normalize rewards within each group
   - Compute advantages relative to group mean

5. **Update policy**:
   - Compute policy gradient
   - Add KL penalty (coefficient: 0.1)
   - Clip gradients (max_norm: 1.0)
   - Update model parameters

6. **Logging**:
   - Log rewards, KL divergence, loss
   - Save examples to TensorBoard
   - Track format compliance rate

### Phase 4: Evaluation (30 minutes)

1. **Generate on validation set**:
   - Use greedy decoding (temperature=0)
   - Generate reasoning + answer

2. **Compute metrics**:
   - Format compliance rate
   - Average reward
   - Answer accuracy (when ground truth available)
   - Reasoning quality score

3. **Save checkpoint** if best model

### Phase 5: Final Evaluation (30 minutes)

1. **Test set evaluation**
2. **Qualitative analysis** of outputs
3. **Save final model**

## Hyperparameters

### Model Configuration
```python
model_name = "google/gemma-2-2b"
max_new_tokens = 512
use_flash_attention = True
bf16 = True
```

### Training Configuration
```python
learning_rate = 1e-5
batch_size = 8
gradient_accumulation_steps = 4
num_epochs = 3
warmup_steps = 100
```

### GRPO Configuration
```python
num_samples_per_prompt = 4
temperature = 0.7
kl_coefficient = 0.1
clip_range = 0.2
```

### Reward Weights
```python
format_weight = 0.2
reasoning_weight = 0.4
correctness_weight = 0.3
conciseness_weight = 0.1
```

## Expected Timeline (9-hour TPU session)

| Phase | Duration | Cumulative |
|-------|----------|------------|
| Data preparation | 30 min | 0:30 |
| Model initialization | 15 min | 0:45 |
| GRPO training | 6-7 hours | 7:00 |
| Validation | 30 min | 7:30 |
| Final evaluation | 30 min | 8:00 |
| Buffer | 1 hour | 9:00 |

## Optimization Strategies

### For Limited Compute

1. **Reduce max_new_tokens**: 512 → 256
2. **Increase batch_size**: 8 → 16 (for smaller model)
3. **Reduce num_samples_per_prompt**: 4 → 2
4. **Use gradient checkpointing**: Save memory
5. **Mixed precision**: bfloat16 on TPU

### For Better Quality

1. **Increase num_samples_per_prompt**: 4 → 8
2. **More training steps**: 3 epochs → 5 epochs
3. **Better data curation**: Focus on high-quality examples
4. **Curriculum learning**: Start with easier examples
5. **Ensemble**: Train multiple models and ensemble

## Multi-Session Training

For participants who want to push the envelope:

1. **Session 1**: Train for 3 epochs, save checkpoint
2. **Session 2**: Load checkpoint, train for 3 more epochs
3. **Session 3**: Final fine-tuning with best hyperparameters

### Checkpoint Management

```python
# Save checkpoint
checkpoint = {
    'model_state_dict': model.state_dict(),
    'optimizer_state_dict': optimizer.state_dict(),
    'epoch': epoch,
    'step': step,
    'best_reward': best_reward,
}
save_checkpoint(checkpoint, 'checkpoint_epoch_3.pt')

# Load checkpoint
checkpoint = load_checkpoint('checkpoint_epoch_3.pt')
model.load_state_dict(checkpoint['model_state_dict'])
optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
start_epoch = checkpoint['epoch'] + 1
```

## Troubleshooting

### Low Format Compliance

- Increase `format_weight` to 0.3-0.4
- Add more few-shot examples
- Pre-train with supervised learning on formatted examples

### Poor Reasoning Quality

- Increase `reasoning_weight` to 0.5
- Curate higher-quality reasoning examples
- Add reasoning quality examples to few-shot

### Training Instability

- Reduce learning rate: 1e-5 → 5e-6
- Increase warmup steps: 100 → 200
- Reduce KL coefficient: 0.1 → 0.05
- Use gradient clipping more aggressively

### Out of Memory

- Reduce batch_size: 8 → 4
- Reduce max_new_tokens: 512 → 256
- Enable gradient checkpointing
- Reduce num_samples_per_prompt: 4 → 2

## References

- [GRPO Paper](https://arxiv.org/abs/2402.03300)
- [DeepSeek-R1](https://arxiv.org/abs/2501.12948)
- [RLVR](https://arxiv.org/abs/2410.19105)
- [Tunix Documentation](https://tunix.readthedocs.io/)
