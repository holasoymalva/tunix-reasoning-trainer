# Google Tunix Hackathon - Teaching LLMs to Show Their Work

## 🎯 Project Overview

This project implements a complete training pipeline for the Google Tunix Hackathon, teaching language models to reason step-by-step using reinforcement learning. We fine-tune Gemma models (2B/3B) to generate explicit reasoning traces before providing answers.

## 🏆 Competition Goals

- **Primary Objective**: Train a model that shows its reasoning process in the format:
  ```
  <reasoning>step-by-step thinking process</reasoning>
  <answer>final answer</answer>
  ```
- **Model**: Gemma2 2B or Gemma3 1B
- **Framework**: Tunix (JAX-native library for LLM post-training)
- **Compute**: Single Kaggle TPU session (9 hours)

## 📁 Project Structure

```
tunix/
├── README.md                          # This file
├── requirements.txt                   # Python dependencies
├── setup.py                          # Package setup
├── config/                           # Configuration files
│   ├── grpo_config.py               # GRPO training configuration
│   ├── model_config.py              # Model architecture config
│   └── data_config.py               # Dataset configuration
├── src/                             # Source code
│   ├── __init__.py
│   ├── data/                        # Data processing
│   │   ├── __init__.py
│   │   ├── dataset_loader.py       # Load and prepare datasets
│   │   ├── prompt_templates.py     # Prompt engineering
│   │   └── data_augmentation.py    # Data augmentation strategies
│   ├── training/                    # Training pipeline
│   │   ├── __init__.py
│   │   ├── grpo_trainer.py         # GRPO training implementation
│   │   ├── reward_functions.py     # Custom reward functions
│   │   └── checkpointing.py        # Model checkpointing
│   ├── evaluation/                  # Evaluation scripts
│   │   ├── __init__.py
│   │   ├── evaluator.py            # Model evaluation
│   │   └── metrics.py              # Custom metrics
│   └── utils/                       # Utility functions
│       ├── __init__.py
│       ├── logging_utils.py        # Logging configuration
│       └── tpu_utils.py            # TPU utilities
├── notebooks/                       # Jupyter notebooks
│   ├── tunix_grpo_training.ipynb   # Main training notebook
│   └── evaluation_demo.ipynb       # Evaluation examples
├── data/                           # Data directory
│   ├── raw/                        # Raw datasets
│   ├── processed/                  # Processed datasets
│   └── examples/                   # Example prompts
├── outputs/                        # Training outputs
│   ├── checkpoints/               # Model checkpoints
│   ├── logs/                      # Training logs
│   └── results/                   # Evaluation results
└── docs/                          # Documentation
    ├── training_strategy.md       # Training approach
    ├── reward_design.md          # Reward function design
    └── hyperparameters.md        # Hyperparameter tuning
```

## 🚀 Quick Start

### 1. Installation

```bash
# Clone the repository
cd /Users/malva/projects/tunix

# Install dependencies
pip install -r requirements.txt

# Install the package
pip install -e .
```

### 2. Prepare Data

```bash
# Download and prepare training data
python src/data/dataset_loader.py --output data/processed
```

### 3. Train the Model

```bash
# Run training with GRPO
python src/training/grpo_trainer.py --config config/grpo_config.py
```

### 4. Evaluate

```bash
# Evaluate the trained model
python src/evaluation/evaluator.py --checkpoint outputs/checkpoints/final
```

## 📊 Training Strategy

### GRPO (Group Relative Policy Optimization)

We use GRPO as our primary training algorithm, which:
- Samples multiple outputs per prompt
- Computes relative rewards within each group
- Updates the policy to favor higher-reward outputs
- Reduces variance compared to standard REINFORCE

### Reward Function Composition

Our reward function combines multiple signals:

1. **Format Compliance** (20%): Ensures output follows `<reasoning>...</reasoning><answer>...</answer>` format
2. **Reasoning Quality** (40%): Evaluates logical coherence and step-by-step thinking
3. **Answer Correctness** (30%): Verifies final answer accuracy (for verifiable domains)
4. **Conciseness** (10%): Encourages efficient reasoning without unnecessary verbosity

### Data Strategy

- **Math Reasoning**: GSM8K, MATH dataset
- **Code Generation**: HumanEval, MBPP
- **General Reasoning**: ARC, HellaSwag
- **Creative Tasks**: Custom prompts for non-verifiable domains

## 🎛️ Key Hyperparameters

```python
# Model
model_name = "gemma2-2b"  # or "gemma3-1b"
max_output_tokens = 512

# Training
learning_rate = 1e-5
batch_size = 8
num_epochs = 3
warmup_steps = 100

# GRPO
num_samples_per_prompt = 4
temperature = 0.7
kl_coefficient = 0.1
```

## 📈 Expected Results

- **Format Compliance**: >95% of outputs follow the required format
- **Math Accuracy**: 60-70% on GSM8K (improved from baseline ~40%)
- **Reasoning Quality**: Coherent step-by-step traces with logical flow
- **Training Time**: ~6-8 hours on single Kaggle TPU

## 🎥 Video Content

Our submission video covers:
1. Introduction to reasoning traces and their importance
2. Tunix framework overview and setup
3. GRPO algorithm explanation
4. Reward function design rationale
5. Training process walkthrough
6. Results and model outputs
7. Reproducibility guide

## 📚 References

- [Tunix GitHub](https://github.com/google/tunix/)
- [Tunix Documentation](https://tunix.readthedocs.io/)
- [DeepSeek-R1 Paper](https://arxiv.org/abs/2501.12948)
- [RLVR Paper](https://arxiv.org/abs/2410.19105)
- [GRPO Starter Notebook](https://www.kaggle.com/code/windmaple/grpo-demo-gemma2-2b)

## 🤝 Contributing

This project is designed for the Google Tunix Hackathon. Feel free to:
- Experiment with different reward functions
- Try alternative training strategies
- Extend to new domains
- Improve prompt engineering

## 📝 License

MIT License - See LICENSE file for details

## 👥 Authors

- Your Name
- Team Members (if applicable)

## 🙏 Acknowledgments

- Google DeepMind for Gemma and Tunix
- Kaggle for TPU compute resources
- The open-source ML community

---

**Note**: This project is optimized for single Kaggle TPU session training. For multi-session training, see `docs/multi_session_training.md`.
