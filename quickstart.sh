#!/bin/bash

# Quick Start Script for Tunix Hackathon Project
# This script sets up the environment and prepares data

set -e  # Exit on error

echo "🚀 Tunix Hackathon - Quick Start"
echo "================================"
echo ""

# Check Python version
echo "Checking Python version..."
python_version=$(python3 --version 2>&1 | awk '{print $2}')
echo "✓ Python version: $python_version"
echo ""

# Create virtual environment
if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv venv
    echo "✓ Virtual environment created"
else
    echo "✓ Virtual environment already exists"
fi
echo ""

# Activate virtual environment
echo "Activating virtual environment..."
source venv/bin/activate
echo "✓ Virtual environment activated"
echo ""

# Upgrade pip
echo "Upgrading pip..."
pip install --upgrade pip -q
echo "✓ pip upgraded"
echo ""

# Install dependencies
echo "Installing dependencies..."
echo "This may take a few minutes..."
pip install -r requirements.txt -q
echo "✓ Dependencies installed"
echo ""

# Install package in development mode
echo "Installing package in development mode..."
pip install -e . -q
echo "✓ Package installed"
echo ""

# Create necessary directories
echo "Creating directory structure..."
mkdir -p data/raw
mkdir -p data/processed
mkdir -p data/cache
mkdir -p outputs/checkpoints
mkdir -p outputs/logs
mkdir -p outputs/results
echo "✓ Directories created"
echo ""

# Prepare datasets
echo "Preparing datasets..."
echo "This will download and process training data..."
python src/data/dataset_loader.py --output data/processed
echo "✓ Datasets prepared"
echo ""

# Run tests (if available)
if [ -f "tests/test_rewards.py" ]; then
    echo "Running tests..."
    pytest tests/ -v
    echo "✓ Tests passed"
    echo ""
fi

echo "================================"
echo "✅ Setup complete!"
echo ""
echo "Next steps:"
echo "1. Review the README.md for project overview"
echo "2. Check docs/ for detailed documentation"
echo "3. Open notebooks/tunix_grpo_training.ipynb in Jupyter"
echo "4. Or run training directly: python src/training/grpo_trainer.py"
echo ""
echo "For Kaggle submission:"
echo "1. Upload the notebook to Kaggle"
echo "2. Attach TPU accelerator"
echo "3. Run the notebook"
echo "4. Save the checkpoint as a Kaggle model"
echo ""
echo "Happy hacking! 🎉"
