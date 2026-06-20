#!/bin/bash

# Industrial Defect Classifier - Automated Training Pipeline
# This script runs the preprocessing and then starts the model training

echo "================================================"
echo "🔧 ISDC AUTOMATED TRAINING PIPELINE"
echo "================================================"

# 1. Run Preprocessing
bash scripts/preprocess.sh
if [ $? -ne 0 ]; then
    echo "❌ Preprocessing failed. Aborting training."
    exit 1
fi

# 2. Activate Virtual Environment (if exists)
if [ -d "idc/venv" ]; then
    echo "Activating virtual environment..."
    source idc/venv/Scripts/activate 2>/dev/null || source idc/venv/bin/activate
fi

# 3. Start PyTorch Training
echo "Starting Model Training (PyTorch + ResNet18)..."
python idc/train.py

# 4. Check Training Result
if [ $? -eq 0 ]; then
    echo "------------------------------------------------"
    echo "✅ Training Pipeline Finished Successfully!"
    echo "New model saved to idc/models/best_model.pth"
    echo "------------------------------------------------"
else
    echo "❌ Training failed. Check logs for details."
    exit 1
fi
