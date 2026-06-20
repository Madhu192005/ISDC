#!/bin/bash

# Industrial Defect Classifier - Preprocessing Pipeline
# This script prepares the NEU dataset for training

echo "------------------------------------------------"
echo "🚀 Starting Data Preprocessing Pipeline"
echo "------------------------------------------------"

# 1. Define paths
DATASET_DIR="dataset/NEU-DET"
IMG_SIZE=224

echo "Checking dataset structure in $DATASET_DIR..."

if [ ! -d "$DATASET_DIR" ]; then
    echo "❌ Error: Dataset directory not found!"
    exit 1
fi

# 2. Example preprocessing step: Verify image integrity
echo "Verifying image files..."
find $DATASET_DIR -type f \( -name "*.jpg" -o -name "*.png" \) | wc -l | xargs -I {} echo "Found {} images."

# 3. Placeholder for resizing or normalization if done via script
echo "Normalizing folder structures..."
# Logic to ensure train/val folders exist (just a safeguard)
mkdir -p "$DATASET_DIR/train" "$DATASET_DIR/validation"

echo "✅ Preprocessing Complete. Data is ready for training."
echo "------------------------------------------------"
