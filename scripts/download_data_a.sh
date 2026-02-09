#!/bin/bash

# Download dataset from Kaggle to raw/data_a directory
# Dataset: Criteo Attribution Modeling
# URL: https://www.kaggle.com/datasets/sharatsachin/criteo-attribution-modeling/data

# Instructions
echo "To download the Kaggle dataset, you need to set up Kaggle API credentials."
echo ""
echo "Follow these steps:"
echo ""
echo "1. Go to https://www.kaggle.com/"
echo "2. Sign in with your account"
echo "3. Click on your profile picture (top right)"
echo "4. Select 'Settings'"
echo "5. Scroll down to 'API' section"
echo "6. Click 'Create New API Token'"
echo "7. Use 'export KAGGLE_API_TOKEN=xxx' before running sh"
echo ""

# Exit immediately if a command exits with a non-zero status
set -e

# Target directory to store the dataset
DATA_DIR="data/raw/data_a"

# Kaggle dataset identifier
DATASET="sharatsachin/criteo-attribution-modeling"

# Create the target directory if it does not exist
echo "Creating directory: ${DATA_DIR}"
mkdir -p "${DATA_DIR}"

# Download the dataset from Kaggle to the target directory
echo "Downloading dataset from Kaggle..."
kaggle datasets download -d "${DATASET}" -p "${DATA_DIR}"

# Completion message
echo "✅ Dataset downloaded to ${DATA_DIR} (zip files only, not extracted)"