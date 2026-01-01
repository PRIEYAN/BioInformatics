#!/bin/bash
# Quick setup script for Kaggle API

echo "=========================================="
echo "Kaggle API Setup Script"
echo "=========================================="
echo ""
echo "Step 1: Download kaggle.json from:"
echo "  https://www.kaggle.com/settings -> API -> Create New Token"
echo ""
echo "Step 2: After downloading, run this script with the path to kaggle.json:"
echo "  ./setup_kaggle.sh /path/to/downloaded/kaggle.json"
echo ""

if [ -z "$1" ]; then
    echo "No file path provided."
    echo "Usage: ./setup_kaggle.sh /path/to/kaggle.json"
    exit 1
fi

KAGGLE_FILE="$1"
KAGGLE_DIR="$HOME/.kaggle"

# Check if file exists
if [ ! -f "$KAGGLE_FILE" ]; then
    echo "Error: File not found: $KAGGLE_FILE"
    exit 1
fi

# Create .kaggle directory
mkdir -p "$KAGGLE_DIR"
echo "Created directory: $KAGGLE_DIR"

# Copy file
cp "$KAGGLE_FILE" "$KAGGLE_DIR/kaggle.json"
echo "Copied kaggle.json to: $KAGGLE_DIR/kaggle.json"

# Set permissions
chmod 600 "$KAGGLE_DIR/kaggle.json"
echo "Set permissions to 600"

# Verify
if [ -f "$KAGGLE_DIR/kaggle.json" ]; then
    echo ""
    echo "✓ Setup complete!"
    echo "✓ kaggle.json is now in: $KAGGLE_DIR/kaggle.json"
    echo ""
    echo "Test with: kaggle datasets list --max-size 1"
else
    echo "Error: Setup failed"
    exit 1
fi
