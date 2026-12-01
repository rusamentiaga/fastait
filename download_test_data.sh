#!/bin/bash
# download_irt_pvc_depth.sh
# Script to download and extract the IRT PVC depth dataset
# https://www.kaggle.com/datasets/ziangwei/irt-pvc-depth
# https://doi.org/10.3390/app132413093

set -e  # Exit immediately if a command fails

# Destination directory
DEST_DIR="data"
mkdir -p "$DEST_DIR"

# Download the dataset
ZIP_URL="https://www.kaggle.com/api/v1/datasets/download/ziangwei/irt-pvc-depth"
ZIP_FILE="$DEST_DIR/dataset.zip"
echo "Downloading $ZIP_FILE..."
curl --fail --location --retry 3 --output "$ZIP_FILE" "$ZIP_URL"

# Verify the archive integrity
echo "Verifying ZIP integrity..."
unzip -tq "$ZIP_FILE"

# Extract the dataset
echo "Extracting dataset to '$DEST_DIR'..."
unzip -o "$ZIP_FILE" -d "$DEST_DIR"

# Remove the zip file
echo "Cleaning up..."
rm "$ZIP_FILE"

echo "Download and extraction completed successfully."