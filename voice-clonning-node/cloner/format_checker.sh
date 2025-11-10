#!/bin/bash

find . -type d -name "__pycache__" -exec rm -r {} +
# Update Black and isort to specific versions
echo "Updating Black and isort to specified versions..."
pip install black==25.1.0 isort==5.13.2
 
# Verify installed versions
echo "Verifying installed versions..."
BLACK_VERSION=$(black --version)
ISORT_VERSION=$(isort --version)
 
echo "Black version: $BLACK_VERSION"
echo "isort version: $ISORT_VERSION"
 
#run isort and black
isort --profile black .
 
# Run Black in check mode
echo "Running Black in check mode..."
black --check --verbose .
BLACK_EXIT_CODE=$?
 
# Run isort in check-only mode
echo "Running isort in check-only mode..."
isort --check-only --verbose --profile black .
ISORT_EXIT_CODE=$?
 
# Display results
if [ $BLACK_EXIT_CODE -eq 0 ] && [ $ISORT_EXIT_CODE -eq 0 ]; then
    echo "✅ All files are properly formatted!"
else
    echo "❌ Formatting issues detected."
    echo "To fix issues, run the following commands:"
    echo "  black ."
    echo "  isort --profile black ."
fi
 
# Exit with appropriate code
if [ $BLACK_EXIT_CODE -ne 0 ] || [ $ISORT_EXIT_CODE -ne 0 ]; then
    exit 1
else
    exit 0
fi