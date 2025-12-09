#!/bin/bash
# Setup script for MEDEC Bedrock Evaluation Infrastructure

set -e

echo "================================================================================"
echo "MEDEC Bedrock Evaluation Infrastructure - Setup"
echo "================================================================================"
echo ""

# Check Python version
echo "Checking Python version..."
python_version=$(python3 --version 2>&1 | awk '{print $2}')
echo "  Found Python $python_version"

# Check if pip is available
if ! command -v pip3 &> /dev/null; then
    echo "  Error: pip3 not found. Please install pip3."
    exit 1
fi

# Install dependencies
echo ""
echo "Installing Python dependencies..."
pip3 install -r requirements.txt

# Check AWS CLI
echo ""
echo "Checking AWS CLI..."
if command -v aws &> /dev/null; then
    aws_version=$(aws --version 2>&1)
    echo "  Found: $aws_version"
    
    # Test AWS credentials
    echo ""
    echo "Testing AWS credentials..."
    if aws sts get-caller-identity &> /dev/null; then
        echo "  ✓ AWS credentials configured correctly"
        aws sts get-caller-identity
    else
        echo "  ⚠ AWS credentials not configured or invalid"
        echo "  Run: aws configure"
    fi
else
    echo "  ⚠ AWS CLI not found. Install from: https://aws.amazon.com/cli/"
fi

# Check dataset
echo ""
echo "Checking MEDEC dataset..."
if [ -d "MEDEC-MS" ]; then
    echo "  ✓ MEDEC-MS directory found"
    test_file="MEDEC-MS/MEDEC-MS-TestSet-with-GroundTruth-and-ErrorType.csv"
    if [ -f "$test_file" ]; then
        lines=$(wc -l < "$test_file")
        echo "  ✓ Test set found with $lines lines"
    else
        echo "  ✗ Test set file not found: $test_file"
    fi
else
    echo "  ✗ MEDEC-MS directory not found"
    echo "  Dataset should be in: $(pwd)/MEDEC-MS/"
fi

# Create output directory
echo ""
echo "Creating output directories..."
mkdir -p evaluation_results
mkdir -p examples/comparison_results
echo "  ✓ Created evaluation_results/"

# Check Bedrock access
echo ""
echo "Testing Bedrock access (optional - requires AWS credentials)..."
if command -v aws &> /dev/null && aws sts get-caller-identity &> /dev/null; then
    echo "  Checking available Bedrock models..."
    # This requires AWS credentials and Bedrock permissions
    if aws bedrock list-foundation-models --region us-east-1 &> /dev/null 2>&1; then
        echo "  ✓ Bedrock API accessible"
    else
        echo "  ⚠ Cannot access Bedrock API"
        echo "  You may need to enable Bedrock in your AWS account"
        echo "  Visit: https://console.aws.amazon.com/bedrock"
    fi
else
    echo "  ⚠ Skipping (AWS credentials not configured)"
fi

# Summary
echo ""
echo "================================================================================"
echo "Setup Summary"
echo "================================================================================"
echo ""
echo "Next steps:"
echo ""
echo "1. Configure AWS credentials (if not done):"
echo "   $ aws configure"
echo ""
echo "2. Enable Bedrock model access:"
echo "   Visit: https://console.aws.amazon.com/bedrock"
echo "   Go to: Model access"
echo "   Request access for models you want to use"
echo ""
echo "3. Run a simple example:"
echo "   $ python3 examples/simple_example.py"
echo ""
echo "4. Or use the command-line tool:"
echo "   $ python3 run_evaluation.py --list-models"
echo "   $ python3 run_evaluation.py --model nova-pro --split test --num-examples 5"
echo ""
echo "5. Or explore the Jupyter notebook:"
echo "   $ jupyter notebook bedrock_benchmarking_demo.ipynb"
echo ""
echo "Documentation:"
echo "  - Quick start: examples/README.md"
echo "  - Full guide: BEDROCK_EVALUATION_README.md"
echo ""
echo "================================================================================"
