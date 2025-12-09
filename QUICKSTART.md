# Quick Start Guide - AWS Bedrock MEDEC Evaluation

Get started with the MEDEC Bedrock evaluation infrastructure in 5 minutes.

## Prerequisites

- Python 3.9 or higher
- AWS account with Bedrock access
- MEDEC dataset (already included in this repository)

## Step 1: Install Dependencies

```bash
# Install required Python packages
pip install boto3 pandas numpy tqdm jupyter matplotlib seaborn scikit-learn

# Or use the requirements file
pip install -r requirements.txt
```

## Step 2: Configure AWS Credentials

Choose one of these methods:

### Option A: AWS CLI (Recommended)
```bash
aws configure
# Enter your AWS Access Key ID
# Enter your AWS Secret Access Key
# Enter default region (e.g., us-east-1)
# Enter default output format (json)
```

### Option B: Environment Variables
```bash
export AWS_ACCESS_KEY_ID="your-access-key-id"
export AWS_SECRET_ACCESS_KEY="your-secret-access-key"
export AWS_REGION="us-east-1"
```

### Option C: AWS Profile
```bash
# Add to ~/.aws/credentials
[my-profile]
aws_access_key_id = your-access-key-id
aws_secret_access_key = your-secret-access-key

# Then use
export AWS_PROFILE=my-profile
```

## Step 3: Enable Bedrock Model Access

1. Go to [AWS Bedrock Console](https://console.aws.amazon.com/bedrock)
2. Navigate to "Model access" in the left sidebar
3. Click "Manage model access"
4. Select the models you want to use:
   - Amazon Nova models
   - Anthropic Claude models
   - Mistral models
5. Click "Request model access"
6. Wait for approval (usually instant for most models)

## Step 4: Verify Setup

```bash
# Run the test suite
python3 test_infrastructure.py

# Or run the setup script
./setup_evaluation.sh
```

## Step 5: Run Your First Evaluation

### A. Simple Command-Line Evaluation

```bash
# List available models
python3 run_evaluation.py --list-models

# Evaluate Nova Pro on 5 test examples
python3 run_evaluation.py \
    --model nova-pro \
    --split test \
    --num-examples 5 \
    --show-example
```

### B. Run a Python Example

```bash
# Simple single-model example
python3 examples/simple_example.py

# Reasoning model with thinking process
python3 examples/reasoning_model_example.py

# Compare multiple models (will use AWS credits)
python3 examples/model_comparison_example.py
```

### C. Use the Jupyter Notebook

```bash
# Start Jupyter
jupyter notebook bedrock_benchmarking_demo.ipynb

# Or use Jupyter Lab
jupyter lab bedrock_benchmarking_demo.ipynb
```

## Basic Python Usage

```python
from bedrock_evaluation.config import get_model_config
from bedrock_evaluation.evaluator import create_evaluator

# Create evaluator
evaluator = create_evaluator(output_dir="./results")

# Get model configuration
model_config = get_model_config("nova-pro")

# Run evaluation
results = evaluator.evaluate(
    model_config=model_config,
    split="test",
    num_examples=10
)

# View results
print(f"Success rate: {results['metrics']['success_rate']:.2%}")
print(f"Total tokens: {results['metrics']['total_tokens']:,}")
```

## Common Use Cases

### 1. Quick Test with Reasoning Model

```bash
python3 run_evaluation.py \
    --model nova-pro-reasoning \
    --split test \
    --num-examples 3 \
    --show-example \
    --verbose
```

### 2. Compare Multiple Models

```bash
python3 run_evaluation.py \
    --compare \
    --models nova-pro claude-3-5-sonnet-v2 mistral-large-2407 \
    --num-examples 5
```

### 3. Full Test Set Evaluation

```bash
python3 run_evaluation.py \
    --model claude-3-5-sonnet-v2 \
    --split test \
    --output-dir ./full_results
```

### 4. Custom Model Configuration

```python
from bedrock_evaluation.config import ModelConfig
from bedrock_evaluation.evaluator import create_evaluator

# Create custom configuration
custom_config = ModelConfig(
    model_id="us.amazon.nova-pro-v1:0",
    max_tokens=3000,
    temperature=0.5,  # More deterministic
    top_p=0.95
)

# Run evaluation
evaluator = create_evaluator()
results = evaluator.evaluate(
    model_config=custom_config,
    split="test",
    num_examples=10
)
```

## Available Models

### Amazon Nova
- `nova-micro` - Ultra-fast, minimal latency
- `nova-lite` - Fast and cost-effective
- `nova-pro` - High-performance general model
- `nova-pro-reasoning` - Extended thinking capabilities
- `nova-premier-reasoning` - Highest-capability reasoning

### Anthropic Claude
- `claude-3-haiku` - Fast and efficient
- `claude-3-sonnet` - Balanced performance
- `claude-3-opus` - Most capable
- `claude-3-5-sonnet` - Latest with enhancements
- `claude-3-5-sonnet-v2` - Updated version

### Mistral
- `mistral-7b` - Base instruction model
- `mixtral-8x7b` - Mixture of experts
- `mistral-large` - Flagship model
- `mistral-large-2407` - Latest version

## Understanding Results

### Output Files

Each evaluation creates two files:

1. **JSON file**: Complete results with metadata
   - Location: `evaluation_results/`
   - Contains: Full responses, usage stats, timestamps
   - Use for: Detailed analysis, debugging

2. **CSV file**: Tabular format
   - Location: `evaluation_results/`
   - Contains: Results in spreadsheet format
   - Use for: Excel analysis, plotting

### Key Metrics

- **Success Rate**: % of successful API calls
- **Total Tokens**: Input + Output + Thinking tokens
- **Avg Tokens per Example**: Average resource usage
- **Duration**: Time taken for evaluation

### Reasoning Model Metrics

Reasoning models provide additional information:

- **Thinking Tokens**: Tokens used for internal reasoning
- **Thinking Process**: The model's reasoning steps
- **Higher Accuracy**: Better performance on complex tasks
- **Higher Cost**: More tokens used

## Troubleshooting

### Error: "Unable to locate credentials"
**Solution**: Configure AWS credentials (see Step 2)

### Error: "User is not authorized to perform: bedrock:InvokeModel"
**Solution**: Enable model access in Bedrock console (see Step 3)

### Error: "Rate exceeded"
**Solution**: 
- Add delays: `eval_config.retry_delay = 2.0`
- Reduce examples: `--num-examples 5`
- Contact AWS support for limit increase

### Error: "No module named 'pandas'"
**Solution**: Install dependencies
```bash
pip install -r requirements.txt
```

### Error: "Input is too long"
**Solution**: Reduce max_tokens in model config
```python
model_config.max_tokens = 2048
```

## Cost Considerations

### Approximate Costs (per 1K tokens)

**Amazon Nova:**
- Micro: $0.000035 input, $0.00014 output
- Lite: $0.00006 input, $0.00024 output
- Pro: $0.0008 input, $0.0032 output

**Anthropic Claude:**
- Haiku: $0.00025 input, $0.00125 output
- Sonnet: $0.003 input, $0.015 output
- Opus: $0.015 input, $0.075 output

**Mistral:**
- 7B: $0.00015 input, $0.0002 output
- Large: $0.004 input, $0.012 output

**Note**: Prices are approximate. Check AWS pricing for current rates.

### Cost Estimation

```python
from bedrock_evaluation.utils import calculate_cost_estimate

usage = {
    'inputTokens': 5000,
    'outputTokens': 2000,
    'thinkingTokens': 3000
}

cost = calculate_cost_estimate(usage, "us.amazon.nova-pro-v1:0")
print(f"Estimated cost: ${cost['total_cost_usd']:.4f}")
```

## Next Steps

1. **Read Full Documentation**: `BEDROCK_EVALUATION_README.md`
2. **Explore Examples**: Check `examples/README.md`
3. **Try Jupyter Notebook**: `bedrock_benchmarking_demo.ipynb`
4. **Customize Prompts**: Edit `bedrock_evaluation/dataset.py`
5. **Add New Models**: Update `bedrock_evaluation/config.py`

## Getting Help

- **Documentation**: Read `BEDROCK_EVALUATION_README.md`
- **Examples**: Check `examples/` directory
- **AWS Bedrock Docs**: https://docs.aws.amazon.com/bedrock/
- **MEDEC Paper**: https://arxiv.org/pdf/2412.19260

## Summary

You should now be able to:
- ✓ Configure AWS credentials
- ✓ Run evaluations on MEDEC dataset
- ✓ Compare different model types
- ✓ Use reasoning models with extended thinking
- ✓ Analyze results and estimate costs

**Happy benchmarking!** 🚀
