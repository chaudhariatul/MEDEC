# AWS Bedrock MEDEC Evaluation Infrastructure

A comprehensive evaluation framework for testing AWS Bedrock models on the MEDEC (Medical Error Detection and Correction) dataset.

## Overview

This infrastructure provides:
- **Multi-model support**: Amazon Nova, Anthropic Claude, Mistral, and other Bedrock models
- **Reasoning model support**: Extended thinking capabilities for complex medical reasoning
- **Flexible evaluation**: Run on full or partial datasets with customizable parameters
- **Production-ready**: Error handling, retry logic, and comprehensive logging
- **Analysis tools**: Metrics calculation, cost estimation, and result visualization

## Features

### Supported Models

#### Amazon Nova Models
- `nova-pro`: High-performance general model
- `nova-lite`: Fast, cost-effective model
- `nova-micro`: Ultra-fast, minimal latency
- `nova-pro-reasoning`: Extended thinking for complex reasoning
- `nova-premier-reasoning`: Highest-capability reasoning model

#### Anthropic Claude Models
- `claude-3-opus`: Most capable Claude model
- `claude-3-5-sonnet`: Latest Sonnet with enhanced capabilities
- `claude-3-5-sonnet-v2`: Updated version with improvements
- `claude-3-haiku`: Fast and efficient
- `claude-3-sonnet`: Balanced performance

#### Mistral Models
- `mistral-7b`: Base instruction-tuned model
- `mixtral-8x7b`: Mixture of experts model
- `mistral-large`: Flagship large model
- `mistral-large-2407`: Latest version

### Model-Specific Features

#### Reasoning Models
Reasoning models (like Nova Pro Reasoning) include:
- **Extended thinking**: Internal reasoning process before final answer
- **Thinking tokens**: Separate token budget for reasoning (configurable)
- **Transparency**: Access to the model's thought process
- **Better accuracy**: Enhanced performance on complex medical tasks

#### Standard Models
Standard models provide:
- **Fast responses**: Lower latency
- **Cost efficiency**: Lower token usage
- **Reliable performance**: Well-tested on diverse tasks

## Installation

### Prerequisites
- Python 3.9+
- AWS account with Bedrock access
- AWS credentials configured

### Setup

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Configure AWS credentials (choose one method):

**Method 1: AWS CLI**
```bash
aws configure
```

**Method 2: Environment variables**
```bash
export AWS_ACCESS_KEY_ID="your-access-key"
export AWS_SECRET_ACCESS_KEY="your-secret-key"
export AWS_REGION="us-east-1"
```

**Method 3: AWS profile**
```bash
export AWS_PROFILE="your-profile-name"
```

3. Verify dataset access:
```bash
ls -la MEDEC-MS/
```

## Quick Start

### List Available Models
```bash
python run_evaluation.py --list-models
```

### Run Single Model Evaluation
```bash
# Evaluate Nova Pro on 10 test examples
python run_evaluation.py \
    --model nova-pro \
    --split test \
    --num-examples 10 \
    --show-example

# Evaluate with reasoning model
python run_evaluation.py \
    --model nova-pro-reasoning \
    --split test \
    --num-examples 10 \
    --show-example
```

### Compare Multiple Models
```bash
python run_evaluation.py \
    --compare \
    --models nova-pro claude-3-5-sonnet-v2 mistral-large-2407 \
    --num-examples 10
```

### Run Full Evaluation
```bash
# Evaluate on full test set (597 examples)
python run_evaluation.py \
    --model claude-3-5-sonnet-v2 \
    --split test \
    --output-dir ./results
```

## Usage Guide

### Python API

#### Basic Usage

```python
from bedrock_evaluation.config import get_model_config, AWSConfig
from bedrock_evaluation.bedrock_client import BedrockClient
from bedrock_evaluation.dataset import MEDECDataset
from bedrock_evaluation.evaluator import create_evaluator

# Configure AWS
aws_config = AWSConfig(region="us-east-1")

# Create evaluator
evaluator = create_evaluator(output_dir="./results")

# Get model configuration
model_config = get_model_config("nova-pro")

# Run evaluation
results = evaluator.evaluate(
    model_config=model_config,
    split="test",
    task="all",
    num_examples=10
)

# Access results
print(f"Success rate: {results['metrics']['success_rate']:.2%}")
print(f"Total tokens: {results['metrics']['total_tokens']:,}")
```

#### Single Model Invocation

```python
from bedrock_evaluation.bedrock_client import BedrockClient
from bedrock_evaluation.config import get_model_config
from bedrock_evaluation.dataset import create_prompt_for_task, get_system_prompt

# Initialize client
client = BedrockClient()

# Configure model
model_config = get_model_config("nova-pro-reasoning")

# Create prompt
prompt = "Analyze this clinical text for errors..."
system_prompt = get_system_prompt()

# Invoke model
response = client.invoke_model(
    prompt=prompt,
    model_config=model_config,
    system_prompt=system_prompt
)

# Access response
print(f"Response: {response['text']}")
if response.get('thinking'):
    print(f"Thinking: {response['thinking']}")
print(f"Tokens used: {response['usage']}")
```

#### Custom Model Configuration

```python
from bedrock_evaluation.config import ModelConfig

# Create custom configuration
custom_config = ModelConfig(
    model_id="us.amazon.nova-pro-v1:0",
    max_tokens=3000,
    temperature=0.5,  # More deterministic
    top_p=0.95,
    thinking_enabled=False,  # Disable for standard model
)

# Use with evaluator
results = evaluator.evaluate(
    model_config=custom_config,
    split="test",
    num_examples=10
)
```

#### Reasoning Model Configuration

```python
# Configure reasoning model with custom thinking budget
reasoning_config = ModelConfig(
    model_id="us.amazon.nova-premier-reasoning-v1:0",
    max_tokens=5000,
    temperature=0.7,
    thinking_enabled=True,
    max_thinking_tokens=8192,  # Large thinking budget
)

# Evaluate
results = evaluator.evaluate(
    model_config=reasoning_config,
    split="test",
    num_examples=10
)

# Access thinking process
for result in results['results']:
    if result.get('thinking'):
        print(f"Model's reasoning: {result['thinking']}")
```

### Jupyter Notebook

Launch the demo notebook:
```bash
jupyter notebook bedrock_benchmarking_demo.ipynb
```

The notebook includes:
1. Setup and configuration
2. Dataset exploration
3. Single model invocations
4. Model comparisons
5. Parameter tuning examples
6. Cost estimation
7. Results analysis

## Architecture

### Module Structure

```
bedrock_evaluation/
├── __init__.py              # Package initialization
├── config.py                # Configuration management
│   ├── AWSConfig            # AWS credentials and region
│   ├── ModelConfig          # Model-specific parameters
│   ├── EvaluationConfig     # Evaluation settings
│   └── BEDROCK_MODELS       # Pre-configured models
├── bedrock_client.py        # Bedrock API client
│   ├── BedrockClient        # Main client class
│   ├── invoke_model()       # Single invocation
│   ├── batch_invoke()       # Batch processing
│   └── Model-specific formatting methods
├── dataset.py               # MEDEC dataset handling
│   ├── MEDECDataset         # Dataset loader
│   ├── MEDECExample         # Data structure
│   ├── create_prompt_for_task()  # Prompt generation
│   └── get_system_prompt()  # System prompt
├── evaluator.py             # Evaluation orchestration
│   ├── MEDECEvaluator       # Main evaluator
│   ├── evaluate()           # Run evaluation
│   ├── compare_models()     # Multi-model comparison
│   └── Metrics calculation
└── utils.py                 # Utility functions
    ├── setup_logging()
    ├── print_example_result()
    ├── calculate_cost_estimate()
    └── Visualization helpers
```

### Data Flow

```
Input: Clinical Text
       ↓
Prompt Generation (dataset.py)
       ↓
Model Invocation (bedrock_client.py)
       ↓
[Model-specific formatting]
       ↓
AWS Bedrock API
       ↓
[Response parsing]
       ↓
Result Storage (evaluator.py)
       ↓
Metrics & Analysis (utils.py)
       ↓
Output: JSON/CSV Results
```

## Configuration

### AWS Configuration

```python
from bedrock_evaluation.config import AWSConfig

# Default configuration (uses AWS CLI/environment)
config = AWSConfig()

# Custom region
config = AWSConfig(region="us-west-2")

# Specific profile
config = AWSConfig(
    region="us-east-1",
    profile="my-profile"
)

# Direct credentials (not recommended for production)
config = AWSConfig(
    region="us-east-1",
    access_key_id="AKIA...",
    secret_access_key="secret..."
)
```

### Model Configuration

```python
from bedrock_evaluation.config import ModelConfig

# Standard model
standard_config = ModelConfig(
    model_id="anthropic.claude-3-5-sonnet-20241022-v2:0",
    max_tokens=4096,
    temperature=0.7,
    top_p=0.9
)

# Reasoning model
reasoning_config = ModelConfig(
    model_id="us.amazon.nova-pro-reasoning-v1:0",
    max_tokens=5000,
    temperature=0.7,
    thinking_enabled=True,
    max_thinking_tokens=4096
)
```

### Evaluation Configuration

```python
from bedrock_evaluation.config import EvaluationConfig

config = EvaluationConfig(
    dataset_path="/path/to/MEDEC-MS",
    output_dir="./evaluation_results",
    batch_size=1,
    max_retries=3,
    retry_delay=1.0,
    save_intermediate=True,
    verbose=True
)
```

## Output Format

### Result Structure

Each evaluation produces two output files:

**JSON file**: Complete results with metadata
```json
{
  "model_id": "us.amazon.nova-pro-v1:0",
  "split": "test",
  "task": "all",
  "num_examples": 10,
  "start_time": "2024-01-15T10:30:00",
  "end_time": "2024-01-15T10:35:30",
  "duration_seconds": 330.5,
  "results": [
    {
      "text_id": "ms-test-0",
      "input_text": "Clinical text...",
      "ground_truth": {
        "error_flag": 1,
        "error_type": "causalOrganism",
        "error_sentence": "...",
        "corrected_sentence": "..."
      },
      "model_response": "Model's analysis...",
      "thinking": "Model's reasoning process...",
      "usage": {
        "inputTokens": 523,
        "outputTokens": 156,
        "thinkingTokens": 0
      }
    }
  ],
  "metrics": {
    "total_examples": 10,
    "successful_invocations": 10,
    "success_rate": 1.0,
    "total_tokens": 6790,
    "avg_input_tokens_per_example": 520.5,
    "avg_output_tokens_per_example": 158.5
  }
}
```

**CSV file**: Tabular format for analysis
- Easy import into spreadsheets
- Compatible with pandas
- Columns include all result fields

## Advanced Usage

### Custom Prompts

```python
from bedrock_evaluation.dataset import MEDECExample

# Create custom prompt
def create_custom_prompt(example: MEDECExample) -> str:
    return f"""
    As a medical expert, analyze this clinical text:
    
    {example.text}
    
    Identify any medical errors and provide corrections.
    """

# Use with client
prompt = create_custom_prompt(example)
response = client.invoke_model(prompt, model_config)
```

### Batch Processing

```python
# Process multiple prompts efficiently
prompts = [create_prompt_for_task(ex) for ex in examples]

responses = client.batch_invoke(
    prompts=prompts,
    model_config=model_config,
    system_prompt=system_prompt,
    progress_callback=lambda i, total, result: print(f"{i}/{total} completed")
)
```

### Error Handling

```python
try:
    results = evaluator.evaluate(
        model_config=model_config,
        split="test",
        num_examples=10
    )
except Exception as e:
    logger.error(f"Evaluation failed: {e}")
    # Handle error (retry, alert, etc.)
```

### Cost Monitoring

```python
from bedrock_evaluation.utils import calculate_cost_estimate

# Estimate costs for planned evaluation
usage = {
    'inputTokens': 5000,
    'outputTokens': 2000,
    'thinkingTokens': 3000
}

cost = calculate_cost_estimate(usage, "us.amazon.nova-pro-v1:0")
print(f"Estimated cost: ${cost['total_cost_usd']:.4f}")
```

## Best Practices

### 1. Start Small
```python
# Test with small samples first
results = evaluator.evaluate(
    model_config=model_config,
    split="test",
    num_examples=5  # Start with 5 examples
)
```

### 2. Monitor Costs
```python
# Track token usage
total_cost = 0
for result in results['results']:
    usage = result.get('usage', {})
    cost = calculate_cost_estimate(usage, model_id)
    total_cost += cost['total_cost_usd']
print(f"Total cost: ${total_cost:.4f}")
```

### 3. Use Appropriate Models
- **Nova Lite/Micro**: Simple detection tasks
- **Nova Pro**: Complex analysis
- **Nova Pro Reasoning**: Medical reasoning tasks
- **Claude Sonnet**: Balanced performance
- **Claude Opus**: Highest accuracy needs
- **Mistral**: Cost-effective alternative

### 4. Tune Parameters
```python
# For deterministic outputs
config.temperature = 0.3

# For creative responses
config.temperature = 0.9

# For longer responses
config.max_tokens = 8000
```

### 5. Save Intermediate Results
```python
# Enable intermediate saves every 10 examples
eval_config.save_intermediate = True
```

## Troubleshooting

### Common Issues

**1. Authentication Errors**
```
Error: Unable to locate credentials
```
Solution: Configure AWS credentials properly

**2. Model Access Denied**
```
Error: User is not authorized to perform: bedrock:InvokeModel
```
Solution: Request model access in AWS Bedrock console

**3. Throttling**
```
Error: Rate exceeded
```
Solution: Add delays or implement exponential backoff
```python
eval_config.retry_delay = 2.0
eval_config.max_retries = 5
```

**4. Token Limits**
```
Error: Input is too long
```
Solution: Reduce max_tokens or truncate prompts

### Debug Mode

Enable verbose logging:
```python
from bedrock_evaluation.utils import setup_logging
setup_logging(level="DEBUG")
```

Or via command line:
```bash
python run_evaluation.py --model nova-pro --verbose
```

## Performance Optimization

### 1. Parallel Processing
For large-scale evaluations, consider parallel processing:
```python
# Not included in basic implementation
# Consider using multiprocessing or async for production
```

### 2. Caching
Cache responses to avoid redundant API calls:
```python
# Implement response caching layer
# Store results in database or file system
```

### 3. Batch Optimization
Use batch_invoke for multiple examples:
```python
responses = client.batch_invoke(
    prompts=prompts,
    model_config=model_config
)
```

## Contributing

When adding new models:

1. Add model configuration to `config.py`:
```python
"new-model": ModelConfig(
    model_id="provider.new-model-v1:0",
    max_tokens=4096,
    temperature=0.7,
)
```

2. Add model-specific formatting if needed in `bedrock_client.py`

3. Update documentation

## License

See main repository LICENSE file.

## Citation

If you use this evaluation infrastructure in your research, please cite the MEDEC paper:

```bibtex
@article{medec,
  author     = {Asma {Ben Abacha} and Wen-wai Yim and Yujuan Fu and Zhaoyi Sun and Meliha Yetisgen and Fei Xia and Thomas Lin},
  title      = {MEDEC: A Benchmark for Medical Error Detection and Correction in Clinical Notes},
  journal    = {CoRR}, 
  eprinttype = {arXiv},
  url        = {https://arxiv.org/pdf/2412.19260}, 
  year       = {2024}
}
```

## Support

For issues or questions:
1. Check this README and troubleshooting section
2. Review AWS Bedrock documentation
3. Check MEDEC dataset documentation
4. Open an issue in the repository

## Additional Resources

- [AWS Bedrock Documentation](https://docs.aws.amazon.com/bedrock/)
- [MEDEC Dataset Paper](https://arxiv.org/pdf/2412.19260)
- [MEDIQA-CORR Shared Task](https://github.com/abachaa/MEDIQA-CORR-2024)
- [Evaluation Metrics](https://github.com/abachaa/MEDIQA-CORR-2024/tree/main/evaluation)
