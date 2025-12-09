# Bedrock Evaluation Examples

This directory contains example scripts demonstrating various use cases of the MEDEC Bedrock evaluation infrastructure.

## Available Examples

### 1. Simple Example (`simple_example.py`)

Basic usage demonstrating:
- Dataset loading
- Model configuration
- Single model invocation
- Result interpretation

**Run:**
```bash
python examples/simple_example.py
```

**What it does:**
- Loads one test example from MEDEC
- Invokes Nova Pro model
- Displays the response and token usage
- Shows ground truth comparison

### 2. Reasoning Model Example (`reasoning_model_example.py`)

Advanced reasoning model demonstration:
- Extended thinking capabilities
- Thinking token analysis
- Thought process visualization

**Run:**
```bash
python examples/reasoning_model_example.py
```

**What it does:**
- Uses Nova Pro Reasoning model
- Shows the model's internal reasoning process
- Analyzes token distribution (input/output/thinking)
- Compares with ground truth

### 3. Model Comparison Example (`model_comparison_example.py`)

Multi-model comparison:
- Evaluates 5 different models
- Compares performance metrics
- Analyzes speed and efficiency

**Run:**
```bash
python examples/model_comparison_example.py
```

**What it does:**
- Runs Nova, Claude, and Mistral models
- Compares duration, tokens, and success rates
- Identifies fastest and most efficient models
- Saves detailed comparison results

**⚠️ Warning:** This example will consume AWS credits as it runs multiple models.

## Prerequisites

Before running examples, ensure:

1. **AWS Credentials Configured:**
   ```bash
   aws configure
   # OR
   export AWS_ACCESS_KEY_ID="your-key"
   export AWS_SECRET_ACCESS_KEY="your-secret"
   export AWS_REGION="us-east-1"
   ```

2. **Bedrock Access Enabled:**
   - Go to AWS Bedrock console
   - Request model access for models you want to use
   - Wait for approval (usually instant for most models)

3. **Dependencies Installed:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Dataset Available:**
   - MEDEC-MS dataset should be in `/projects/sandbox/MEDEC/MEDEC-MS/`

## Quick Start

**First time?** Start with the simple example:
```bash
cd /projects/sandbox/MEDEC
python examples/simple_example.py
```

If you get an error:
- Check AWS credentials: `aws sts get-caller-identity`
- Check Bedrock access: Visit AWS Console → Bedrock → Model access
- Check dataset: `ls -la MEDEC-MS/`

## Customization

### Change Model

Edit the example file and modify:
```python
model_config = get_model_config("nova-pro")  # Change to your model
```

Available models:
- `nova-lite`, `nova-pro`, `nova-micro`
- `nova-pro-reasoning`, `nova-premier-reasoning`
- `claude-3-haiku`, `claude-3-sonnet`, `claude-3-opus`
- `claude-3-5-sonnet`, `claude-3-5-sonnet-v2`
- `mistral-7b`, `mistral-large`, `mistral-large-2407`

### Change Region

```python
aws_config = AWSConfig(region="us-west-2")  # Your preferred region
```

### Change Number of Examples

In comparison example:
```python
results = evaluator.compare_models(
    model_configs=model_configs,
    split="test",
    task="all",
    num_examples=10  # Increase for more thorough evaluation
)
```

## Example Output

### Simple Example Output:
```
================================================================================
Simple Bedrock MEDEC Evaluation Example
================================================================================

1. Loading MEDEC dataset...
   Loaded 597 test examples

2. Sample example:
   Text ID: ms-test-0
   Has error: True
   Error type: causalOrganism

...

RESULTS
================================================================================

Model Response:
- Error Flag: 1
- Error Type: Causal Organism
- Error Sentence: Patient's symptoms are suspected to be due to hepatitis A.
- Corrected Sentence: Patient's symptoms are suspected to be due to Schistosoma mansoni.
...

Token Usage:
  Input tokens: 523
  Output tokens: 156
  Total: 679

✓ Evaluation completed successfully!
```

### Reasoning Model Output:
```
REASONING PROCESS (Model's Internal Thinking)
================================================================================
Let me analyze this clinical case step by step...
1. Patient presentation: 29-year-old with fevers, diarrhea, abdominal pain, rash
2. Travel history: Brazil, swimming and rafting
3. Suspected diagnosis: Hepatitis A
4. Evaluating likelihood...
...

FINAL ANSWER
================================================================================
- Error Flag: 1
- Error Type: causalOrganism
...

TOKEN USAGE BREAKDOWN
================================================================================
Input tokens:       523 ( 15.4%)
Output tokens:      156 (  4.6%)
Thinking tokens:   2721 ( 80.0%)
────────────────────────────────────────
Total tokens:      3400 (100.0%)
```

### Model Comparison Output:
```
COMPARISON RESULTS
================================================================================

1. Amazon Nova Lite
----------------------------------------
   Duration: 12.34 seconds
   Success rate: 100.0%
   Total tokens: 3,245
   Avg tokens/example: 649

2. Amazon Nova Pro
----------------------------------------
   Duration: 15.67 seconds
   Success rate: 100.0%
   Total tokens: 3,890
   Avg tokens/example: 778

...

ANALYSIS
================================================================================

Fastest: Amazon Nova Lite (12.34s)
Most token-efficient: Amazon Nova Lite (3,245 tokens)
Most thorough responses: Claude 3.5 Sonnet v2 (245 output tokens/example)

✓ Comparison completed successfully!
```

## Troubleshooting

### Error: "Unable to locate credentials"
```bash
# Configure AWS credentials
aws configure
# OR
export AWS_ACCESS_KEY_ID="your-key"
export AWS_SECRET_ACCESS_KEY="your-secret"
```

### Error: "User is not authorized"
- Go to AWS Bedrock console
- Enable model access for the models you want to use

### Error: "Rate exceeded"
- Add delays between requests
- Reduce number of examples
- Contact AWS support for rate limit increase

### Error: "Input is too long"
- Reduce `max_tokens` in model config
- Use a model with larger context window
- Truncate input text

## Next Steps

After running the examples:

1. **Explore the Jupyter notebook:**
   ```bash
   jupyter notebook bedrock_benchmarking_demo.ipynb
   ```

2. **Run full evaluation:**
   ```bash
   python run_evaluation.py --model nova-pro --split test --num-examples 50
   ```

3. **Customize for your needs:**
   - Modify prompts in `bedrock_evaluation/dataset.py`
   - Add new models in `bedrock_evaluation/config.py`
   - Implement custom metrics in `bedrock_evaluation/evaluator.py`

4. **Read the full documentation:**
   - `BEDROCK_EVALUATION_README.md` - Complete documentation
   - API reference in module docstrings

## Support

For questions or issues:
1. Check the main README: `BEDROCK_EVALUATION_README.md`
2. Review AWS Bedrock documentation
3. Check MEDEC dataset documentation
4. Open an issue in the repository
