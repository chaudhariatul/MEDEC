# 🚀 Start Here - AWS Bedrock MEDEC Evaluation

Welcome! You've just received a complete evaluation infrastructure for running AWS Bedrock models on the MEDEC medical error detection dataset.

## ⚡ Quick Navigation

**Choose your path:**

### 🆕 First Time Here?
→ Read: [`QUICKSTART.md`](QUICKSTART.md) (5 minutes)  
→ Then run: `python3 examples/simple_example.py`

### 👨‍💻 Developer?
→ Read: [`BEDROCK_EVALUATION_README.md`](BEDROCK_EVALUATION_README.md)  
→ Check: [`PROJECT_STRUCTURE.md`](PROJECT_STRUCTURE.md)

### 🔬 Researcher?
→ Use: `python3 run_evaluation.py --help`  
→ Explore: `bedrock_benchmarking_demo.ipynb`

## 📦 What's Included

```
✅ 6 Core Python Modules (~1,350 lines)
   - AWS Bedrock client with retry logic
   - MEDEC dataset handling
   - Evaluation orchestration
   - Configuration management
   - Analysis utilities

✅ 14 Pre-configured Models
   - Amazon Nova (standard + reasoning)
   - Anthropic Claude (all versions)
   - Mistral (all versions)

✅ 3 Ready-to-Run Examples
   - Simple single-model evaluation
   - Reasoning model demonstration
   - Multi-model comparison

✅ Complete Documentation (~2,000 lines)
   - API reference
   - Quick start guide
   - Architecture overview
   - Usage examples

✅ Command-Line Tools
   - Evaluation runner
   - Setup verification
   - Test suite

✅ Jupyter Notebook
   - Interactive demonstrations
   - Visualization examples
```

## 🏃 Get Started in 3 Steps

### Step 1: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 2: Configure AWS
```bash
aws configure
# Enter your AWS credentials
```

### Step 3: Run Your First Evaluation
```bash
# List available models
python3 run_evaluation.py --list-models

# Run a quick test (requires AWS Bedrock access)
python3 examples/simple_example.py
```

## 🎯 Common Use Cases

### Evaluate a Single Model
```bash
python3 run_evaluation.py \
    --model nova-pro \
    --split test \
    --num-examples 10
```

### Use Reasoning Models
```bash
python3 run_evaluation.py \
    --model nova-pro-reasoning \
    --split test \
    --num-examples 5 \
    --show-example
```

### Compare Multiple Models
```bash
python3 run_evaluation.py \
    --compare \
    --models nova-pro claude-3-5-sonnet-v2 mistral-large-2407 \
    --num-examples 10
```

### Use Python API
```python
from bedrock_evaluation.config import get_model_config
from bedrock_evaluation.evaluator import create_evaluator

evaluator = create_evaluator(output_dir="./results")
model_config = get_model_config("nova-pro")
results = evaluator.evaluate(model_config, split="test", num_examples=10)

print(f"Success rate: {results['metrics']['success_rate']:.2%}")
```

## 📚 Documentation Index

| Document | Purpose | Time |
|----------|---------|------|
| [`QUICKSTART.md`](QUICKSTART.md) | Get started quickly | 5 min |
| [`BEDROCK_EVALUATION_README.md`](BEDROCK_EVALUATION_README.md) | Complete reference | 30 min |
| [`PROJECT_STRUCTURE.md`](PROJECT_STRUCTURE.md) | Architecture overview | 10 min |
| [`IMPLEMENTATION_SUMMARY.md`](IMPLEMENTATION_SUMMARY.md) | What was built | 5 min |
| [`examples/README.md`](examples/README.md) | Example scripts guide | 10 min |

## 🔑 Key Features

### Multi-Model Support
- ✅ Amazon Nova (micro, lite, pro, reasoning)
- ✅ Anthropic Claude (haiku, sonnet, opus, 3.5)
- ✅ Mistral (7B, large, mixtral)

### Reasoning Models
- ✅ Extended thinking capabilities
- ✅ Thinking token tracking (4K-8K)
- ✅ Thought process visibility
- ✅ Higher accuracy potential

### Robust Infrastructure
- ✅ Automatic retry with exponential backoff
- ✅ Error handling and recovery
- ✅ Progress tracking
- ✅ Intermediate result saving

### Analysis Tools
- ✅ Token usage tracking
- ✅ Cost estimation
- ✅ Performance metrics
- ✅ CSV/JSON export

## ⚠️ Prerequisites

Before running evaluations, ensure you have:

1. **AWS Account** with Bedrock access
2. **Model Access** enabled in Bedrock console
3. **Python 3.9+** installed
4. **Dependencies** installed (`pip install -r requirements.txt`)

## 🆘 Common Issues

### "Unable to locate credentials"
→ Run: `aws configure`

### "User is not authorized"
→ Enable Bedrock model access in AWS console

### "No module named 'pandas'"
→ Run: `pip install -r requirements.txt`

### "Rate exceeded"
→ Add delays or reduce examples

See [`QUICKSTART.md`](QUICKSTART.md) for more troubleshooting.

## 🎓 Learning Path

**Beginner:**
1. Read [`QUICKSTART.md`](QUICKSTART.md)
2. Run `python3 examples/simple_example.py`
3. Try different models via CLI

**Intermediate:**
1. Explore `bedrock_benchmarking_demo.ipynb`
2. Run `python3 examples/reasoning_model_example.py`
3. Customize prompts in `bedrock_evaluation/dataset.py`

**Advanced:**
1. Read [`BEDROCK_EVALUATION_README.md`](BEDROCK_EVALUATION_README.md)
2. Run full evaluations on test set
3. Implement custom metrics
4. Extend with new models

## 📊 Example Output

```
python3 run_evaluation.py --model nova-pro --split test --num-examples 5

EVALUATION SUMMARY
================================================================================
Model: us.amazon.nova-pro-v1:0
Split: test
Examples: 5
Duration: 15.23 seconds

Metrics:
  success_rate: 1.0000
  total_tokens: 3,245
  avg_input_tokens_per_example: 520.5
  avg_output_tokens_per_example: 128.5

✓ Evaluation completed successfully
Results saved to: evaluation_results/
```

## 🏗️ Project Structure

```
MEDEC/
├── bedrock_evaluation/     # Core framework
├── examples/               # Example scripts
├── MEDEC-MS/              # Dataset
├── evaluation_results/    # Output (created on run)
├── run_evaluation.py      # CLI tool
├── setup_evaluation.sh    # Setup script
├── test_infrastructure.py # Test suite
└── *.md                   # Documentation
```

## 🤝 Support

- **Full Documentation**: [`BEDROCK_EVALUATION_README.md`](BEDROCK_EVALUATION_README.md)
- **Quick Help**: [`QUICKSTART.md`](QUICKSTART.md)
- **Examples**: [`examples/README.md`](examples/README.md)
- **AWS Bedrock**: https://docs.aws.amazon.com/bedrock/
- **MEDEC Paper**: https://arxiv.org/pdf/2412.19260

## ✅ Status

**Implementation**: ✅ Complete  
**Testing**: ✅ Verified  
**Documentation**: ✅ Comprehensive  
**Ready to Use**: ✅ Yes

---

**Next Step**: Read [`QUICKSTART.md`](QUICKSTART.md) to get started! 🚀
