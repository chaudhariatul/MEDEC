# MEDEC Bedrock Evaluation - Project Structure

Complete overview of the AWS Bedrock evaluation infrastructure for MEDEC dataset.

## Directory Structure

```
MEDEC/
├── bedrock_evaluation/              # Core evaluation framework
│   ├── __init__.py                  # Package initialization
│   ├── config.py                    # Configuration management
│   ├── bedrock_client.py            # AWS Bedrock API client
│   ├── dataset.py                   # MEDEC dataset handling
│   ├── evaluator.py                 # Evaluation orchestration
│   └── utils.py                     # Utility functions
│
├── examples/                        # Example scripts
│   ├── README.md                    # Examples documentation
│   ├── simple_example.py            # Basic usage example
│   ├── reasoning_model_example.py   # Reasoning model demo
│   └── model_comparison_example.py  # Multi-model comparison
│
├── MEDEC-MS/                        # Dataset (existing)
│   ├── MEDEC-Full-TrainingSet-with-ErrorType.csv
│   ├── MEDEC-MS-ValidationSet-with-GroundTruth-and-ErrorType.csv
│   └── MEDEC-MS-TestSet-with-GroundTruth-and-ErrorType.csv
│
├── evaluation_results/              # Output directory (created on first run)
│   └── [evaluation results JSON/CSV files]
│
├── README.md                        # Original MEDEC dataset README
├── BEDROCK_EVALUATION_README.md     # Complete evaluation documentation
├── QUICKSTART.md                    # 5-minute quick start guide
├── PROJECT_STRUCTURE.md             # This file
│
├── requirements.txt                 # Python dependencies
├── run_evaluation.py                # Command-line evaluation tool
├── setup_evaluation.sh              # Setup and verification script
├── test_infrastructure.py           # Test suite
└── bedrock_benchmarking_demo.ipynb  # Jupyter notebook demo
```

## Core Modules

### 1. `bedrock_evaluation/config.py`
**Purpose**: Configuration management for AWS, models, and evaluation settings

**Key Components**:
- `AWSConfig`: AWS credentials and region configuration
- `ModelConfig`: Model-specific parameters (temperature, tokens, thinking)
- `EvaluationConfig`: Evaluation settings (retries, output, etc.)
- `BEDROCK_MODELS`: Pre-configured model definitions
- `get_model_config()`: Get model configuration by name
- `list_available_models()`: List all available models

**Supported Models**:
- Amazon Nova: micro, lite, pro, pro-reasoning, premier-reasoning
- Anthropic Claude: haiku, sonnet, opus, 3.5-sonnet, 3.5-sonnet-v2
- Mistral: 7b, mixtral-8x7b, large, large-2407

### 2. `bedrock_evaluation/bedrock_client.py`
**Purpose**: AWS Bedrock API interaction with model-specific formatting

**Key Components**:
- `BedrockClient`: Main client class for Bedrock invocations
- `invoke_model()`: Single model invocation with retry logic
- `batch_invoke()`: Batch processing multiple prompts
- Model-specific formatters:
  - `_format_nova_request()`: Amazon Nova format
  - `_format_claude_request()`: Anthropic Claude format
  - `_format_mistral_request()`: Mistral format
- Response parsers for each model type
- Automatic error handling and exponential backoff

**Features**:
- Retry logic with exponential backoff
- Model-specific parameter handling
- Reasoning model support (thinking tokens)
- Token usage tracking

### 3. `bedrock_evaluation/dataset.py`
**Purpose**: MEDEC dataset loading and prompt generation

**Key Components**:
- `MEDECDataset`: Dataset loader and manager
- `MEDECExample`: Data structure for single example
- `create_prompt_for_task()`: Generate task-specific prompts
- `get_system_prompt()`: Medical expert system prompt
- Dataset statistics and sampling

**Task Types**:
- `detection`: Error flag prediction
- `extraction`: Error sentence extraction
- `correction`: Corrected sentence generation
- `all`: Complete analysis (all subtasks)

### 4. `bedrock_evaluation/evaluator.py`
**Purpose**: Orchestrate evaluations and manage results

**Key Components**:
- `MEDECEvaluator`: Main evaluator class
- `evaluate()`: Run single model evaluation
- `compare_models()`: Compare multiple models
- `create_evaluator()`: Convenience factory function
- Metrics calculation and result storage

**Features**:
- Progress tracking with tqdm
- Intermediate result saving
- Automatic result storage (JSON + CSV)
- Comprehensive metrics calculation

### 5. `bedrock_evaluation/utils.py`
**Purpose**: Utility functions for analysis and visualization

**Key Components**:
- `setup_logging()`: Configure logging
- `print_example_result()`: Pretty print results
- `results_to_dataframe()`: Convert to pandas DataFrame
- `compare_model_metrics()`: Create comparison table
- `calculate_cost_estimate()`: Estimate AWS costs
- `format_response_for_analysis()`: Parse model responses

## Scripts and Tools

### 1. `run_evaluation.py`
**Purpose**: Command-line tool for running evaluations

**Usage Examples**:
```bash
# List models
python3 run_evaluation.py --list-models

# Single model evaluation
python3 run_evaluation.py --model nova-pro --split test --num-examples 10

# Model comparison
python3 run_evaluation.py --compare --models nova-pro claude-3-5-sonnet-v2
```

**Features**:
- Model listing
- Single and multi-model evaluation
- Configurable output directory
- Verbose logging option
- Example result display

### 2. `setup_evaluation.sh`
**Purpose**: Setup verification and environment checking

**What it checks**:
- Python version
- AWS CLI installation
- AWS credentials configuration
- Bedrock access
- Dataset availability
- Directory creation

### 3. `test_infrastructure.py`
**Purpose**: Comprehensive test suite

**Tests**:
- Module imports
- Configuration management
- Dataset loading
- Client initialization
- Evaluator setup
- Utility functions
- Example scripts

### 4. `bedrock_benchmarking_demo.ipynb`
**Purpose**: Interactive Jupyter notebook demonstration

**Sections**:
1. Setup and imports
2. AWS configuration
3. Dataset exploration
4. Model invocations
5. Parameter comparisons
6. Full evaluations
7. Results analysis
8. Cost estimation

## Example Scripts

### 1. `examples/simple_example.py`
**Level**: Beginner  
**Purpose**: Basic single-model invocation  
**Runtime**: ~5 seconds (1 example)

### 2. `examples/reasoning_model_example.py`
**Level**: Intermediate  
**Purpose**: Reasoning model with thinking process  
**Runtime**: ~10 seconds (1 example)  
**Features**: Shows thinking tokens and reasoning

### 3. `examples/model_comparison_example.py`
**Level**: Advanced  
**Purpose**: Compare 5 different models  
**Runtime**: ~2 minutes (5 models × 5 examples)  
**⚠️ Note**: Consumes AWS credits

## Configuration Files

### `requirements.txt`
Python dependencies:
- boto3>=1.28.0 (AWS SDK)
- pandas>=2.0.0 (Data manipulation)
- numpy>=1.24.0 (Numerical operations)
- tqdm>=4.65.0 (Progress bars)
- jupyter>=1.0.0 (Notebook support)
- matplotlib>=3.7.0 (Visualization)
- seaborn>=0.12.0 (Statistical plots)
- scikit-learn>=1.3.0 (ML utilities)

## Documentation Files

### `README.md`
Original MEDEC dataset documentation
- Dataset description
- Task definitions
- Citation information
- Contact details

### `BEDROCK_EVALUATION_README.md`
Complete evaluation infrastructure documentation (15KB)
- Architecture overview
- Detailed API reference
- Configuration guide
- Advanced usage patterns
- Troubleshooting
- Best practices

### `QUICKSTART.md`
5-minute quick start guide
- Prerequisites
- Setup steps
- First evaluation
- Common use cases
- Troubleshooting

### `examples/README.md`
Example scripts documentation
- Script descriptions
- Usage instructions
- Expected outputs
- Customization guide

### `PROJECT_STRUCTURE.md`
This file - project organization overview

## Data Flow

```
User Request
    ↓
run_evaluation.py / Python API / Jupyter Notebook
    ↓
MEDECEvaluator (evaluator.py)
    ↓
MEDECDataset (dataset.py) → Load examples & create prompts
    ↓
BedrockClient (bedrock_client.py) → Format requests
    ↓
AWS Bedrock API
    ↓
BedrockClient → Parse responses
    ↓
MEDECEvaluator → Calculate metrics
    ↓
Save Results (JSON + CSV)
    ↓
Utils (utils.py) → Analysis & visualization
```

## Key Features

### Model Support
✓ Amazon Nova (standard + reasoning)  
✓ Anthropic Claude (all versions)  
✓ Mistral (all versions)  
✓ Easy to extend for new models

### Reasoning Models
✓ Extended thinking capabilities  
✓ Thinking token tracking  
✓ Thought process visibility  
✓ Higher accuracy potential

### Robustness
✓ Retry logic with exponential backoff  
✓ Error handling and recovery  
✓ Intermediate result saving  
✓ Comprehensive logging

### Analysis
✓ Token usage tracking  
✓ Cost estimation  
✓ Performance metrics  
✓ Multi-model comparison  
✓ CSV export for spreadsheets

### Usability
✓ Command-line tool  
✓ Python API  
✓ Jupyter notebook  
✓ Example scripts  
✓ Extensive documentation

## Getting Started

**New users**: Start here
1. Read `QUICKSTART.md` (5 minutes)
2. Run `python3 examples/simple_example.py`
3. Explore `bedrock_benchmarking_demo.ipynb`

**Developers**: For integration
1. Read `BEDROCK_EVALUATION_README.md`
2. Review API in module docstrings
3. Check `bedrock_evaluation/` source code

**Researchers**: For experiments
1. Use `run_evaluation.py` for batch evaluations
2. Customize prompts in `dataset.py`
3. Add metrics in `evaluator.py`

## Maintenance

### Adding New Models
1. Add to `BEDROCK_MODELS` in `config.py`
2. Add formatter if needed in `bedrock_client.py`
3. Add parser if needed in `bedrock_client.py`
4. Update documentation

### Extending Tasks
1. Add task to `create_prompt_for_task()` in `dataset.py`
2. Update evaluator if needed
3. Add examples
4. Update documentation

### Custom Metrics
1. Add to `_compute_metrics()` in `evaluator.py`
2. Update result structure
3. Update visualization in `utils.py`

## Version Information

**Version**: 1.0.0  
**Created**: December 2024  
**Python**: 3.9+  
**AWS SDK**: boto3 1.28+

## License

Follows MEDEC dataset license (CC BY 4.0)

## Support

- Documentation: See `BEDROCK_EVALUATION_README.md`
- Examples: See `examples/README.md`
- Quick Start: See `QUICKSTART.md`
- Dataset: See `README.md`
