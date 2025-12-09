"""Utility functions for MEDEC evaluation."""

import json
import logging
from typing import Dict, List, Any
import pandas as pd


def setup_logging(level: str = "INFO", log_file: Optional[str] = None):
    """Setup logging configuration.
    
    Args:
        level: Logging level (DEBUG, INFO, WARNING, ERROR)
        log_file: Optional log file path
    """
    logging_config = {
        "level": getattr(logging, level.upper()),
        "format": "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        "datefmt": "%Y-%m-%d %H:%M:%S",
    }
    
    if log_file:
        logging_config["filename"] = log_file
        logging_config["filemode"] = "a"
    
    logging.basicConfig(**logging_config)


def load_evaluation_results(filepath: str) -> Dict[str, Any]:
    """Load evaluation results from JSON file.
    
    Args:
        filepath: Path to results JSON file
        
    Returns:
        Dictionary with results
    """
    with open(filepath, "r") as f:
        return json.load(f)


def results_to_dataframe(results: Dict[str, Any]) -> pd.DataFrame:
    """Convert evaluation results to pandas DataFrame.
    
    Args:
        results: Evaluation results dictionary
        
    Returns:
        Pandas DataFrame
    """
    df = pd.DataFrame(results["results"])
    
    # Expand ground truth columns
    if "ground_truth" in df.columns:
        ground_truth_df = pd.json_normalize(df["ground_truth"])
        df = pd.concat([df.drop("ground_truth", axis=1), ground_truth_df], axis=1)
    
    # Expand usage columns
    if "usage" in df.columns:
        usage_df = pd.json_normalize(df["usage"])
        usage_df.columns = ["usage_" + col for col in usage_df.columns]
        df = pd.concat([df.drop("usage", axis=1), usage_df], axis=1)
    
    return df


def print_example_result(result: Dict[str, Any], show_thinking: bool = True):
    """Pretty print a single evaluation result.
    
    Args:
        result: Single result dictionary
        show_thinking: Whether to show thinking process (for reasoning models)
    """
    print("=" * 80)
    print(f"Text ID: {result.get('text_id')}")
    print("-" * 80)
    print(f"Input Text:\n{result.get('input_text', '')[:500]}...")
    print("-" * 80)
    print(f"Ground Truth:")
    gt = result.get('ground_truth', {})
    print(f"  Error Flag: {gt.get('error_flag')}")
    print(f"  Error Type: {gt.get('error_type')}")
    if gt.get('error_sentence'):
        print(f"  Error Sentence: {gt.get('error_sentence')}")
    if gt.get('corrected_sentence'):
        print(f"  Corrected Sentence: {gt.get('corrected_sentence')}")
    print("-" * 80)
    print(f"Model Response:\n{result.get('model_response', '')}")
    
    if show_thinking and result.get('thinking'):
        print("-" * 80)
        print(f"Model Thinking Process:\n{result.get('thinking')}")
    
    usage = result.get('usage', {})
    if usage:
        print("-" * 80)
        print(f"Token Usage:")
        print(f"  Input: {usage.get('inputTokens', 0)}")
        print(f"  Output: {usage.get('outputTokens', 0)}")
        if usage.get('thinkingTokens'):
            print(f"  Thinking: {usage.get('thinkingTokens', 0)}")
        print(f"  Total: {usage.get('inputTokens', 0) + usage.get('outputTokens', 0) + usage.get('thinkingTokens', 0)}")
    
    print("=" * 80)


def compare_model_metrics(results_list: List[Dict[str, Any]]) -> pd.DataFrame:
    """Compare metrics across multiple model results.
    
    Args:
        results_list: List of evaluation result dictionaries
        
    Returns:
        DataFrame with comparison
    """
    comparison_data = []
    
    for results in results_list:
        model_id = results.get("model_id", "Unknown")
        metrics = results.get("metrics", {})
        duration = results.get("duration_seconds", 0)
        
        row = {
            "model_id": model_id,
            "duration_seconds": duration,
            "success_rate": metrics.get("success_rate", 0),
            "total_examples": metrics.get("total_examples", 0),
            "total_tokens": metrics.get("total_tokens", 0),
            "avg_input_tokens": metrics.get("avg_input_tokens_per_example", 0),
            "avg_output_tokens": metrics.get("avg_output_tokens_per_example", 0),
            "avg_thinking_tokens": metrics.get("avg_thinking_tokens_per_example", 0),
        }
        comparison_data.append(row)
    
    return pd.DataFrame(comparison_data)


def calculate_cost_estimate(
    usage: Dict[str, int],
    model_id: str,
) -> Dict[str, float]:
    """Calculate rough cost estimate based on token usage.
    
    Note: Prices are approximate and should be verified with AWS pricing.
    
    Args:
        usage: Token usage dictionary
        model_id: Model identifier
        
    Returns:
        Dictionary with cost estimates
    """
    # Approximate pricing per 1K tokens (as of 2024)
    # These are rough estimates and should be updated
    pricing = {
        "nova-pro": {"input": 0.0008, "output": 0.0032},
        "nova-lite": {"input": 0.00006, "output": 0.00024},
        "nova-micro": {"input": 0.000035, "output": 0.00014},
        "claude-3-opus": {"input": 0.015, "output": 0.075},
        "claude-3-sonnet": {"input": 0.003, "output": 0.015},
        "claude-3-haiku": {"input": 0.00025, "output": 0.00125},
        "mistral-7b": {"input": 0.00015, "output": 0.0002},
        "mistral-large": {"input": 0.004, "output": 0.012},
    }
    
    # Find matching pricing
    model_pricing = None
    for key in pricing:
        if key in model_id.lower():
            model_pricing = pricing[key]
            break
    
    if not model_pricing:
        return {"estimated_cost": 0, "note": "Pricing not available for this model"}
    
    input_tokens = usage.get("inputTokens", 0)
    output_tokens = usage.get("outputTokens", 0)
    thinking_tokens = usage.get("thinkingTokens", 0)
    
    # Calculate costs
    input_cost = (input_tokens / 1000) * model_pricing["input"]
    output_cost = (output_tokens / 1000) * model_pricing["output"]
    # Thinking tokens typically priced same as output
    thinking_cost = (thinking_tokens / 1000) * model_pricing["output"]
    
    total_cost = input_cost + output_cost + thinking_cost
    
    return {
        "input_cost_usd": round(input_cost, 6),
        "output_cost_usd": round(output_cost, 6),
        "thinking_cost_usd": round(thinking_cost, 6),
        "total_cost_usd": round(total_cost, 6),
        "note": "Approximate pricing - verify with current AWS pricing",
    }


def visualize_error_distribution(
    dataset_stats: Dict[str, Any],
    title: str = "MEDEC Error Type Distribution"
):
    """Visualize error type distribution.
    
    Args:
        dataset_stats: Dataset statistics from MEDECDataset.get_statistics()
        title: Plot title
    """
    try:
        import matplotlib.pyplot as plt
        
        error_types = dataset_stats.get("error_types", {})
        
        if not error_types:
            print("No error types to visualize")
            return
        
        types = list(error_types.keys())
        counts = list(error_types.values())
        
        plt.figure(figsize=(10, 6))
        plt.bar(types, counts)
        plt.xlabel("Error Type")
        plt.ylabel("Count")
        plt.title(title)
        plt.xticks(rotation=45, ha="right")
        plt.tight_layout()
        plt.show()
        
    except ImportError:
        print("matplotlib not available for visualization")


def format_response_for_analysis(response_text: str) -> Dict[str, str]:
    """Parse structured model response into components.
    
    This is a simple parser - may need adjustments based on actual model outputs.
    
    Args:
        response_text: Raw model response text
        
    Returns:
        Dictionary with parsed components
    """
    parsed = {
        "error_flag": None,
        "error_type": None,
        "error_sentence": None,
        "corrected_sentence": None,
        "corrected_full_text": None,
    }
    
    lines = response_text.split("\n")
    
    for line in lines:
        line = line.strip()
        if line.startswith("- Error Flag:") or line.startswith("Error Flag:"):
            try:
                parsed["error_flag"] = int(line.split(":")[-1].strip().split()[0])
            except:
                pass
        elif line.startswith("- Error Type:") or line.startswith("Error Type:"):
            value = line.split(":", 1)[-1].strip()
            parsed["error_type"] = value if value.lower() != "n/a" else None
        elif line.startswith("- Error Sentence:") or line.startswith("Error Sentence:"):
            value = line.split(":", 1)[-1].strip()
            parsed["error_sentence"] = value if value.lower() != "n/a" else None
        elif line.startswith("- Corrected Sentence:") or line.startswith("Corrected Sentence:"):
            value = line.split(":", 1)[-1].strip()
            parsed["corrected_sentence"] = value if value.lower() != "n/a" else None
    
    return parsed


from typing import Optional
