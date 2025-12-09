"""Evaluator for running models on MEDEC dataset."""

import os
import json
import logging
from datetime import datetime
from typing import Dict, List, Optional, Any
import pandas as pd
from tqdm import tqdm

from .bedrock_client import BedrockClient
from .config import ModelConfig, EvaluationConfig
from .dataset import MEDECDataset, MEDECExample, create_prompt_for_task, get_system_prompt

logger = logging.getLogger(__name__)


class MEDECEvaluator:
    """Evaluator for running Bedrock models on MEDEC dataset."""
    
    def __init__(
        self,
        bedrock_client: BedrockClient,
        dataset: MEDECDataset,
        eval_config: Optional[EvaluationConfig] = None,
    ):
        """Initialize evaluator.
        
        Args:
            bedrock_client: Bedrock client for model invocation
            dataset: MEDEC dataset handler
            eval_config: Evaluation configuration
        """
        self.bedrock_client = bedrock_client
        self.dataset = dataset
        self.eval_config = eval_config or EvaluationConfig()
        
        # Create output directory
        os.makedirs(self.eval_config.output_dir, exist_ok=True)
    
    def evaluate(
        self,
        model_config: ModelConfig,
        split: str = "test",
        task: str = "all",
        num_examples: Optional[int] = None,
        use_system_prompt: bool = True,
    ) -> Dict[str, Any]:
        """Evaluate a model on MEDEC dataset.
        
        Args:
            model_config: Model configuration
            split: Dataset split to evaluate on
            task: Task type ('detection', 'extraction', 'correction', 'all')
            num_examples: Number of examples to evaluate (None = all)
            use_system_prompt: Whether to use system prompt
            
        Returns:
            Dictionary containing results and metadata
        """
        logger.info(f"Starting evaluation on {split} split with {model_config.model_id}")
        
        # Load dataset
        examples = self.dataset.load_split(split)
        if num_examples:
            examples = examples[:num_examples]
        
        logger.info(f"Evaluating on {len(examples)} examples")
        
        # Prepare system prompt
        system_prompt = get_system_prompt() if use_system_prompt else None
        
        # Run evaluation
        results = []
        start_time = datetime.now()
        
        for i, example in enumerate(tqdm(examples, desc="Evaluating")):
            try:
                # Create prompt
                prompt = create_prompt_for_task(example, task)
                
                # Invoke model
                response = self.bedrock_client.invoke_model(
                    prompt=prompt,
                    model_config=model_config,
                    max_retries=self.eval_config.max_retries,
                    retry_delay=self.eval_config.retry_delay,
                    system_prompt=system_prompt,
                )
                
                # Store result
                result = {
                    "text_id": example.text_id,
                    "input_text": example.text,
                    "ground_truth": {
                        "error_flag": example.error_flag,
                        "error_type": example.error_type,
                        "error_sentence": example.error_sentence,
                        "corrected_sentence": example.corrected_sentence,
                    },
                    "model_response": response["text"],
                    "thinking": response.get("thinking"),
                    "usage": response.get("usage", {}),
                    "model_id": model_config.model_id,
                }
                results.append(result)
                
                # Save intermediate results
                if self.eval_config.save_intermediate and (i + 1) % 10 == 0:
                    self._save_intermediate_results(results, model_config, split, task)
                
            except Exception as e:
                logger.error(f"Error processing example {example.text_id}: {str(e)}")
                results.append({
                    "text_id": example.text_id,
                    "input_text": example.text,
                    "ground_truth": {
                        "error_flag": example.error_flag,
                        "error_type": example.error_type,
                        "error_sentence": example.error_sentence,
                        "corrected_sentence": example.corrected_sentence,
                    },
                    "model_response": "",
                    "error": str(e),
                    "model_id": model_config.model_id,
                })
        
        end_time = datetime.now()
        duration = (end_time - start_time).total_seconds()
        
        # Compile evaluation results
        evaluation_results = {
            "model_id": model_config.model_id,
            "split": split,
            "task": task,
            "num_examples": len(examples),
            "start_time": start_time.isoformat(),
            "end_time": end_time.isoformat(),
            "duration_seconds": duration,
            "results": results,
            "config": {
                "model_config": {
                    "model_id": model_config.model_id,
                    "max_tokens": model_config.max_tokens,
                    "temperature": model_config.temperature,
                    "top_p": model_config.top_p,
                    "thinking_enabled": model_config.thinking_enabled,
                    "max_thinking_tokens": model_config.max_thinking_tokens,
                },
                "use_system_prompt": use_system_prompt,
            },
        }
        
        # Save final results
        self._save_results(evaluation_results, model_config, split, task)
        
        # Compute metrics
        metrics = self._compute_metrics(results)
        evaluation_results["metrics"] = metrics
        
        logger.info(f"Evaluation completed in {duration:.2f} seconds")
        logger.info(f"Metrics: {metrics}")
        
        return evaluation_results
    
    def _save_results(
        self,
        results: Dict[str, Any],
        model_config: ModelConfig,
        split: str,
        task: str,
    ):
        """Save evaluation results to file."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        model_name = model_config.model_id.replace("/", "_").replace(":", "_")
        filename = f"{model_name}_{split}_{task}_{timestamp}.json"
        filepath = os.path.join(self.eval_config.output_dir, filename)
        
        with open(filepath, "w") as f:
            json.dump(results, f, indent=2)
        
        logger.info(f"Results saved to {filepath}")
        
        # Also save as CSV for easier analysis
        csv_filename = filename.replace(".json", ".csv")
        csv_filepath = os.path.join(self.eval_config.output_dir, csv_filename)
        
        df = pd.DataFrame(results["results"])
        df.to_csv(csv_filepath, index=False)
        logger.info(f"Results saved to {csv_filepath}")
    
    def _save_intermediate_results(
        self,
        results: List[Dict[str, Any]],
        model_config: ModelConfig,
        split: str,
        task: str,
    ):
        """Save intermediate results."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        model_name = model_config.model_id.replace("/", "_").replace(":", "_")
        filename = f"{model_name}_{split}_{task}_intermediate_{timestamp}.json"
        filepath = os.path.join(self.eval_config.output_dir, filename)
        
        with open(filepath, "w") as f:
            json.dump(results, f, indent=2)
    
    def _compute_metrics(self, results: List[Dict[str, Any]]) -> Dict[str, float]:
        """Compute basic metrics from results.
        
        Note: This computes simple statistics. For task-specific metrics
        (precision, recall, F1), use the official MEDEC evaluation scripts.
        """
        total = len(results)
        successful = sum(1 for r in results if "error" not in r)
        failed = total - successful
        
        # Count examples by ground truth error flag
        has_error = sum(
            1 for r in results if r.get("ground_truth", {}).get("error_flag") == 1
        )
        no_error = total - has_error
        
        # Calculate token usage if available
        total_input_tokens = 0
        total_output_tokens = 0
        total_thinking_tokens = 0
        
        for r in results:
            usage = r.get("usage", {})
            total_input_tokens += usage.get("inputTokens", 0)
            total_output_tokens += usage.get("outputTokens", 0)
            total_thinking_tokens += usage.get("thinkingTokens", 0)
        
        metrics = {
            "total_examples": total,
            "successful_invocations": successful,
            "failed_invocations": failed,
            "success_rate": successful / total if total > 0 else 0,
            "examples_with_errors": has_error,
            "examples_without_errors": no_error,
            "total_input_tokens": total_input_tokens,
            "total_output_tokens": total_output_tokens,
            "total_thinking_tokens": total_thinking_tokens,
            "total_tokens": total_input_tokens + total_output_tokens + total_thinking_tokens,
        }
        
        if successful > 0:
            metrics["avg_input_tokens_per_example"] = total_input_tokens / successful
            metrics["avg_output_tokens_per_example"] = total_output_tokens / successful
            if total_thinking_tokens > 0:
                metrics["avg_thinking_tokens_per_example"] = total_thinking_tokens / successful
        
        return metrics
    
    def compare_models(
        self,
        model_configs: List[ModelConfig],
        split: str = "test",
        task: str = "all",
        num_examples: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Compare multiple models on the same dataset.
        
        Args:
            model_configs: List of model configurations to compare
            split: Dataset split to evaluate on
            task: Task type
            num_examples: Number of examples to evaluate
            
        Returns:
            Dictionary with comparison results
        """
        comparison_results = {
            "models": [],
            "split": split,
            "task": task,
            "num_examples": num_examples,
        }
        
        for model_config in model_configs:
            logger.info(f"Evaluating {model_config.model_id}")
            try:
                results = self.evaluate(
                    model_config=model_config,
                    split=split,
                    task=task,
                    num_examples=num_examples,
                )
                comparison_results["models"].append({
                    "model_id": model_config.model_id,
                    "metrics": results["metrics"],
                    "duration_seconds": results["duration_seconds"],
                })
            except Exception as e:
                logger.error(f"Failed to evaluate {model_config.model_id}: {str(e)}")
                comparison_results["models"].append({
                    "model_id": model_config.model_id,
                    "error": str(e),
                })
        
        # Save comparison results
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"model_comparison_{split}_{task}_{timestamp}.json"
        filepath = os.path.join(self.eval_config.output_dir, filename)
        
        with open(filepath, "w") as f:
            json.dump(comparison_results, f, indent=2)
        
        logger.info(f"Comparison results saved to {filepath}")
        
        return comparison_results


def create_evaluator(
    dataset_path: str = "/projects/sandbox/MEDEC/MEDEC-MS",
    output_dir: str = "./evaluation_results",
) -> MEDECEvaluator:
    """Convenience function to create an evaluator with default settings.
    
    Args:
        dataset_path: Path to MEDEC dataset
        output_dir: Output directory for results
        
    Returns:
        MEDECEvaluator instance
    """
    bedrock_client = BedrockClient()
    dataset = MEDECDataset(dataset_path)
    eval_config = EvaluationConfig(
        dataset_path=dataset_path,
        output_dir=output_dir,
    )
    
    return MEDECEvaluator(
        bedrock_client=bedrock_client,
        dataset=dataset,
        eval_config=eval_config,
    )
