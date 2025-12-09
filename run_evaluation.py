#!/usr/bin/env python3
"""
Example script for running MEDEC evaluations with AWS Bedrock models.

Usage:
    # Evaluate a single model on 10 test examples
    python run_evaluation.py --model nova-pro --split test --num-examples 10
    
    # Evaluate with reasoning model
    python run_evaluation.py --model nova-pro-reasoning --split test --num-examples 10
    
    # Compare multiple models
    python run_evaluation.py --compare --models nova-pro claude-3-5-sonnet-v2 --num-examples 5
"""

import argparse
import logging
import sys
from pathlib import Path

# Add bedrock_evaluation to path
sys.path.insert(0, str(Path(__file__).parent))

from bedrock_evaluation.config import (
    AWSConfig, get_model_config, list_available_models
)
from bedrock_evaluation.bedrock_client import BedrockClient
from bedrock_evaluation.dataset import MEDECDataset
from bedrock_evaluation.evaluator import MEDECEvaluator, create_evaluator
from bedrock_evaluation.utils import setup_logging, print_example_result


def main():
    parser = argparse.ArgumentParser(
        description="Run MEDEC evaluation with AWS Bedrock models"
    )
    parser.add_argument(
        "--model",
        type=str,
        help="Model name (e.g., nova-pro, claude-3-5-sonnet-v2)"
    )
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Compare multiple models"
    )
    parser.add_argument(
        "--models",
        nargs="+",
        help="List of models to compare (used with --compare)"
    )
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        choices=["train", "val", "test"],
        help="Dataset split to evaluate on"
    )
    parser.add_argument(
        "--num-examples",
        type=int,
        help="Number of examples to evaluate (default: all)"
    )
    parser.add_argument(
        "--task",
        type=str,
        default="all",
        choices=["detection", "extraction", "correction", "all"],
        help="Task type"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./evaluation_results",
        help="Output directory for results"
    )
    parser.add_argument(
        "--region",
        type=str,
        default="us-east-1",
        help="AWS region"
    )
    parser.add_argument(
        "--list-models",
        action="store_true",
        help="List available models and exit"
    )
    parser.add_argument(
        "--show-example",
        action="store_true",
        help="Show a sample result"
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose logging"
    )
    
    args = parser.parse_args()
    
    # Setup logging
    log_level = "DEBUG" if args.verbose else "INFO"
    setup_logging(level=log_level)
    logger = logging.getLogger(__name__)
    
    # List models if requested
    if args.list_models:
        print("\nAvailable Models:")
        print("-" * 80)
        for name, model_id in list_available_models().items():
            print(f"  {name:30s} -> {model_id}")
        return
    
    # Validate arguments
    if not args.compare and not args.model:
        parser.error("Either --model or --compare (with --models) is required")
    
    if args.compare and not args.models:
        parser.error("--compare requires --models")
    
    # Configure AWS
    aws_config = AWSConfig(region=args.region)
    logger.info(f"Using AWS region: {aws_config.region}")
    
    # Create evaluator
    evaluator = create_evaluator(
        output_dir=args.output_dir
    )
    logger.info(f"Results will be saved to: {args.output_dir}")
    
    # Run evaluation
    if args.compare:
        # Compare multiple models
        logger.info(f"Comparing models: {args.models}")
        
        model_configs = []
        for model_name in args.models:
            try:
                config = get_model_config(model_name)
                model_configs.append(config)
                logger.info(f"Added model: {config.model_id}")
            except ValueError as e:
                logger.error(f"Error loading model {model_name}: {e}")
                sys.exit(1)
        
        results = evaluator.compare_models(
            model_configs=model_configs,
            split=args.split,
            task=args.task,
            num_examples=args.num_examples
        )
        
        # Print comparison summary
        print("\n" + "="*80)
        print("MODEL COMPARISON SUMMARY")
        print("="*80)
        for model_result in results["models"]:
            print(f"\nModel: {model_result['model_id']}")
            if "error" in model_result:
                print(f"  Error: {model_result['error']}")
            else:
                metrics = model_result.get("metrics", {})
                print(f"  Duration: {model_result.get('duration_seconds', 0):.2f}s")
                print(f"  Success Rate: {metrics.get('success_rate', 0):.2%}")
                print(f"  Total Tokens: {metrics.get('total_tokens', 0):,}")
                if metrics.get('total_thinking_tokens', 0) > 0:
                    print(f"  Thinking Tokens: {metrics.get('total_thinking_tokens', 0):,}")
    
    else:
        # Evaluate single model
        try:
            model_config = get_model_config(args.model)
            logger.info(f"Evaluating model: {model_config.model_id}")
            
            if model_config.is_reasoning_model():
                logger.info("This is a reasoning model with extended thinking enabled")
            
            results = evaluator.evaluate(
                model_config=model_config,
                split=args.split,
                task=args.task,
                num_examples=args.num_examples,
                use_system_prompt=True
            )
            
            # Print summary
            print("\n" + "="*80)
            print("EVALUATION SUMMARY")
            print("="*80)
            print(f"Model: {results['model_id']}")
            print(f"Split: {results['split']}")
            print(f"Task: {results['task']}")
            print(f"Examples: {results['num_examples']}")
            print(f"Duration: {results['duration_seconds']:.2f} seconds")
            print(f"\nMetrics:")
            for key, value in results['metrics'].items():
                if isinstance(value, float):
                    print(f"  {key}: {value:.4f}")
                else:
                    print(f"  {key}: {value}")
            
            # Show example if requested
            if args.show_example and results['results']:
                print("\n" + "="*80)
                print("SAMPLE RESULT")
                print("="*80)
                sample = results['results'][0]
                print_example_result(
                    sample,
                    show_thinking=model_config.is_reasoning_model()
                )
        
        except ValueError as e:
            logger.error(f"Error: {e}")
            sys.exit(1)
    
    print("\n✓ Evaluation completed successfully")


if __name__ == "__main__":
    main()
