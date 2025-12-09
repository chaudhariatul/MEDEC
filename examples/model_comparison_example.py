#!/usr/bin/env python3
"""
Example demonstrating comparison of different model types.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from bedrock_evaluation.config import get_model_config
from bedrock_evaluation.evaluator import create_evaluator
from bedrock_evaluation.utils import compare_model_metrics


def main():
    print("="*80)
    print("Multi-Model Comparison Example")
    print("="*80)
    print("\nThis will compare Nova, Claude, and Mistral models on 5 test examples")
    print("Note: This will consume AWS credits\n")
    
    # Create evaluator
    evaluator = create_evaluator(output_dir="./comparison_results")
    
    # Define models to compare
    models_to_test = [
        ("nova-lite", "Amazon Nova Lite"),
        ("nova-pro", "Amazon Nova Pro"),
        ("claude-3-haiku", "Anthropic Claude 3 Haiku"),
        ("claude-3-5-sonnet-v2", "Anthropic Claude 3.5 Sonnet v2"),
        ("mistral-7b", "Mistral 7B"),
    ]
    
    print("Models to evaluate:")
    for model_name, display_name in models_to_test:
        model_config = get_model_config(model_name)
        print(f"  - {display_name}: {model_config.model_id}")
    
    print("\n" + "-"*80)
    print("Starting evaluations...")
    print("-"*80 + "\n")
    
    # Run comparison
    model_configs = [get_model_config(name) for name, _ in models_to_test]
    
    try:
        results = evaluator.compare_models(
            model_configs=model_configs,
            split="test",
            task="all",
            num_examples=5
        )
        
        # Display results
        print("\n" + "="*80)
        print("COMPARISON RESULTS")
        print("="*80)
        
        for i, (model_result, (_, display_name)) in enumerate(zip(results['models'], models_to_test)):
            print(f"\n{i+1}. {display_name}")
            print("-" * 40)
            
            if 'error' in model_result:
                print(f"   ✗ Error: {model_result['error']}")
            else:
                metrics = model_result.get('metrics', {})
                duration = model_result.get('duration_seconds', 0)
                
                print(f"   Duration: {duration:.2f} seconds")
                print(f"   Success rate: {metrics.get('success_rate', 0):.1%}")
                print(f"   Total tokens: {metrics.get('total_tokens', 0):,}")
                print(f"   Avg tokens/example: {metrics.get('total_tokens', 0) / 5:.0f}")
                
                if metrics.get('total_thinking_tokens', 0) > 0:
                    print(f"   Thinking tokens: {metrics.get('total_thinking_tokens', 0):,}")
        
        # Create comparison DataFrame
        print("\n" + "="*80)
        print("METRICS COMPARISON TABLE")
        print("="*80 + "\n")
        
        comparison_df = compare_model_metrics(results['models'])
        print(comparison_df.to_string(index=False))
        
        # Analyze results
        print("\n" + "="*80)
        print("ANALYSIS")
        print("="*80)
        
        # Fastest model
        fastest_idx = comparison_df['duration_seconds'].idxmin()
        fastest_model = models_to_test[fastest_idx][1]
        fastest_time = comparison_df.loc[fastest_idx, 'duration_seconds']
        print(f"\nFastest: {fastest_model} ({fastest_time:.2f}s)")
        
        # Most token efficient
        efficient_idx = comparison_df['total_tokens'].idxmin()
        efficient_model = models_to_test[efficient_idx][1]
        efficient_tokens = comparison_df.loc[efficient_idx, 'total_tokens']
        print(f"Most token-efficient: {efficient_model} ({efficient_tokens:,} tokens)")
        
        # Most thorough (highest output tokens)
        thorough_idx = comparison_df['avg_output_tokens'].idxmax()
        thorough_model = models_to_test[thorough_idx][1]
        thorough_tokens = comparison_df.loc[thorough_idx, 'avg_output_tokens']
        print(f"Most thorough responses: {thorough_model} ({thorough_tokens:.0f} output tokens/example)")
        
        print("\n" + "="*80)
        print("✓ Comparison completed successfully!")
        print(f"Results saved to: {evaluator.eval_config.output_dir}")
        print("="*80)
        
    except Exception as e:
        print(f"\n✗ Error during comparison: {e}")
        print("\nPossible issues:")
        print("  - AWS credentials not configured")
        print("  - Bedrock model access not enabled for all models")
        print("  - Network connectivity issues")
        print("  - Rate limiting (try reducing num_examples or adding delays)")
        return 1
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
