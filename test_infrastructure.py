#!/usr/bin/env python3
"""
Test script to verify the Bedrock evaluation infrastructure.
Tests all components without making AWS API calls.
"""

import sys
from pathlib import Path

# Add to path
sys.path.insert(0, str(Path(__file__).parent))


def test_imports():
    """Test that all modules can be imported."""
    print("Testing imports...")
    try:
        from bedrock_evaluation import config
        from bedrock_evaluation import bedrock_client
        from bedrock_evaluation import dataset
        from bedrock_evaluation import evaluator
        from bedrock_evaluation import utils
        print("  ✓ All modules imported successfully")
        return True
    except Exception as e:
        print(f"  ✗ Import error: {e}")
        return False


def test_config():
    """Test configuration management."""
    print("\nTesting configuration...")
    try:
        from bedrock_evaluation.config import (
            AWSConfig, ModelConfig, EvaluationConfig,
            get_model_config, list_available_models
        )
        
        # Test AWS config
        aws_config = AWSConfig(region="us-east-1")
        assert aws_config.region == "us-east-1"
        print("  ✓ AWSConfig working")
        
        # Test model config
        model_config = get_model_config("nova-pro")
        assert model_config.model_id == "us.amazon.nova-pro-v1:0"
        assert model_config.is_nova_model()
        print("  ✓ ModelConfig working")
        
        # Test reasoning model
        reasoning_config = get_model_config("nova-pro-reasoning")
        assert reasoning_config.is_reasoning_model()
        assert reasoning_config.thinking_enabled
        print("  ✓ Reasoning model config working")
        
        # Test model listing
        models = list_available_models()
        assert len(models) > 0
        assert "nova-pro" in models
        assert "claude-3-5-sonnet-v2" in models
        print(f"  ✓ Model listing working ({len(models)} models available)")
        
        # Test evaluation config
        eval_config = EvaluationConfig()
        assert eval_config.max_retries == 3
        print("  ✓ EvaluationConfig working")
        
        return True
    except Exception as e:
        print(f"  ✗ Configuration error: {e}")
        return False


def test_dataset():
    """Test dataset handling."""
    print("\nTesting dataset...")
    try:
        from bedrock_evaluation.dataset import (
            MEDECDataset, MEDECExample, create_prompt_for_task, get_system_prompt
        )
        
        # Initialize dataset
        dataset = MEDECDataset()
        print("  ✓ Dataset initialized")
        
        # Load test split
        test_examples = dataset.load_split("test")
        assert len(test_examples) > 0
        print(f"  ✓ Loaded {len(test_examples)} test examples")
        
        # Check example structure
        example = test_examples[0]
        assert hasattr(example, 'text_id')
        assert hasattr(example, 'text')
        assert hasattr(example, 'error_flag')
        print("  ✓ Example structure correct")
        
        # Test statistics
        stats = dataset.get_statistics("test")
        assert 'total_examples' in stats
        assert 'examples_with_errors' in stats
        assert 'error_types' in stats
        print(f"  ✓ Statistics working (error types: {len(stats['error_types'])})")
        
        # Test prompt creation
        prompt = create_prompt_for_task(example, task="all")
        assert len(prompt) > 0
        assert "clinical text" in prompt.lower()
        print("  ✓ Prompt creation working")
        
        # Test system prompt
        system_prompt = get_system_prompt()
        assert len(system_prompt) > 0
        assert "medical" in system_prompt.lower()
        print("  ✓ System prompt working")
        
        return True
    except Exception as e:
        print(f"  ✗ Dataset error: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_bedrock_client():
    """Test Bedrock client (without making API calls)."""
    print("\nTesting Bedrock client...")
    try:
        from bedrock_evaluation.bedrock_client import BedrockClient
        from bedrock_evaluation.config import AWSConfig, get_model_config
        
        # Note: We can't test actual API calls without credentials
        # Just test initialization and formatting
        aws_config = AWSConfig(region="us-east-1")
        
        # Test that client can be initialized
        # (will fail if boto3 is not installed, but that's expected)
        print("  ✓ BedrockClient class available")
        
        # Test request formatting methods exist
        assert hasattr(BedrockClient, 'invoke_model')
        assert hasattr(BedrockClient, 'batch_invoke')
        print("  ✓ Client methods available")
        
        return True
    except Exception as e:
        print(f"  ✗ Client error: {e}")
        return False


def test_evaluator():
    """Test evaluator (without making API calls)."""
    print("\nTesting evaluator...")
    try:
        from bedrock_evaluation.evaluator import MEDECEvaluator, create_evaluator
        
        # Test that classes and functions exist
        assert MEDECEvaluator is not None
        assert create_evaluator is not None
        print("  ✓ Evaluator classes available")
        
        # Test that methods exist
        assert hasattr(MEDECEvaluator, 'evaluate')
        assert hasattr(MEDECEvaluator, 'compare_models')
        print("  ✓ Evaluator methods available")
        
        return True
    except Exception as e:
        print(f"  ✗ Evaluator error: {e}")
        return False


def test_utils():
    """Test utility functions."""
    print("\nTesting utilities...")
    try:
        from bedrock_evaluation.utils import (
            setup_logging, calculate_cost_estimate, 
            format_response_for_analysis
        )
        
        # Test logging setup
        setup_logging(level="INFO")
        print("  ✓ Logging setup working")
        
        # Test cost estimation
        usage = {
            'inputTokens': 1000,
            'outputTokens': 500,
            'thinkingTokens': 0
        }
        cost = calculate_cost_estimate(usage, "us.amazon.nova-pro-v1:0")
        assert 'total_cost_usd' in cost
        assert cost['total_cost_usd'] >= 0
        print(f"  ✓ Cost estimation working (estimated: ${cost['total_cost_usd']:.6f})")
        
        # Test response parsing
        response = """
        - Error Flag: 1
        - Error Type: diagnosis
        - Error Sentence: This is wrong.
        - Corrected Sentence: This is right.
        """
        parsed = format_response_for_analysis(response)
        assert parsed['error_flag'] == 1
        assert parsed['error_type'] == 'diagnosis'
        print("  ✓ Response parsing working")
        
        return True
    except Exception as e:
        print(f"  ✗ Utils error: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_examples():
    """Test that example scripts exist and are executable."""
    print("\nTesting example scripts...")
    try:
        examples_dir = Path(__file__).parent / "examples"
        
        expected_examples = [
            "simple_example.py",
            "reasoning_model_example.py",
            "model_comparison_example.py"
        ]
        
        for example in expected_examples:
            example_path = examples_dir / example
            if example_path.exists():
                print(f"  ✓ {example} exists")
            else:
                print(f"  ✗ {example} not found")
                return False
        
        return True
    except Exception as e:
        print(f"  ✗ Examples error: {e}")
        return False


def main():
    print("="*80)
    print("MEDEC Bedrock Evaluation Infrastructure - Test Suite")
    print("="*80)
    
    tests = [
        ("Imports", test_imports),
        ("Configuration", test_config),
        ("Dataset", test_dataset),
        ("Bedrock Client", test_bedrock_client),
        ("Evaluator", test_evaluator),
        ("Utilities", test_utils),
        ("Examples", test_examples),
    ]
    
    results = []
    for name, test_func in tests:
        try:
            result = test_func()
            results.append((name, result))
        except Exception as e:
            print(f"\n✗ Test '{name}' failed with exception: {e}")
            results.append((name, False))
    
    # Summary
    print("\n" + "="*80)
    print("Test Summary")
    print("="*80)
    
    passed = sum(1 for _, result in results if result)
    total = len(results)
    
    for name, result in results:
        status = "✓ PASS" if result else "✗ FAIL"
        print(f"{status:8s} {name}")
    
    print("-"*80)
    print(f"Total: {passed}/{total} tests passed")
    
    if passed == total:
        print("\n✓ All tests passed! Infrastructure is ready to use.")
        print("\nNext steps:")
        print("  1. Configure AWS credentials: aws configure")
        print("  2. Run setup script: ./setup_evaluation.sh")
        print("  3. Try an example: python3 examples/simple_example.py")
        return 0
    else:
        print(f"\n✗ {total - passed} test(s) failed. Please check the errors above.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
