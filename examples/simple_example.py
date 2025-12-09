#!/usr/bin/env python3
"""
Simple example demonstrating basic usage of the Bedrock evaluation infrastructure.
"""

import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from bedrock_evaluation.config import get_model_config, AWSConfig
from bedrock_evaluation.bedrock_client import BedrockClient
from bedrock_evaluation.dataset import (
    MEDECDataset, create_prompt_for_task, get_system_prompt
)


def main():
    print("="*80)
    print("Simple Bedrock MEDEC Evaluation Example")
    print("="*80)
    
    # 1. Initialize dataset
    print("\n1. Loading MEDEC dataset...")
    dataset = MEDECDataset()
    test_examples = dataset.load_split("test")
    print(f"   Loaded {len(test_examples)} test examples")
    
    # 2. Get a sample example
    sample = test_examples[0]
    print(f"\n2. Sample example:")
    print(f"   Text ID: {sample.text_id}")
    print(f"   Has error: {sample.has_error()}")
    print(f"   Error type: {sample.error_type}")
    
    # 3. Configure AWS and Bedrock client
    print("\n3. Initializing Bedrock client...")
    aws_config = AWSConfig(region="us-east-1")
    client = BedrockClient(aws_config)
    print("   Client initialized")
    
    # 4. Configure model (try Nova Pro)
    print("\n4. Configuring Nova Pro model...")
    model_config = get_model_config("nova-pro")
    print(f"   Model ID: {model_config.model_id}")
    print(f"   Max tokens: {model_config.max_tokens}")
    print(f"   Temperature: {model_config.temperature}")
    
    # 5. Create prompt
    print("\n5. Creating prompt...")
    prompt = create_prompt_for_task(sample, task="all")
    system_prompt = get_system_prompt()
    print(f"   Prompt length: {len(prompt)} characters")
    
    # 6. Invoke model
    print("\n6. Invoking model (this may take a few seconds)...")
    try:
        response = client.invoke_model(
            prompt=prompt,
            model_config=model_config,
            system_prompt=system_prompt
        )
        
        print("\n" + "="*80)
        print("RESULTS")
        print("="*80)
        print(f"\nModel Response:\n{response['text']}")
        
        print("\n" + "-"*80)
        print("Token Usage:")
        usage = response.get('usage', {})
        print(f"  Input tokens: {usage.get('inputTokens', 0)}")
        print(f"  Output tokens: {usage.get('outputTokens', 0)}")
        print(f"  Total: {usage.get('inputTokens', 0) + usage.get('outputTokens', 0)}")
        
        print("\n" + "-"*80)
        print("Ground Truth:")
        print(f"  Error flag: {sample.error_flag}")
        print(f"  Error type: {sample.error_type}")
        print(f"  Error sentence: {sample.error_sentence}")
        print(f"  Corrected sentence: {sample.corrected_sentence}")
        
        print("\n" + "="*80)
        print("✓ Evaluation completed successfully!")
        print("="*80)
        
    except Exception as e:
        print(f"\n✗ Error: {e}")
        print("\nPossible issues:")
        print("  - AWS credentials not configured")
        print("  - Bedrock model access not enabled")
        print("  - Network connectivity issues")
        return 1
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
