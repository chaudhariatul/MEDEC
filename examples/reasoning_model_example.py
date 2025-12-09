#!/usr/bin/env python3
"""
Example demonstrating reasoning models with extended thinking capabilities.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from bedrock_evaluation.config import get_model_config, AWSConfig
from bedrock_evaluation.bedrock_client import BedrockClient
from bedrock_evaluation.dataset import (
    MEDECDataset, create_prompt_for_task, get_system_prompt
)


def main():
    print("="*80)
    print("Reasoning Model Example - Nova Pro Reasoning")
    print("="*80)
    
    # Initialize
    dataset = MEDECDataset()
    test_examples = dataset.load_split("test")
    sample = test_examples[0]
    
    print(f"\nAnalyzing: {sample.text_id}")
    print(f"Ground truth error type: {sample.error_type}")
    
    # Configure reasoning model
    print("\n" + "-"*80)
    print("Configuring Nova Pro Reasoning Model")
    print("-"*80)
    
    reasoning_config = get_model_config("nova-pro-reasoning")
    print(f"Model ID: {reasoning_config.model_id}")
    print(f"Thinking enabled: {reasoning_config.thinking_enabled}")
    print(f"Max thinking tokens: {reasoning_config.max_thinking_tokens}")
    print(f"Max output tokens: {reasoning_config.max_tokens}")
    
    # Initialize client
    aws_config = AWSConfig(region="us-east-1")
    client = BedrockClient(aws_config)
    
    # Create prompt
    prompt = create_prompt_for_task(sample, task="all")
    system_prompt = get_system_prompt()
    
    # Invoke reasoning model
    print("\n" + "-"*80)
    print("Invoking Model with Extended Thinking...")
    print("-"*80)
    print("(This may take longer as the model performs internal reasoning)")
    
    try:
        response = client.invoke_model(
            prompt=prompt,
            model_config=reasoning_config,
            system_prompt=system_prompt
        )
        
        # Display results
        print("\n" + "="*80)
        print("REASONING PROCESS (Model's Internal Thinking)")
        print("="*80)
        
        if response.get('thinking'):
            thinking = response['thinking']
            # Truncate if too long
            if len(thinking) > 1000:
                print(thinking[:1000])
                print(f"\n... (truncated, full length: {len(thinking)} characters)")
            else:
                print(thinking)
        else:
            print("(No thinking process captured - may not be available for this model)")
        
        print("\n" + "="*80)
        print("FINAL ANSWER")
        print("="*80)
        print(response['text'])
        
        print("\n" + "="*80)
        print("TOKEN USAGE BREAKDOWN")
        print("="*80)
        usage = response.get('usage', {})
        input_tokens = usage.get('inputTokens', 0)
        output_tokens = usage.get('outputTokens', 0)
        thinking_tokens = usage.get('thinkingTokens', 0)
        total = input_tokens + output_tokens + thinking_tokens
        
        print(f"Input tokens:    {input_tokens:6d} ({input_tokens/total*100:5.1f}%)")
        print(f"Output tokens:   {output_tokens:6d} ({output_tokens/total*100:5.1f}%)")
        print(f"Thinking tokens: {thinking_tokens:6d} ({thinking_tokens/total*100:5.1f}%)")
        print(f"{'─'*40}")
        print(f"Total tokens:    {total:6d} (100.0%)")
        
        print("\n" + "="*80)
        print("GROUND TRUTH")
        print("="*80)
        print(f"Error flag: {sample.error_flag}")
        print(f"Error type: {sample.error_type}")
        print(f"Error sentence:\n  {sample.error_sentence}")
        print(f"Corrected sentence:\n  {sample.corrected_sentence}")
        
        print("\n✓ Reasoning model evaluation completed!")
        
    except Exception as e:
        print(f"\n✗ Error: {e}")
        return 1
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
