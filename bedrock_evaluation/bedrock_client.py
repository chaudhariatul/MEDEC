"""AWS Bedrock client for model invocations."""

import json
import time
import logging
from typing import Dict, Any, Optional, List
import boto3
from botocore.exceptions import ClientError

from .config import AWSConfig, ModelConfig

logger = logging.getLogger(__name__)


class BedrockClient:
    """Client for invoking AWS Bedrock models."""
    
    def __init__(self, aws_config: Optional[AWSConfig] = None):
        """Initialize Bedrock client.
        
        Args:
            aws_config: AWS configuration. If None, uses default config.
        """
        self.aws_config = aws_config or AWSConfig()
        self.client = self._create_client()
        
    def _create_client(self):
        """Create boto3 Bedrock runtime client."""
        client_kwargs = {
            "service_name": "bedrock-runtime",
            "region_name": self.aws_config.region,
        }
        
        # Add credentials if provided
        if self.aws_config.access_key_id and self.aws_config.secret_access_key:
            client_kwargs["aws_access_key_id"] = self.aws_config.access_key_id
            client_kwargs["aws_secret_access_key"] = self.aws_config.secret_access_key
            if self.aws_config.session_token:
                client_kwargs["aws_session_token"] = self.aws_config.session_token
        
        # Use profile if specified
        if self.aws_config.profile:
            session = boto3.Session(profile_name=self.aws_config.profile)
            return session.client(**client_kwargs)
        
        return boto3.client(**client_kwargs)
    
    def invoke_model(
        self,
        prompt: str,
        model_config: ModelConfig,
        max_retries: int = 3,
        retry_delay: float = 1.0,
        system_prompt: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Invoke a Bedrock model with proper formatting and retry logic.
        
        Args:
            prompt: User prompt/question
            model_config: Model configuration
            max_retries: Maximum number of retry attempts
            retry_delay: Delay between retries in seconds
            system_prompt: Optional system prompt
            
        Returns:
            Dictionary containing response and metadata
            
        Raises:
            Exception: If all retry attempts fail
        """
        for attempt in range(max_retries):
            try:
                # Format request based on model type
                request_body = self._format_request(
                    prompt=prompt,
                    model_config=model_config,
                    system_prompt=system_prompt,
                )
                
                # Invoke model
                response = self.client.invoke_model(
                    modelId=model_config.model_id,
                    body=json.dumps(request_body),
                )
                
                # Parse response
                response_body = json.loads(response["body"].read())
                
                # Extract content based on model type
                result = self._parse_response(
                    response_body=response_body,
                    model_config=model_config,
                )
                
                # Add metadata
                result["model_id"] = model_config.model_id
                result["request_body"] = request_body
                
                return result
                
            except ClientError as e:
                error_code = e.response.get("Error", {}).get("Code", "Unknown")
                error_message = e.response.get("Error", {}).get("Message", str(e))
                
                logger.warning(
                    f"Attempt {attempt + 1}/{max_retries} failed: {error_code} - {error_message}"
                )
                
                if attempt < max_retries - 1:
                    # Exponential backoff
                    wait_time = retry_delay * (2 ** attempt)
                    time.sleep(wait_time)
                else:
                    raise Exception(
                        f"Failed after {max_retries} attempts: {error_code} - {error_message}"
                    )
            
            except Exception as e:
                logger.warning(f"Attempt {attempt + 1}/{max_retries} failed: {str(e)}")
                
                if attempt < max_retries - 1:
                    wait_time = retry_delay * (2 ** attempt)
                    time.sleep(wait_time)
                else:
                    raise
    
    def _format_request(
        self,
        prompt: str,
        model_config: ModelConfig,
        system_prompt: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Format request body based on model type.
        
        Args:
            prompt: User prompt
            model_config: Model configuration
            system_prompt: Optional system prompt
            
        Returns:
            Formatted request body
        """
        if model_config.is_nova_model():
            return self._format_nova_request(prompt, model_config, system_prompt)
        elif model_config.is_claude_model():
            return self._format_claude_request(prompt, model_config, system_prompt)
        elif model_config.is_mistral_model():
            return self._format_mistral_request(prompt, model_config, system_prompt)
        else:
            # Default format (similar to Claude)
            return self._format_claude_request(prompt, model_config, system_prompt)
    
    def _format_nova_request(
        self,
        prompt: str,
        model_config: ModelConfig,
        system_prompt: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Format request for Amazon Nova models."""
        messages = [{"role": "user", "content": [{"text": prompt}]}]
        
        request_body = {
            "messages": messages,
            "inferenceConfig": {
                "max_new_tokens": model_config.max_tokens,
                "temperature": model_config.temperature,
                "top_p": model_config.top_p,
            },
        }
        
        # Add system prompt if provided
        if system_prompt:
            request_body["system"] = [{"text": system_prompt}]
        
        # Add reasoning parameters for reasoning models
        if model_config.thinking_enabled and model_config.max_thinking_tokens:
            request_body["inferenceConfig"]["thinkingConfig"] = {
                "enabled": True,
                "maxThinkingTokens": model_config.max_thinking_tokens,
            }
        
        # Add any additional parameters
        if model_config.additional_params:
            request_body.update(model_config.additional_params)
        
        return request_body
    
    def _format_claude_request(
        self,
        prompt: str,
        model_config: ModelConfig,
        system_prompt: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Format request for Anthropic Claude models."""
        messages = [{"role": "user", "content": prompt}]
        
        request_body = {
            "messages": messages,
            "max_tokens": model_config.max_tokens,
            "temperature": model_config.temperature,
            "top_p": model_config.top_p,
            "anthropic_version": "bedrock-2023-05-31",
        }
        
        # Add system prompt if provided
        if system_prompt:
            request_body["system"] = system_prompt
        
        # Add any additional parameters
        if model_config.additional_params:
            request_body.update(model_config.additional_params)
        
        return request_body
    
    def _format_mistral_request(
        self,
        prompt: str,
        model_config: ModelConfig,
        system_prompt: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Format request for Mistral models."""
        # Mistral uses a chat format
        full_prompt = prompt
        if system_prompt:
            full_prompt = f"<s>[INST] {system_prompt}\n\n{prompt} [/INST]"
        else:
            full_prompt = f"<s>[INST] {prompt} [/INST]"
        
        request_body = {
            "prompt": full_prompt,
            "max_tokens": model_config.max_tokens,
            "temperature": model_config.temperature,
            "top_p": model_config.top_p,
        }
        
        # Add any additional parameters
        if model_config.additional_params:
            request_body.update(model_config.additional_params)
        
        return request_body
    
    def _parse_response(
        self,
        response_body: Dict[str, Any],
        model_config: ModelConfig,
    ) -> Dict[str, Any]:
        """Parse response based on model type.
        
        Args:
            response_body: Raw response from Bedrock
            model_config: Model configuration
            
        Returns:
            Parsed response with text and metadata
        """
        result = {
            "text": "",
            "thinking": None,
            "usage": {},
            "raw_response": response_body,
        }
        
        if model_config.is_nova_model():
            # Nova format
            if "output" in response_body:
                output = response_body["output"]
                if "message" in output:
                    content = output["message"].get("content", [])
                    for item in content:
                        if isinstance(item, dict):
                            if "text" in item:
                                result["text"] += item["text"]
                            elif "thinking" in item:
                                result["thinking"] = item["thinking"]
            
            # Extract usage stats
            if "usage" in response_body:
                result["usage"] = response_body["usage"]
                
        elif model_config.is_claude_model():
            # Claude format
            if "content" in response_body:
                content = response_body["content"]
                if isinstance(content, list):
                    for item in content:
                        if isinstance(item, dict) and "text" in item:
                            result["text"] += item["text"]
                elif isinstance(content, str):
                    result["text"] = content
            
            # Extract usage stats
            if "usage" in response_body:
                result["usage"] = response_body["usage"]
                
        elif model_config.is_mistral_model():
            # Mistral format
            if "outputs" in response_body:
                outputs = response_body["outputs"]
                if isinstance(outputs, list) and len(outputs) > 0:
                    result["text"] = outputs[0].get("text", "")
            
        else:
            # Try to extract text from common fields
            if "content" in response_body:
                if isinstance(response_body["content"], list):
                    for item in response_body["content"]:
                        if isinstance(item, dict) and "text" in item:
                            result["text"] += item["text"]
                else:
                    result["text"] = str(response_body["content"])
            elif "output" in response_body:
                result["text"] = str(response_body["output"])
            elif "text" in response_body:
                result["text"] = response_body["text"]
        
        return result
    
    def batch_invoke(
        self,
        prompts: List[str],
        model_config: ModelConfig,
        system_prompt: Optional[str] = None,
        max_retries: int = 3,
        retry_delay: float = 1.0,
        progress_callback: Optional[callable] = None,
    ) -> List[Dict[str, Any]]:
        """Invoke model on a batch of prompts.
        
        Args:
            prompts: List of prompts
            model_config: Model configuration
            system_prompt: Optional system prompt
            max_retries: Maximum retry attempts per prompt
            retry_delay: Delay between retries
            progress_callback: Optional callback function called after each prompt
            
        Returns:
            List of response dictionaries
        """
        results = []
        
        for i, prompt in enumerate(prompts):
            try:
                result = self.invoke_model(
                    prompt=prompt,
                    model_config=model_config,
                    max_retries=max_retries,
                    retry_delay=retry_delay,
                    system_prompt=system_prompt,
                )
                results.append(result)
                
                if progress_callback:
                    progress_callback(i + 1, len(prompts), result)
                    
            except Exception as e:
                logger.error(f"Failed to process prompt {i}: {str(e)}")
                results.append({
                    "text": "",
                    "error": str(e),
                    "model_id": model_config.model_id,
                })
        
        return results
