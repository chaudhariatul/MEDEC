"""Configuration management for AWS Bedrock evaluation."""

import os
from dataclasses import dataclass, field
from typing import Optional, Dict, Any


@dataclass
class AWSConfig:
    """AWS configuration settings."""
    
    region: str = field(default_factory=lambda: os.getenv("AWS_REGION", "us-east-1"))
    profile: Optional[str] = field(default_factory=lambda: os.getenv("AWS_PROFILE"))
    access_key_id: Optional[str] = field(default_factory=lambda: os.getenv("AWS_ACCESS_KEY_ID"))
    secret_access_key: Optional[str] = field(default_factory=lambda: os.getenv("AWS_SECRET_ACCESS_KEY"))
    session_token: Optional[str] = field(default_factory=lambda: os.getenv("AWS_SESSION_TOKEN"))


@dataclass
class ModelConfig:
    """Model configuration for AWS Bedrock."""
    
    model_id: str
    max_tokens: int = 2048
    temperature: float = 0.7
    top_p: float = 0.9
    # Additional parameters for reasoning models
    thinking_enabled: bool = False
    max_thinking_tokens: Optional[int] = None
    # Model-specific parameters
    additional_params: Dict[str, Any] = field(default_factory=dict)
    
    def __post_init__(self):
        """Validate and adjust configuration based on model type."""
        # Set defaults for reasoning models
        if self.is_reasoning_model():
            self.thinking_enabled = True
            if self.max_thinking_tokens is None:
                self.max_thinking_tokens = 4096
    
    def is_reasoning_model(self) -> bool:
        """Check if this is a reasoning model."""
        reasoning_keywords = [
            "nova-pro-reasoning",
            "nova-premier-reasoning",
            "o1",
            "o3"
        ]
        return any(keyword in self.model_id.lower() for keyword in reasoning_keywords)
    
    def is_nova_model(self) -> bool:
        """Check if this is an Amazon Nova model."""
        return "nova" in self.model_id.lower()
    
    def is_claude_model(self) -> bool:
        """Check if this is an Anthropic Claude model."""
        return "claude" in self.model_id.lower()
    
    def is_mistral_model(self) -> bool:
        """Check if this is a Mistral model."""
        return "mistral" in self.model_id.lower()


# Predefined model configurations
BEDROCK_MODELS = {
    # Amazon Nova Models
    "nova-pro": ModelConfig(
        model_id="us.amazon.nova-pro-v1:0",
        max_tokens=5000,
        temperature=0.7,
    ),
    "nova-lite": ModelConfig(
        model_id="us.amazon.nova-lite-v1:0",
        max_tokens=5000,
        temperature=0.7,
    ),
    "nova-micro": ModelConfig(
        model_id="us.amazon.nova-micro-v1:0",
        max_tokens=5000,
        temperature=0.7,
    ),
    "nova-pro-reasoning": ModelConfig(
        model_id="us.amazon.nova-pro-reasoning-v1:0",
        max_tokens=5000,
        temperature=0.7,
        thinking_enabled=True,
        max_thinking_tokens=4096,
    ),
    "nova-premier-reasoning": ModelConfig(
        model_id="us.amazon.nova-premier-reasoning-v1:0",
        max_tokens=5000,
        temperature=0.7,
        thinking_enabled=True,
        max_thinking_tokens=8192,
    ),
    
    # Anthropic Claude Models
    "claude-3-opus": ModelConfig(
        model_id="anthropic.claude-3-opus-20240229-v1:0",
        max_tokens=4096,
        temperature=0.7,
    ),
    "claude-3-sonnet": ModelConfig(
        model_id="anthropic.claude-3-sonnet-20240229-v1:0",
        max_tokens=4096,
        temperature=0.7,
    ),
    "claude-3-5-sonnet": ModelConfig(
        model_id="anthropic.claude-3-5-sonnet-20240620-v1:0",
        max_tokens=4096,
        temperature=0.7,
    ),
    "claude-3-5-sonnet-v2": ModelConfig(
        model_id="anthropic.claude-3-5-sonnet-20241022-v2:0",
        max_tokens=8000,
        temperature=0.7,
    ),
    "claude-3-haiku": ModelConfig(
        model_id="anthropic.claude-3-haiku-20240307-v1:0",
        max_tokens=4096,
        temperature=0.7,
    ),
    
    # Mistral Models
    "mistral-7b": ModelConfig(
        model_id="mistral.mistral-7b-instruct-v0:2",
        max_tokens=8192,
        temperature=0.7,
    ),
    "mixtral-8x7b": ModelConfig(
        model_id="mistral.mixtral-8x7b-instruct-v0:1",
        max_tokens=4096,
        temperature=0.7,
    ),
    "mistral-large": ModelConfig(
        model_id="mistral.mistral-large-2402-v1:0",
        max_tokens=8192,
        temperature=0.7,
    ),
    "mistral-large-2407": ModelConfig(
        model_id="mistral.mistral-large-2407-v1:0",
        max_tokens=8192,
        temperature=0.7,
    ),
}


@dataclass
class EvaluationConfig:
    """Configuration for MEDEC evaluation."""
    
    dataset_path: str = "/projects/sandbox/MEDEC/MEDEC-MS"
    output_dir: str = "./evaluation_results"
    batch_size: int = 1
    max_retries: int = 3
    retry_delay: float = 1.0
    save_intermediate: bool = True
    verbose: bool = True


def get_model_config(model_name: str) -> ModelConfig:
    """Get model configuration by name.
    
    Args:
        model_name: Name of the model or full model ID
        
    Returns:
        ModelConfig object
        
    Raises:
        ValueError: If model not found
    """
    if model_name in BEDROCK_MODELS:
        return BEDROCK_MODELS[model_name]
    
    # Try to create a default config if model_name looks like a model ID
    if "." in model_name or "/" in model_name:
        return ModelConfig(model_id=model_name)
    
    raise ValueError(
        f"Model '{model_name}' not found. Available models: {list(BEDROCK_MODELS.keys())}"
    )


def list_available_models() -> Dict[str, str]:
    """List all available model configurations.
    
    Returns:
        Dictionary mapping model names to model IDs
    """
    return {name: config.model_id for name, config in BEDROCK_MODELS.items()}
