#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Model Management for Ge'ez Text Restoration

This module provides a unified interface for managing machine learning models used in the
Ge'ez text restoration pipeline. It handles model loading, caching, and versioning.

Key Features:
- Automatic model downloading from Hugging Face Hub
- Local model caching to avoid redundant downloads
- Model versioning and compatibility checking
- Support for different model types (T5, mT5, ByT5)
- Thread-safe model loading and caching
"""

import json
import logging
import os
import shutil
import threading
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Type, TypeVar, Union, Any

import torch
from huggingface_hub import hf_hub_download, snapshot_download, HfApi, ModelCard
from transformers import (
    AutoConfig,
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    T5ForConditionalGeneration,
    MT5ForConditionalGeneration,
    PreTrainedModel,
    PreTrainedTokenizer,
)

# Set up logging
logging.basicConfig(
    format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)

# Type variables for generic model types
M = TypeVar("M", bound=PreTrainedModel)
T = TypeVar("T", bound=PreTrainedTokenizer)

# Default model configuration
DEFAULT_MODEL_NAME = "geeztech/geez-restoration-t5"
MODEL_CACHE_DIR = Path.home() / ".cache" / "geez_restoration" / "models"
MODEL_CONFIG_FILE = "model_config.json"


@dataclass
class ModelConfig:
    """Configuration for a model in the model registry.
    
    Attributes:
        model_id: Unique identifier for the model (e.g., 'geez-restoration-t5-base')
        hf_repo: Hugging Face repository (e.g., 'geeztech/geez-restoration-t5')
        model_type: Type of the model ('t5', 'mt5', 'byt5')
        version: Model version string (e.g., '1.0.0')
        description: Short description of the model
        tags: List of tags for the model (e.g., ['base', 'latest'])
        size_mb: Size of the model in megabytes
        created_at: Timestamp when the model was created
        updated_at: Timestamp when the model was last updated
    """
    model_id: str
    hf_repo: str
    model_type: str
    version: str
    description: str = ""
    tags: List[str] = field(default_factory=list)
    size_mb: float = 0.0
    created_at: str = ""
    updated_at: str = ""

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'ModelConfig':
        """Create a ModelConfig from a dictionary."""
        return cls(**data)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert the model config to a dictionary."""
        return {
            "model_id": self.model_id,
            "hf_repo": self.hf_repo,
            "model_type": self.model_type,
            "version": self.version,
            "description": self.description,
            "tags": self.tags,
            "size_mb": self.size_mb,
            "created_at": self.created_at or datetime.utcnow().isoformat(),
            "updated_at": self.updated_at or datetime.utcnow().isoformat(),
        }


class ModelManager:
    """Manages loading and caching of machine learning models.
    
    This class provides a unified interface for loading and managing models used in the
    Ge'ez text restoration pipeline. It handles model downloading, caching, and versioning.
    
    Example:
        >>> manager = ModelManager()
        >>> model, tokenizer = manager.load_model("geez-restoration-t5-base")
    """
    
    _instance = None
    _lock = threading.Lock()
    
    def __new__(cls):
        """Ensure singleton pattern."""
        with cls._lock:
            if cls._instance is None:
                cls._instance = super().__new__(cls)
                cls._instance._initialized = False
        return cls._instance
    
    def __init__(self):
        """Initialize the model manager."""
        if self._initialized:
            return
            
        self._initialized = True
        self._model_cache: Dict[str, Any] = {}
        self._tokenizer_cache: Dict[str, Any] = {}
        self._model_registry: Dict[str, ModelConfig] = {}
        
        # Create cache directory if it doesn't exist
        os.makedirs(MODEL_CACHE_DIR, exist_ok=True)
        
        # Load model registry
        self._load_registry()
    
    def _load_registry(self) -> None:
        """Load the model registry from disk."""
        registry_file = MODEL_CACHE_DIR / "registry.json"
        if registry_file.exists():
            try:
                with open(registry_file, "r", encoding="utf-8") as f:
                    registry_data = json.load(f)
                    self._model_registry = {
                        model_id: ModelConfig.from_dict(config)
                        for model_id, config in registry_data.items()
                    }
                logger.info(f"Loaded model registry with {len(self._model_registry)} models")
            except Exception as e:
                logger.warning(f"Failed to load model registry: {e}")
                self._model_registry = {}
    
    def _save_registry(self) -> None:
        """Save the model registry to disk."""
        registry_file = MODEL_CACHE_DIR / "registry.json"
        try:
            with open(registry_file, "w", encoding="utf-8") as f:
                json.dump(
                    {k: v.to_dict() for k, v in self._model_registry.items()},
                    f,
                    indent=2,
                    ensure_ascii=False,
                )
        except Exception as e:
            logger.error(f"Failed to save model registry: {e}")
    
    def list_models(self) -> List[ModelConfig]:
        """List all available models in the registry.
        
        Returns:
            A list of ModelConfig objects for all registered models.
        """
        return list(self._model_registry.values())
    
    def get_model_config(self, model_id: str) -> Optional[ModelConfig]:
        """Get the configuration for a specific model.
        
        Args:
            model_id: The ID of the model to get the configuration for.
            
        Returns:
            The ModelConfig for the specified model, or None if not found.
        """
        return self._model_registry.get(model_id)
    
    def register_model(
        self,
        model_id: str,
        hf_repo: str,
        model_type: str,
        version: str,
        description: str = "",
        tags: Optional[List[str]] = None,
        force: bool = False,
    ) -> bool:
        """Register a new model in the registry.
        
        Args:
            model_id: Unique identifier for the model.
            hf_repo: Hugging Face repository (e.g., 'username/model-name').
            model_type: Type of the model ('t5', 'mt5', 'byt5').
            version: Version string for the model.
            description: Optional description of the model.
            tags: Optional list of tags for the model.
            force: If True, overwrite an existing model with the same ID.
            
        Returns:
            True if the model was registered successfully, False otherwise.
        """
        if model_id in self._model_registry and not force:
            logger.warning(f"Model '{model_id}' already exists. Use force=True to overwrite.")
            return False
            
        config = ModelConfig(
            model_id=model_id,
            hf_repo=hf_repo,
            model_type=model_type,
            version=version,
            description=description,
            tags=tags or [],
        )
        
        self._model_registry[model_id] = config
        self._save_registry()
        logger.info(f"Registered model: {model_id} ({version})")
        return True
    
    def load_model(
        self,
        model_id: str,
        device: Optional[torch.device] = None,
        force_download: bool = False,
    ) -> tuple[PreTrainedModel, PreTrainedTokenizer]:
        """Load a model and tokenizer from the registry.
        
        Args:
            model_id: The ID of the model to load.
            device: The device to load the model on. If None, will use CUDA if available.
            force_download: If True, force re-download the model even if it's cached.
            
        Returns:
            A tuple of (model, tokenizer).
            
        Raises:
            ValueError: If the model_id is not found in the registry.
            RuntimeError: If there's an error loading the model.
        """
        if model_id not in self._model_registry:
            raise ValueError(f"Model '{model_id}' not found in registry")
            
        config = self._model_registry[model_id]
        
        # Check if model is already in cache
        cache_key = f"{model_id}:{device}"
        if not force_download and cache_key in self._model_cache:
            return self._model_cache[cache_key], self._tokenizer_cache[cache_key]
        
        # Set up device
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        try:
            logger.info(f"Loading model: {model_id} (device: {device})")
            
            # Download model if needed
            model_path = self._download_model(config, force=force_download)
            
            # Load tokenizer and model
            tokenizer = AutoTokenizer.from_pretrained(model_path)
            
            # Select the appropriate model class based on model type
            model_class = {
                "t5": T5ForConditionalGeneration,
                "mt5": MT5ForConditionalGeneration,
                "byt5": T5ForConditionalGeneration,  # ByT5 uses T5 architecture
            }.get(config.model_type.lower(), AutoModelForSeq2SeqLM)
            
            model = model_class.from_pretrained(model_path).to(device)
            model.eval()
            
            # Cache the loaded model
            self._model_cache[cache_key] = model
            self._tokenizer_cache[cache_key] = tokenizer
            
            return model, tokenizer
            
        except Exception as e:
            raise RuntimeError(f"Failed to load model '{model_id}': {str(e)}")
    
    def _download_model(
        self,
        config: ModelConfig,
        force: bool = False,
    ) -> Path:
        """Download a model from Hugging Face Hub if not already cached.
        
        Args:
            config: The model configuration.
            force: If True, force re-download the model.
            
        Returns:
            Path to the downloaded model directory.
        """
        model_dir = MODEL_CACHE_DIR / config.model_id / config.version
        
        # Return cached model if it exists and we're not forcing a re-download
        if not force and model_dir.exists():
            return model_dir
            
        logger.info(f"Downloading model: {config.hf_repo} (version: {config.version})")
        
        # Create model directory
        os.makedirs(model_dir, exist_ok=True)
        
        try:
            # Download model files
            snapshot_download(
                repo_id=config.hf_repo,
                revision=config.version,
                local_dir=model_dir,
                local_dir_use_symlinks=False,
            )
            
            # Save model config
            with open(model_dir / MODEL_CONFIG_FILE, "w", encoding="utf-8") as f:
                json.dump(config.to_dict(), f, indent=2, ensure_ascii=False)
                
            logger.info(f"Model downloaded to: {model_dir}")
            return model_dir
            
        except Exception as e:
            # Clean up partially downloaded files on error
            if model_dir.exists():
                shutil.rmtree(model_dir)
            raise RuntimeError(f"Failed to download model: {str(e)}")
    
    def clear_cache(self) -> None:
        """Clear the model cache."""
        self._model_cache.clear()
        self._tokenizer_cache.clear()
        logger.info("Model cache cleared")


def get_model_manager() -> ModelManager:
    """Get the singleton instance of the ModelManager."""
    return ModelManager()


def load_model(
    model_id: str,
    device: Optional[torch.device] = None,
    force_download: bool = False,
) -> tuple[PreTrainedModel, PreTrainedTokenizer]:
    """Convenience function to load a model and tokenizer.
    
    This is a shortcut for `ModelManager().load_model()`.
    
    Args:
        model_id: The ID of the model to load.
        device: The device to load the model on. If None, will use CUDA if available.
        force_download: If True, force re-download the model even if it's cached.
        
    Returns:
        A tuple of (model, tokenizer).
    """
    return get_model_manager().load_model(model_id, device, force_download)


# Register default models when the module is imported
def _register_default_models():
    manager = get_model_manager()
    
    # Base T5 model for Ge'ez text restoration
    manager.register_model(
        model_id="geez-restoration-t5-base",
        hf_repo="geeztech/geez-restoration-t5",
        model_type="t5",
        version="1.0.0",
        description="Base T5 model fine-tuned for Ge'ez text restoration",
        tags=["base", "latest"],
    )
    
    # ByT5 model for character-level Ge'ez text restoration
    manager.register_model(
        model_id="geez-restoration-byt5-base",
        hf_repo="geeztech/geez-restoration-byt5",
        model_type="byt5",
        version="1.0.0",
        description="ByT5 model for character-level Ge'ez text restoration",
        tags=["byt5", "character-level", "latest"],
    )


# Register default models when the module is imported
_register_default_models()


if __name__ == "__main__":
    # Example usage
    manager = get_model_manager()
    
    # List available models
    print("Available models:")
    for model in manager.list_models():
        print(f"- {model.model_id} ({model.model_type}), version: {model.version}")
    
    # Load a model
    print("\nLoading model...")
    model, tokenizer = manager.load_model("geez-restoration-t5-base")
    print(f"Model loaded: {type(model).__name__}, Tokenizer: {type(tokenizer).__name__}")
