"""
Tests for the model manager module.
"""

import json
import shutil
from pathlib import Path

import pytest
import torch
from app.model_manager import ModelManager, ModelConfig, MODEL_CACHE_DIR


def test_model_config_creation():
    """Test creating a ModelConfig instance."""
    config = ModelConfig(
        model_id="test-model",
        hf_repo="test-org/test-model",
        model_type="t5",
        version="1.0.0",
        description="A test model",
        tags=["test", "small"],
    )
    
    assert config.model_id == "test-model"
    assert config.hf_repo == "test-org/test-model"
    assert config.model_type == "t5"
    assert "test" in config.tags


def test_model_config_serialization():
    """Test serializing and deserializing a ModelConfig."""
    config = ModelConfig(
        model_id="test-model",
        hf_repo="test-org/test-model",
        model_type="t5",
        version="1.0.0",
    )
    
    # Convert to dict and back
    config_dict = config.to_dict()
    new_config = ModelConfig.from_dict(config_dict)
    
    assert new_config.model_id == config.model_id
    assert new_config.hf_repo == config.hf_repo
    assert new_config.version == config.version


class TestModelManager:
    """Tests for the ModelManager class."""
    
    @pytest.fixture(autouse=True)
    def setup_and_teardown(self):
        """Set up and clean up for each test."""
        # Clear the cache before each test
        if MODEL_CACHE_DIR.exists():
            shutil.rmtree(MODEL_CACHE_DIR)
        MODEL_CACHE_DIR.mkdir(parents=True)
        
        # Create a test model directory
        self.test_model_dir = MODEL_CACHE_DIR / "test-model" / "1.0.0"
        self.test_model_dir.mkdir(parents=True)
        
        # Create a dummy model config
        self.test_config = {
            "model_id": "test-model",
            "hf_repo": "test-org/test-model",
            "model_type": "t5",
            "version": "1.0.0",
            "description": "A test model",
            "tags": ["test"],
            "size_mb": 10.0,
            "created_at": "2023-01-01T00:00:00",
            "updated_at": "2023-01-01T00:00:00",
        }
        
        # Save the config
        with open(self.test_model_dir / "model_config.json", "w") as f:
            json.dump(self.test_config, f)
        
        # Create a dummy model file
        with open(self.test_model_dir / "pytorch_model.bin", "wb") as f:
            f.write(b"dummy model data")
        
        # Create a dummy tokenizer file
        with open(self.test_model_dir / "tokenizer.json", "w") as f:
            json.dump({"dummy": "tokenizer"}, f)
        
        yield  # Test runs here
        
        # Clean up after each test
        if MODEL_CACHE_DIR.exists():
            shutil.rmtree(MODEL_CACHE_DIR)
    
    def test_register_model(self):
        """Test registering a new model."""
        manager = ModelManager()
        
        # Register a new model
        success = manager.register_model(
            model_id="new-test-model",
            hf_repo="test-org/new-test-model",
            model_type="t5",
            version="1.0.0",
            description="A new test model",
            tags=["test", "new"],
        )
        
        assert success
        
        # Check that the model was registered
        config = manager.get_model_config("new-test-model")
        assert config is not None
        assert config.model_id == "new-test-model"
        assert config.version == "1.0.0"
    
    def test_duplicate_model_registration(self):
        """Test that duplicate model registration fails without force."""
        manager = ModelManager()
        
        # Register a model
        manager.register_model(
            model_id="duplicate-model",
            hf_repo="test-org/duplicate-model",
            model_type="t5",
            version="1.0.0",
        )
        
        # Try to register the same model again
        success = manager.register_model(
            model_id="duplicate-model",
            hf_repo="test-org/duplicate-model",
            model_type="t5",
            version="2.0.0",
        )
        
        # Should fail without force=True
        assert not success
        
        # Check that the version wasn't updated
        config = manager.get_model_config("duplicate-model")
        assert config.version == "1.0.0"
    
    def test_force_model_registration(self):
        """Test that force registration updates an existing model."""
        manager = ModelManager()
        
        # Register a model
        manager.register_model(
            model_id="force-model",
            hf_repo="test-org/force-model",
            model_type="t5",
            version="1.0.0",
        )
        
        # Force register with a new version
        success = manager.register_model(
            model_id="force-model",
            hf_repo="test-org/force-model",
            model_type="t5",
            version="2.0.0",
            force=True,
        )
        
        assert success
        
        # Check that the version was updated
        config = manager.get_model_config("force-model")
        assert config.version == "2.0.0"
    
    def test_list_models(self):
        """Test listing registered models."""
        manager = ModelManager()
        
        # Register some test models
        manager.register_model(
            model_id="model1",
            hf_repo="test-org/model1",
            model_type="t5",
            version="1.0.0",
        )
        
        manager.register_model(
            model_id="model2",
            hf_repo="test-org/model2",
            model_type="mt5",
            version="1.0.0",
        )
        
        # Get the list of models
        models = manager.list_models()
        
        # Should include both models plus any default models
        model_ids = [m.model_id for m in models]
        assert "model1" in model_ids
        assert "model2" in model_ids
    
    @pytest.mark.skip(reason="Requires actual model download")
    def test_load_model(self, device):
        """Test loading a model (skipped by default to avoid downloads)."""
        manager = ModelManager()
        
        # Register a small test model
        manager.register_model(
            model_id="test-tiny-model",
            hf_repo="google/byt5-small",
            model_type="byt5",
            version="main",
        )
        
        # Load the model
        model, tokenizer = manager.load_model(
            "test-tiny-model",
            device=device,
            force_download=True,
        )
        
        # Check that the model and tokenizer were loaded correctly
        assert model is not None
        assert tokenizer is not None
        
        # Check that the model is on the correct device
        assert next(model.parameters()).device == device
        
        # Test that the model can process input
        input_text = "Test input text"
        inputs = tokenizer(input_text, return_tensors="pt").to(device)
        outputs = model.generate(**inputs)
        decoded = tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        assert isinstance(decoded, str)
    
    def test_clear_cache(self):
        """Test clearing the model cache."""
        manager = ModelManager()
        
        # Add something to the cache
        manager._model_cache["test"] = "dummy"
        manager._tokenizer_cache["test"] = "dummy"
        
        # Clear the cache
        manager.clear_cache()
        
        # Check that the cache is empty
        assert not manager._model_cache
        assert not manager._tokenizer_cache
