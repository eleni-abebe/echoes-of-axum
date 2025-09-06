# Model Management

This document describes the model management system for the Ge'ez Text Restoration project.

## Overview

The model management system provides a unified interface for:
- Downloading and caching models from Hugging Face Hub
- Managing different model versions
- Loading models with automatic device detection
- Registering and discovering available models

## Key Components

### ModelManager

The `ModelManager` class is the main entry point for model management. It provides:
- Thread-safe model loading and caching
- Automatic model downloading from Hugging Face Hub
- Model versioning and compatibility checking
- Registry of available models

### ModelConfig

The `ModelConfig` class stores metadata about a model, including:
- Model ID and version
- Hugging Face repository
- Model type (T5, mT5, ByT5)
- Description and tags
- Size and timestamps

## Usage

### Initializing the Model Manager

```python
from app.model_manager import get_model_manager

# Get the singleton instance of ModelManager
manager = get_model_manager()
```

### Listing Available Models

```python
# List all available models
models = manager.list_models()
for model in models:
    print(f"{model.model_id} ({model.model_type}), version: {model.version}")
    print(f"  {model.description}")
    if model.tags:
        print(f"  Tags: {', '.join(model.tags)}")
```

### Loading a Model

```python
# Load a model with automatic device detection
model, tokenizer = manager.load_model("geez-restoration-t5-base")

# Force download the model (even if cached)
model, tokenizer = manager.load_model("geez-restoration-t5-base", force_download=True)

# Specify a device
import torch
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model, tokenizer = manager.load_model("geez-restoration-t5-base", device=device)
```

### Registering a New Model

```python
# Register a new model in the registry
manager.register_model(
    model_id="my-custom-model",
    hf_repo="username/my-custom-model",
    model_type="t5",
    version="1.0.0",
    description="My custom model for Ge'ez text restoration",
    tags=["custom", "experimental"],
)
```

## Model Directory Structure

Models are cached in the following directory structure:

```
~/.cache/geez_restoration/
└── models/
    ├── registry.json              # Model registry
    └── {model_id}/
        └── {version}/             # Model version
            ├── config.json        # Model configuration
            ├── pytorch_model.bin  # Model weights
            ├── tokenizer.json     # Tokenizer data
            └── ...                # Other model files
```

## Best Practices

1. **Model Versioning**: Always specify version numbers for models to ensure reproducibility.
2. **Caching**: The system automatically caches downloaded models to avoid redundant downloads.
3. **Memory Management**: Clear the model cache when not needed to free up memory.
4. **Error Handling**: Always handle potential errors when loading models, especially in production.

## Adding New Models

To add a new model to the registry:

1. Upload your model to Hugging Face Hub
2. Register it using `register_model()` with appropriate metadata
3. Test the model loading process
4. Document the model's purpose and usage

## Troubleshooting

### Model Loading Issues

- **CUDA Out of Memory**: Try loading the model on CPU or use a smaller batch size.
- **Missing Files**: Ensure all required model files are present in the Hugging Face repository.
- **Version Mismatch**: Check that the model version in the registry matches the one on Hugging Face Hub.

### Performance Optimization

- Use `torch.compile()` to optimize model performance (PyTorch 2.0+)
- Enable mixed precision training with `torch.cuda.amp`
- Use `torch.jit.trace` or `torch.jit.script` for production deployment

## License

This model management system is part of the Ge'ez Text Restoration project and is licensed under the MIT License.
