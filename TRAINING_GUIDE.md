# Ge'ez Text Restoration - Training Guide

This guide explains how to train models for Ge'ez text restoration using the consolidated training script.

## Features

- Supports multiple model types: T5, mT5, and ByT5
- Configurable training parameters
- Gradient accumulation for large batch sizes
- Learning rate scheduling with warmup
- Model checkpointing
- Mixed precision training

## Installation

1. Clone the repository:
   ```bash
   git clone <repository-url>
   cd <repository-name>
   ```

2. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Training

### Basic Usage

```bash
python train.py \
    --train-data data/processed/train.jsonl \
    --val-data data/processed/val.jsonl \
    --model-type byt5 \
    --model-name google/byt5-small \
    --output-dir models/geez_restoration \
    --num-epochs 10 \
    --batch-size 8 \
    --learning-rate 5e-5
```

### Arguments

#### Required Arguments
- `--train-data`: Path to the training data file (JSONL format)
- `--val-data`: Path to the validation data file (JSONL format)

#### Model Arguments
- `--model-type`: Type of model to train (`t5`, `mt5`, or `byt5`)
- `--model-name`: Name or path of the pretrained model (default: `google/byt5-small`)

#### Training Arguments
- `--output-dir`: Directory to save the trained model (default: `models/geez_restoration`)
- `--num-epochs`: Number of training epochs (default: `10`)
- `--batch-size`: Batch size (default: `8`)
- `--learning-rate`: Learning rate (default: `5e-5`)
- `--warmup-steps`: Number of warmup steps for learning rate scheduler (default: `1000`)
- `--max-grad-norm`: Maximum gradient norm for clipping (default: `1.0`)
- `--gradient-accumulation-steps`: Number of steps to accumulate gradients (default: `4`)
- `--max-length`: Maximum sequence length (default: `256`)
- `--seed`: Random seed (default: `42`)

## Data Format

The training and validation data should be in JSONL format, where each line is a JSON object with the following structure:

```json
{
    "input": "<corrupted_text>",
    "target": "<original_text>"
}
```

Example:
```json
{"input": "ሰላም፡ ለአንተ፡ ወልደ፡ ሰብአ፡ ዘንተ፡ ወልድከ፡ ወውልድከ፡ ወውልደ፡ ወልድከ።", "target": "ሰላም፡ ለአንተ፡ ወልደ፡ ሰብአ፡ ዘንተ፡ ወልድከ፡ ወውልድከ፡ ወውልደ፡ ወልድከ።"}
```

## Model Checkpoints

During training, the best model (based on validation loss) will be saved to the specified output directory. The directory will contain:

- `config.json`: Model configuration
- `pytorch_model.bin`: Model weights
- `special_tokens_map.json`: Special tokens mapping
- `tokenizer_config.json`: Tokenizer configuration
- `tokenizer.json`: Tokenizer data

## Tips for Training

1. **Model Selection**:
   - Use `byt5` for character-level modeling, which works well with Ge'ez script
   - Use `mt5` for multilingual capabilities
   - Use `t5` for English-focused models

2. **Batch Size and Gradient Accumulation**:
   - If you run into CUDA out of memory errors, reduce the batch size
   - Use gradient accumulation to effectively increase the batch size

3. **Learning Rate**:
   - Start with a small learning rate (e.g., 5e-5) and adjust based on training dynamics
   - Use learning rate warmup to stabilize training

4. **Sequence Length**:
   - Adjust `--max-length` based on your data
   - Longer sequences require more memory

## Example Commands

### Train a ByT5 model with custom parameters
```bash
python train.py \
    --train-data data/processed/train.jsonl \
    --val-data data/processed/val.jsonl \
    --model-type byt5 \
    --model-name google/byt5-base \
    --output-dir models/geez_restoration_base \
    --num-epochs 20 \
    --batch-size 16 \
    --learning-rate 3e-5 \
    --warmup-steps 2000 \
    --max-grad-norm 1.0 \
    --gradient-accumulation-steps 2 \
    --max-length 512 \
    --seed 42
```

### Train an mT5 model
```bash
python train.py \
    --train-data data/processed/train.jsonl \
    --val-data data/processed/val.jsonl \
    --model-type mt5 \
    --model-name google/mt5-base \
    --output-dir models/mt5_geez_restoration \
    --num-epochs 15 \
    --batch-size 8 \
    --learning-rate 2e-5
```

## Troubleshooting

### CUDA Out of Memory
- Reduce the batch size
- Use gradient accumulation
- Reduce the maximum sequence length
- Use a smaller model

### Training is Slow
- Increase the batch size if possible
- Use mixed precision training (add `--fp16` if using a GPU)
- Use a smaller model

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
