#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Consolidated Training Script for Ge'ez Text Restoration

This script provides a unified interface for training models for Ge'ez text restoration.
Supports multiple model types (T5, ByT5, mT5) and training configurations.
"""

import os
import json
import logging
import argparse
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import torch
from torch.utils.data import Dataset, DataLoader, random_split
from torch.optim import AdamW
from transformers import (
    T5ForConditionalGeneration,
    T5Tokenizer,
    MT5ForConditionalGeneration,
    ByT5Tokenizer,
    get_linear_schedule_with_warmup,
    set_seed
)
from tqdm import tqdm

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class GeEzDataset(Dataset):
    """Dataset for Ge'ez text restoration."""
    
    def __init__(self, data_path: Union[str, List[Dict]], tokenizer, max_length: int = 256):
        """Initialize the dataset.
        
        Args:
            data_path: Path to JSONL file or list of examples
            tokenizer: Tokenizer to use for encoding
            max_length: Maximum sequence length
        """
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.examples = self._load_examples(data_path)
    
    def _load_examples(self, data_path: Union[str, List[Dict]]) -> List[Dict]:
        """Load examples from a JSONL file or list."""
        if isinstance(data_path, list):
            return data_path
            
        examples = []
        with open(data_path, 'r', encoding='utf-8') as f:
            for line in f:
                example = json.loads(line)
                if 'input' in example and 'target' in example:
                    examples.append({
                        'input': example['input'],
                        'target': example['target']
                    })
        return examples
    
    def __len__(self) -> int:
        return len(self.examples)
    
    def __getitem__(self, idx: int) -> Dict[str, str]:
        return self.examples[idx]

def collate_fn(batch, tokenizer, max_length: int = 256) -> Dict[str, torch.Tensor]:
    """Collate function for DataLoader.
    
    Args:
        batch: List of examples
        tokenizer: Tokenizer to use for encoding
        max_length: Maximum sequence length
        
    Returns:
        Dictionary of batched tensors
    """
    inputs = [item['input'] for item in batch]
    targets = [item['target'] for item in batch]
    
    # Tokenize inputs and targets
    input_encodings = tokenizer(
        inputs,
        max_length=max_length,
        padding='max_length',
        truncation=True,
        return_tensors='pt'
    )
    
    target_encodings = tokenizer(
        targets,
        max_length=max_length,
        padding='max_length',
        truncation=True,
        return_tensors='pt'
    )
    
    return {
        'input_ids': input_encodings['input_ids'],
        'attention_mask': input_encodings['attention_mask'],
        'labels': target_encodings['input_ids'],
        'decoder_attention_mask': target_encodings['attention_mask']
    }

def train_epoch(
    model: torch.nn.Module,
    train_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: Optional[torch.optim.lr_scheduler._LRScheduler],
    device: torch.device,
    max_grad_norm: float = 1.0,
    accumulation_steps: int = 1
) -> float:
    """Train the model for one epoch.
    
    Args:
        model: Model to train
        train_loader: DataLoader for training data
        optimizer: Optimizer to use
        scheduler: Learning rate scheduler
        device: Device to train on
        max_grad_norm: Maximum gradient norm for clipping
        accumulation_steps: Number of steps to accumulate gradients
        
    Returns:
        Average training loss
    """
    model.train()
    total_loss = 0
    optimizer.zero_grad()
    
    for step, batch in enumerate(tqdm(train_loader, desc="Training")):
        # Move batch to device
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['labels'].to(device)
        
        # Forward pass
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels
        )
        
        # Scale loss for gradient accumulation
        loss = outputs.loss / accumulation_steps
        loss.backward()
        
        # Gradient accumulation
        if (step + 1) % accumulation_steps == 0:
            # Clip gradients
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            
            # Update parameters
            optimizer.step()
            if scheduler is not None:
                scheduler.step()
            optimizer.zero_grad()
        
        total_loss += loss.item() * accumulation_steps
    
    return total_loss / len(train_loader)

def evaluate(
    model: torch.nn.Module,
    eval_loader: DataLoader,
    device: torch.device
) -> float:
    """Evaluate the model on the validation set.
    
    Args:
        model: Model to evaluate
        eval_loader: DataLoader for evaluation data
        device: Device to evaluate on
        
    Returns:
        Average evaluation loss
    """
    model.eval()
    total_loss = 0
    
    with torch.no_grad():
        for batch in tqdm(eval_loader, desc="Evaluating"):
            # Move batch to device
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)
            
            # Forward pass
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels
            )
            
            total_loss += outputs.loss.item()
    
    return total_loss / len(eval_loader)

def load_model_and_tokenizer(
    model_name: str,
    model_type: str = 't5',
    from_pretrained: bool = True,
    device: torch.device = None
) -> Tuple[torch.nn.Module, torch.nn.Module]:
    """Load model and tokenizer.
    
    Args:
        model_name: Name or path of the model
        model_type: Type of model ('t5', 'mt5', 'byt5')
        from_pretrained: Whether to load pretrained weights
        device: Device to load the model on
        
    Returns:
        Tuple of (model, tokenizer)
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load tokenizer
    if model_type == 'byt5':
        tokenizer = ByT5Tokenizer.from_pretrained(model_name if from_pretrained else None)
    else:
        tokenizer = T5Tokenizer.from_pretrained(model_name if from_pretrained else None)
    
    # Load model
    if from_pretrained:
        if model_type == 't5':
            model = T5ForConditionalGeneration.from_pretrained(model_name)
        elif model_type == 'mt5':
            model = MT5ForConditionalGeneration.from_pretrained(model_name)
        elif model_type == 'byt5':
            model = T5ForConditionalGeneration.from_pretrained(model_name)
        else:
            raise ValueError(f"Unsupported model type: {model_type}")
    else:
        # Initialize with random weights (for testing)
        config = {
            'd_model': 512,
            'num_layers': 6,
            'num_heads': 8,
            'd_ff': 2048,
            'vocab_size': 32128,
            'decoder_start_token_id': 0,
            'eos_token_id': 1,
            'pad_token_id': 0
        }
        
        if model_type == 't5':
            model = T5ForConditionalGeneration(config=T5Config(**config))
        elif model_type == 'mt5':
            model = MT5ForConditionalGeneration(config=MT5Config(**config))
        elif model_type == 'byt5':
            model = T5ForConditionalGeneration(config=T5Config(**config))
        else:
            raise ValueError(f"Unsupported model type: {model_type}")
    
    model = model.to(device)
    return model, tokenizer

def train(
    train_data: Union[str, List[Dict]],
    val_data: Optional[Union[str, List[Dict]]] = None,
    model_name: str = 'google/byt5-small',
    model_type: str = 'byt5',
    output_dir: str = 'models/geez_restoration',
    num_epochs: int = 10,
    batch_size: int = 8,
    learning_rate: float = 5e-5,
    warmup_steps: int = 1000,
    max_grad_norm: float = 1.0,
    gradient_accumulation_steps: int = 4,
    max_length: int = 256,
    seed: int = 42,
    device: torch.device = None,
    **kwargs
) -> None:
    """Train a model for Ge'ez text restoration.
    
    Args:
        train_data: Path to training data (JSONL) or list of examples
        val_data: Path to validation data (JSONL) or list of examples
        model_name: Name or path of the model
        model_type: Type of model ('t5', 'mt5', 'byt5')
        output_dir: Directory to save the model
        num_epochs: Number of training epochs
        batch_size: Batch size
        learning_rate: Learning rate
        warmup_steps: Number of warmup steps for learning rate scheduler
        max_grad_norm: Maximum gradient norm for clipping
        gradient_accumulation_steps: Number of steps to accumulate gradients
        max_length: Maximum sequence length
        seed: Random seed
        device: Device to train on
        **kwargs: Additional keyword arguments
    """
    # Set random seed for reproducibility
    set_seed(seed)
    
    # Set device
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Load model and tokenizer
    logger.info(f"Loading {model_type.upper()} model: {model_name}")
    model, tokenizer = load_model_and_tokenizer(
        model_name=model_name,
        model_type=model_type,
        device=device
    )
    
    # Save tokenizer
    tokenizer.save_pretrained(output_dir)
    
    # Create datasets
    train_dataset = GeEzDataset(train_data, tokenizer, max_length=max_length)
    
    if val_data is None:
        # Split training data into train/val if no validation set is provided
        val_size = int(0.1 * len(train_dataset))
        train_dataset, val_dataset = random_split(
            train_dataset,
            [len(train_dataset) - val_size, val_size],
            generator=torch.Generator().manual_seed(seed)
        )
    else:
        val_dataset = GeEzDataset(val_data, tokenizer, max_length=max_length)
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=lambda b: collate_fn(b, tokenizer, max_length)
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=lambda b: collate_fn(b, tokenizer, max_length)
    )
    
    # Set up optimizer and scheduler
    optimizer = AdamW(model.parameters(), lr=learning_rate)
    
    # Calculate total training steps
    total_steps = (len(train_loader) // gradient_accumulation_steps) * num_epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps
    )
    
    # Training loop
    best_val_loss = float('inf')
    
    for epoch in range(1, num_epochs + 1):
        logger.info(f"Epoch {epoch}/{num_epochs}")
        
        # Train for one epoch
        train_loss = train_epoch(
            model=model,
            train_loader=train_loader,
            optimizer=optimizer,
            scheduler=scheduler,
            device=device,
            max_grad_norm=max_grad_norm,
            accumulation_steps=gradient_accumulation_steps
        )
        
        # Evaluate on validation set
        val_loss = evaluate(
            model=model,
            eval_loader=val_loader,
            device=device
        )
        
        logger.info(f"Epoch {epoch}: Train Loss = {train_loss:.4f}, Val Loss = {val_loss:.4f}")
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            model.save_pretrained(output_dir)
            logger.info(f"Saved best model to {output_dir}")
    
    logger.info("Training complete!")

def main():
    """Main function for command-line usage."""
    parser = argparse.ArgumentParser(description="Train a model for Ge'ez text restoration")
    
    # Data arguments
    parser.add_argument('--train-data', type=str, required=True,
                        help="Path to training data (JSONL)")
    parser.add_argument('--val-data', type=str, default=None,
                        help="Path to validation data (JSONL)")
    
    # Model arguments
    parser.add_argument('--model-name', type=str, default='google/byt5-small',
                        help="Name or path of the pretrained model")
    parser.add_argument('--model-type', type=str, default='byt5',
                        choices=['t5', 'mt5', 'byt5'],
                        help="Type of model to train")
    
    # Training arguments
    parser.add_argument('--output-dir', type=str, default='models/geez_restoration',
                        help="Directory to save the model")
    parser.add_argument('--num-epochs', type=int, default=10,
                        help="Number of training epochs")
    parser.add_argument('--batch-size', type=int, default=8,
                        help="Batch size")
    parser.add_argument('--learning-rate', type=float, default=5e-5,
                        help="Learning rate")
    parser.add_argument('--warmup-steps', type=int, default=1000,
                        help="Number of warmup steps for learning rate scheduler")
    parser.add_argument('--max-grad-norm', type=float, default=1.0,
                        help="Maximum gradient norm for clipping")
    parser.add_argument('--gradient-accumulation-steps', type=int, default=4,
                        help="Number of steps to accumulate gradients")
    parser.add_argument('--max-length', type=int, default=256,
                        help="Maximum sequence length")
    parser.add_argument('--seed', type=int, default=42,
                        help="Random seed")
    
    args = parser.parse_args()
    
    # Train the model
    train(
        train_data=args.train_data,
        val_data=args.val_data,
        model_name=args.model_name,
        model_type=args.model_type,
        output_dir=args.output_dir,
        num_epochs=args.num_epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        warmup_steps=args.warmup_steps,
        max_grad_norm=args.max_grad_norm,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        max_length=args.max_length,
        seed=args.seed
    )

if __name__ == "__main__":
    main()
