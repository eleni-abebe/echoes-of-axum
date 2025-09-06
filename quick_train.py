#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Quick training script for Ge'ez T5 model.
"""

import os
import logging
from pathlib import Path
from transformers import T5ForConditionalGeneration, T5Tokenizer, Trainer, TrainingArguments
from torch.utils.data import Dataset
import json

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class GeEzDataset(Dataset):
    def __init__(self, file_path, tokenizer, max_length=128):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.examples = self._load_examples(file_path)
    
    def _load_examples(self, file_path):
        examples = []
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                example = json.loads(line)
                examples.append({
                    'input': example['input'],
                    'target': example['target']
                })
        return examples
    
    def __len__(self):
        return len(self.examples)
    
    def __getitem__(self, idx):
        example = self.examples[idx]
        input_encoding = self.tokenizer(
            example['input'],
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        target_encoding = self.tokenizer(
            example['target'],
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        return {
            'input_ids': input_encoding['input_ids'].squeeze(),
            'attention_mask': input_encoding['attention_mask'].squeeze(),
            'labels': target_encoding['input_ids'].squeeze()
        }

def main():
    # Configuration
    model_name = 't5-small'
    train_file = 'data/processed/enhanced_training_data.jsonl'
    output_dir = 'models/geez_t5_quick'
    
    # Create output directory
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    # Load tokenizer and model
    logger.info("Loading tokenizer and model...")
    tokenizer = T5Tokenizer.from_pretrained(model_name)
    model = T5ForConditionalGeneration.from_pretrained(model_name)
    
    # Load dataset
    logger.info("Loading dataset...")
    train_dataset = GeEzDataset(train_file, tokenizer)
    
    # Training arguments
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=3,
        per_device_train_batch_size=8,
        save_steps=100,
        save_total_limit=2,
        logging_dir=f"{output_dir}/logs",
        logging_steps=10,
        learning_rate=1e-4,
        warmup_steps=100,
        weight_decay=0.01,
    )
    
    # Initialize Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
    )
    
    # Train the model
    logger.info("Starting training...")
    trainer.train()
    
    # Save the final model
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
    logger.info(f"Training complete! Model saved to {output_dir}")

if __name__ == "__main__":
    main()
