#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Simple training script for Ge'ez T5 model without Trainer.
"""

import os
import json
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import T5ForConditionalGeneration, T5Tokenizer
from torch.optim import AdamW
from tqdm import tqdm
import logging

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
                examples.append(example)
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

def train_epoch(model, dataloader, optimizer, device):
    model.train()
    total_loss = 0
    
    progress_bar = tqdm(dataloader, desc="Training")
    for batch in progress_bar:
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['labels'].to(device)
        
        optimizer.zero_grad()
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels
        )
        
        loss = outputs.loss
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        progress_bar.set_postfix({'loss': loss.item()})
    
    return total_loss / len(dataloader)

def main():
    # Configuration
    model_name = 't5-small'
    train_file = 'data/processed/enhanced_training_data.jsonl'
    output_dir = 'models/geez_t5_simple'
    batch_size = 4
    num_epochs = 3
    learning_rate = 1e-4
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Load tokenizer and model
    logger.info("Loading tokenizer and model...")
    tokenizer = T5Tokenizer.from_pretrained(model_name)
    model = T5ForConditionalGeneration.from_pretrained(model_name).to(device)
    
    # Load dataset
    logger.info("Loading dataset...")
    train_dataset = GeEzDataset(train_file, tokenizer)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    
    # Set up optimizer
    optimizer = AdamW(model.parameters(), lr=learning_rate)
    
    # Training loop
    logger.info("Starting training...")
    best_loss = float('inf')
    
    for epoch in range(num_epochs):
        logger.info(f"Epoch {epoch + 1}/{num_epochs}")
        train_loss = train_epoch(model, train_loader, optimizer, device)
        logger.info(f"Epoch {epoch + 1} - Train loss: {train_loss:.4f}")
        
        # Only save if this is the best model so far
        if train_loss < best_loss:
            best_loss = train_loss
            logger.info(f"New best model found! Saving to {output_dir}")
            # Save only the best model
            model.save_pretrained(output_dir)
            tokenizer.save_pretrained(output_dir)
    
    logger.info(f"Training complete! Best model saved to {output_dir} with loss: {best_loss:.4f}")

if __name__ == "__main__":
    main()
