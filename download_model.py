#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Download the fine-tuned Ge'ez T5 model and tokenizer.
"""

import os
import sys
import logging
from pathlib import Path
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Model configuration
MODEL_NAME = "t5-small"  # Base model to use
MODEL_SAVE_PATH = Path("models/geez_t5")


def download_model():
    """Download the model and tokenizer."""
    try:
        # Create model directory if it doesn't exist
        MODEL_SAVE_PATH.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"Downloading model: {MODEL_NAME}")
        
        # Download and save tokenizer
        logger.info("Downloading tokenizer...")
        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        tokenizer.save_pretrained(MODEL_SAVE_PATH)
        
        # Download and save model
        logger.info("Downloading model...")
        model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)
        model.save_pretrained(MODEL_SAVE_PATH, safe_serialization=True)
        
        logger.info(f"Model and tokenizer saved to {MODEL_SAVE_PATH}")
        return True
        
    except Exception as e:
        logger.error(f"Failed to download model: {str(e)}")
        return False


if __name__ == "__main__":
    logger.info("Starting model download...")
    success = download_model()
    if success:
        logger.info("Model download completed successfully!")
        sys.exit(0)
    else:
        logger.error("Model download failed.")
        sys.exit(1)
