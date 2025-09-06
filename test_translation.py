#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Test script for Ge'ez translation model.
"""

import os
import sys
import io
import locale
from pathlib import Path

# Set console encoding to UTF-8
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

# Set locale to handle Unicode properly
try:
    locale.setlocale(locale.LC_ALL, 'en_US.UTF-8')
except locale.Error:
    try:
        locale.setlocale(locale.LC_ALL, 'C.UTF-8')
    except locale.Error:
        pass

# Add the parent directory to the path so we can import our modules
sys.path.append(str(Path(__file__).parent))

from app.translate import GeEzTranslator

# Test text
TEST_TEXT = "በቀዳሚ ፡ ገብረ ፡ እግዚአብሔር ፡ ሰማየ ፡ ወምድረ"
MODEL_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), 'models', 'geez_mt5_fixed'))

def test_translation():
    print("Testing translation...")
    print(f"Model path: {MODEL_PATH}")
    print("-" * 50)
    
    # Initialize translator
    translator = GeEzTranslator(
        model_path=MODEL_PATH,
        num_beams=5,
        max_length=512
    )
    
    try:
        # Test Ge'ez to Amharic
        print("Testing Ge'ez to Amharic:")
        print(f"Input: {TEST_TEXT}")
        
        # Print tokenized input
        print("\nTokenized input:")
        tokens = translator.tokenizer.tokenize(TEST_TEXT)
        print(f"Tokens: {tokens}")
        print(f"Token IDs: {translator.tokenizer.convert_tokens_to_ids(tokens)}")
        
        # Print model's language codes
        print("\nModel's language codes:")
        print(f"Source lang: {translator._normalize_lang_code('gez')}")
        print(f"Target lang: {translator._normalize_lang_code('amh')}")
        
        # Test translation
        result = translator.translate(
            text=TEST_TEXT,
            source_lang='gez',
            target_lang='amh'
        )
        
        print("\nTranslation results:")
        print(f"Translated: {result['translated_text']}")
        print(f"Confidence: {result['confidence']:.2f}")
        
    except Exception as e:
        print(f"\nError during translation: {str(e)}")
        import traceback
        traceback.print_exc()
    print("-" * 50)
    
    # Print model info
    print("\nModel information:")
    print(f"Model name: {translator.model.config._name_or_path}")
    print(f"Model type: {translator.model.config.model_type}")
    print(f"Vocab size: {translator.model.config.vocab_size}")
    print(f"Max length: {translator.model.config.max_length}")

if __name__ == "__main__":
    test_translation()
