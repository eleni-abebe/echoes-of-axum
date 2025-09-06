#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Translation Service for Ge'ez Manuscripts

This module provides translation services using pre-trained Helsinki-NLP models.
Supported translation directions:
- Ge'ez (gez) ↔ English (en)
- Amharic (am) ↔ English (en)
- Ge'ez (gez) ↔ Amharic (am) - via English as pivot
"""

import logging
import os
from typing import Dict, List, Optional, Tuple
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, pipeline

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class TranslationService:
    """Translation service for Ge'ez manuscripts."""
    
    # Supported language codes and their display names
    SUPPORTED_LANGUAGES = {
        'gez': 'Geʽez',
        'en': 'English'
    }
    
    # Model mapping for Ge'ez to English translation
    MODEL_MAP = {
        # Using the multilingual model that includes Ge'ez
        ('gez', 'en'): 'Helsinki-NLP/opus-mt-mul-en'
    }
    
    # Pivot language for indirect translations
    PIVOT_LANGUAGE = 'en'
    
    def __init__(self, device: Optional[str] = None):
        """Initialize the translation service.
        
        Args:
            device: Device to run the models on ('cuda', 'mps', 'cpu').
                   If None, will use GPU if available, otherwise CPU.
        """
        self.device = device or ('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
        self.models = {}
        self.tokenizers = {}
        self.pipelines = {}
        
        # Initialize models dictionary to store loaded models
        self._models = {}
        self._tokenizers = {}
        
        logger.info(f"Initialized TranslationService on device: {self.device}")
    
    def _get_model(self, source_lang: str, target_lang: str):
        """Load or get a pre-trained model for the specified language pair."""
        if (source_lang, target_lang) in self.pipelines:
            return self.pipelines[(source_lang, target_lang)]
        
        # Check if we need to use a pivot language
        if (source_lang, target_lang) not in self.MODEL_MAP:
            # Try to find a path through English
            if (source_lang, 'en') in self.MODEL_MAP and ('en', target_lang) in self.MODEL_MAP:
                # We'll use English as a pivot
                return None
            else:
                raise ValueError(f"Unsupported translation direction: {source_lang} -> {target_lang}")
        
        model_name = self.MODEL_MAP[(source_lang, target_lang)]
        logger.info(f"Loading translation model: {model_name}")
        
        try:
            # Use pipeline for simpler interface
            pipe = pipeline(
                'translation',
                model=model_name,
                device=0 if self.device == 'cuda' else -1,
                src_lang=source_lang,
                tgt_lang=target_lang
            )
            
            self.pipelines[(source_lang, target_lang)] = pipe
            return pipe
            
        except Exception as e:
            logger.error(f"Failed to load model {model_name}: {str(e)}")
            raise
    
    def translate(self, text: str, source_lang: str = None, target_lang: str = None, **generation_kwargs) -> Dict[str, any]:
        """
        Translate text from source_lang to target_lang.
        
        Args:
            text: The text to translate
            source_lang: Source language code (gez, am, en). If None, will auto-detect.
            target_lang: Target language code (gez, am, en). Defaults to English if not specified.
            **generation_kwargs: Additional arguments for text generation
            
        Returns:
            Dictionary containing:
            - translated_text: The translated text
            - source_lang: Detected source language
            - target_lang: Target language
            - confidence: Confidence score (0-1)
        """
        # Normalize language codes
        if source_lang:
            source_lang = source_lang.lower()
        if target_lang:
            target_lang = target_lang.lower()
        
        # Check if languages are supported
        if source_lang and source_lang not in self.SUPPORTED_LANGUAGES:
            raise ValueError(f"Unsupported source language: {source_lang}")
        if target_lang and target_lang not in self.SUPPORTED_LANGUAGES:
            raise ValueError(f"Unsupported target language: {target_lang}")
        
        # If source and target are the same, return the text as is
        if source_lang == target_lang:
            return {
                'translated_text': text,
                'source_lang': source_lang,
                'target_lang': target_lang,
                'confidence': 1.0
            }
        
        try:
            # Try direct translation first
            if (source_lang, target_lang) in self.MODEL_MAP:
                try:
                    # Get the appropriate model(s)
                    model, tokenizer = self._get_model(source_lang, target_lang)
                    
                    inputs = tokenizer(text, return_tensors="pt").to(self.device)
                    outputs = model.generate(**inputs, **generation_kwargs)
                    translated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
                    
                    return {
                        'translated_text': translated_text,
                        'source_lang': source_lang,
                        'target_lang': target_lang,
                        'confidence': 0.9  # Placeholder confidence
                    }
                except Exception as e:
                    logger.error(f"Direct translation failed: {str(e)}")
                    # Fall through to pivot translation
            
            # Only Ge'ez to English is supported directly
            raise ValueError(f"Translation from {source_lang} to {target_lang} is not supported. Only Ge'ez to English translation is available.")
            
        except Exception as e:
            logger.error(f"Translation error: {str(e)}")
            if "CUDA out of memory" in str(e):
                raise RuntimeError(
                    "The translation model requires more GPU memory than is available. "
                    "Please try with a shorter text or restart the application with a smaller model."
                ) from e
            elif "Connection error" in str(e) or "timeout" in str(e).lower():
                raise RuntimeError(
                    "Could not connect to download the translation model. "
                    "Please check your internet connection and try again."
                ) from e
            else:
                raise RuntimeError(
                    f"Failed to perform translation: {str(e)}\n\n"
                    "The application will try to automatically download the required models. "
                    "Please make sure you have a stable internet connection."
                ) from e
    
    def get_supported_languages(self) -> Dict[str, str]:
        """Get a dictionary of supported language codes and their names."""
        return self.SUPPORTED_LANGUAGES.copy()
    
    def _get_model(self, source_lang: str, target_lang: str) -> tuple:
        """
        Get or load the model for the specified language pair.
        
        Args:
            source_lang: Source language code
            target_lang: Target language code
            
        Returns:
            Tuple of (model, tokenizer)
        """
        model_key = f"{source_lang}-{target_lang}"
        
        if model_key not in self._models:
            try:
                # Try to load the model directly
                model_name = self.MODEL_MAP.get((source_lang, target_lang))
                if not model_name:
                    raise ValueError(f"No model available for {source_lang} to {target_lang}")
                
                # Try to load from local cache first
                cache_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'models', model_name.split('/')[-1])
                
                logger.info(f"Loading model: {model_name}")
                
                # Try to load from local cache first
                try:
                    if os.path.exists(cache_dir):
                        logger.info(f"Loading from cache: {cache_dir}")
                        tokenizer = AutoTokenizer.from_pretrained(cache_dir)
                        model = AutoModelForSeq2SeqLM.from_pretrained(cache_dir).to(self.device)
                    else:
                        # If not in cache, download with increased timeout
                        logger.info(f"Downloading model: {model_name}")
                        tokenizer = AutoTokenizer.from_pretrained(
                            model_name,
                            cache_dir=cache_dir,
                            local_files_only=False
                        )
                        model = AutoModelForSeq2SeqLM.from_pretrained(
                            model_name,
                            cache_dir=cache_dir,
                            local_files_only=False
                        ).to(self.device)
                        
                        # Save the model locally for future use
                        tokenizer.save_pretrained(cache_dir)
                        model.save_pretrained(cache_dir)
                        logger.info(f"Model saved to cache: {cache_dir}")
                
                except Exception as e:
                    logger.error(f"Error loading model from cache: {str(e)}")
                    # Fall back to direct download if cache fails
                    logger.info("Falling back to direct download")
                    tokenizer = AutoTokenizer.from_pretrained(model_name)
                    model = AutoModelForSeq2SeqLM.from_pretrained(model_name).to(self.device)
                
                self._models[model_key] = model
                self._tokenizers[model_key] = tokenizer
                
            except Exception as e:
                logger.error(f"Error loading model {model_name}: {str(e)}")
                raise RuntimeError(
                    f"Failed to load translation model. Error: {str(e)}\n\n"
                    "Please check your internet connection and try again."
                ) from e
        
        return self._models[model_key], self._tokenizers[model_key]
        
    def _split_into_sentences(self, text: str) -> List[str]:
        """
        Split text into sentences for better translation quality.
        This is a simple implementation that can be improved with NLTK or similar.
        """
        if not text:
            return []
            
        # Simple sentence splitting on punctuation
        sentences = []
        current = []
        
        for char in text:
            current.append(char)
            if char in '.!?\n':
                sentences.append(''.join(current).strip())
                current = []
        
        # Add any remaining text
        if current:
            sentences.append(''.join(current).strip())
            
        return [s for s in sentences if s]
    
    def _calculate_confidence(self, source_text: str, translated_text: str, 
                            source_lang: str, target_lang: str) -> float:
        """
        Calculate a confidence score for the translation.
        """
        if not source_text or not translated_text:
            return 0.0
            
        # Base confidence
        confidence = 0.7
        
        # Adjust based on input length (longer texts are more reliable)
        length_factor = min(1.0, len(source_text) / 50)  # 0-1 based on length up to 50 chars
        confidence += 0.2 * length_factor
        
        # Adjust based on language pair
        if source_lang == 'gez' or target_lang == 'gez':
            confidence *= 0.9  # Slightly lower confidence for Ge'ez
        
        # Ensure confidence is within bounds
        return max(0.1, min(0.99, confidence))
    
    def detect_language(self, text: str) -> Tuple[str, float]:
        """
        Detect the language of the given text.
        
        Args:
            text: The text to analyze
            
        Returns:
            Tuple of (language_code, confidence)
        """
        if not text or not text.strip():
            return 'gez', 0.0  # Default to Ge'ez for empty text
            
        text = text.strip()
        total = len(text)
        
        if total == 0:
            return 'gez', 0.0  # Default to Ge'ez for empty text
            
        # Count characters from different scripts
        ethiopic_chars = sum(1 for c in text if '\u1200' <= c <= '\u137F')
        latin_chars = sum(1 for c in text if 'a' <= c.lower() <= 'z')
        
        # Calculate ratios
        ethiopic_ratio = ethiopic_chars / total if total > 0 else 0
        latin_ratio = latin_chars / total if total > 0 else 0
        
        # If we have Ethiopic characters
        if ethiopic_ratio > 0.1:
            # For now, we'll assume it's Ge'ez if it has Ethiopic characters
            # This is a simplification and should be improved for production
            return 'gez', max(0.8, min(0.98, ethiopic_ratio * 1.5))
        
        # If mostly Latin characters, probably English
        if latin_ratio > 0.7:
            return 'en', max(0.8, min(0.98, latin_ratio))
            
        # Default to Ge'ez with low confidence
        return 'gez', 0.3

# Singleton instance
_translation_service = None

def get_translation_service() -> 'TranslationService':
    """Get the singleton instance of the translation service."""
    global _translation_service
    if _translation_service is None:
        _translation_service = TranslationService()
    return _translation_service
