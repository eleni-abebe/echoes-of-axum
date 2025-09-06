#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Ge'ez Manuscript Text Restoration Module

This module provides a comprehensive solution for restoring missing or damaged text in Ge'ez manuscripts
using sequence-to-sequence models. It includes functionality for:
- Loading and managing pre-trained restoration models
- Processing text with missing or damaged spans
- Restoring text using context-aware predictions
- Handling various input/output formats
- Providing confidence scores for restorations

Key Features:
- Support for multiple model architectures (T5, mT5, ByT5)
- Batch processing for improved performance
- Configurable restoration parameters
- Fallback mechanisms for handling edge cases
- Comprehensive logging and error handling

Example Usage:
    >>> from app.restore import GeEzTextRestorer
    >>> 
    >>> # Initialize the restorer with a pre-trained model
    >>> restorer = GeEzTextRestorer(model_path='models/geez_restoration')
    >>> 
    >>> # Restore text with missing spans
    >>> result = restorer.restore("ይህ ፅሁፍ ያልተሟላ ነው። [MASK] አሁን ይህን ፅሁፍ እናስተካክላለን።")
    >>> print(f"Restored text: {result['restored_text']}")
    >>> print(f"Confidence: {result['confidence']:.2f}")

For command-line usage, run:
    $ python -m app.restore --help
"""

import json
import logging
import os
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union, Any

import numpy as np
import torch
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    AutoConfig,
    T5ForConditionalGeneration
)
from tqdm import tqdm

# Set up logging
logging.basicConfig(
    format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)


class GeEzTextRestorer:
    """
    A class for restoring missing or damaged text in Ge'ez manuscripts.
    
    This class provides methods to load a pre-trained model and use it to restore
    text with missing or damaged spans. It handles the entire pipeline from
    preprocessing to post-processing of the restored text.
    
    Attributes:
        model: The loaded sequence-to-sequence model
        tokenizer: The tokenizer for the model
        device: The device (CPU/GPU) used for inference
        use_fallback: Whether to use fallback strategies when restoration fails
        default_model_path: Default path to the pre-trained model
    """
    
    def __init__(
        self,
        model_path: Optional[str] = None,
        device: Optional[str] = None,
        use_fallback: bool = True,
        **kwargs
    ):
        """
        Initialize the GeEzTextRestorer with a pre-trained model.
        
        Args:
            model_path: Path to the directory containing the pre-trained model and tokenizer.
                       If None, uses the default model path.
            device: The device to run the model on ('cuda', 'mps', or 'cpu').
                   If None, automatically selects the best available device.
            use_fallback: Whether to use fallback strategies when restoration fails.
            **kwargs: Additional keyword arguments for model loading.
                     
        Raises:
            FileNotFoundError: If the model files are not found.
            RuntimeError: If there's an error loading the model or tokenizer.
        """
        
        Args:
            model_path: Path to the fine-tuned model directory
            device: Device to run the model on ('cuda' or 'cpu')
            use_fallback: Whether to use fallback restoration if model loading fails
            **kwargs: Additional arguments for model loading
        """
        self.model_path = model_path
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = None
        self.tokenizer = None
        self.use_fallback = use_fallback
        
        if model_path:
            self._initialize_model()
        elif not use_fallback:
            raise ValueError("model_path must be provided when use_fallback is False")

    def _initialize_model(self):
        """Initialize the model and tokenizer."""
        try:
            logger.info(f"Loading model from {self.model_path}")
            
            # Check if model path exists
            if not os.path.exists(self.model_path):
                raise FileNotFoundError(
                    f"Model directory not found at {self.model_path}"
                )
            
            # Check for safetensors model file
            use_safetensors = os.path.exists(
                os.path.join(self.model_path, 'model.safetensors')
            )
            
            # Load tokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_path,
                local_files_only=True
            )
            
            # Load model with appropriate parameters
            model_kwargs = {
                'local_files_only': True,
                'device_map': 'auto',  # This will automatically use GPU if available
                'trust_remote_code': True
            }
            
            try:
                # First try loading with AutoModelForSeq2SeqLM
                self.model = AutoModelForSeq2SeqLM.from_pretrained(
                    self.model_path,
                    **model_kwargs
                )
                logger.info("Model loaded successfully with AutoModelForSeq2SeqLM")
            except Exception as e:
                logger.warning(f"Failed to load with AutoModelForSeq2SeqLM: {str(e)}")
                logger.info("Trying alternative loading method...")
                
                # Fallback to loading config and model separately
                config = AutoConfig.from_pretrained(self.model_path)
                
                if use_safetensors:
                    # Load model with config and empty weights
                    self.model = T5ForConditionalGeneration(config)
                    
                    # Load weights from safetensors
                    from safetensors.torch import load_file
                    model_file = os.path.join(self.model_path, 'model.safetensors')
                    state_dict = load_file(model_file, device='cpu')
                    
                    # Load state dict
                    self.model.load_state_dict(state_dict, strict=True)
                    self.model = self.model.to(self.device)
                else:
                    # Fallback to standard PyTorch model loading
                    self.model = T5ForConditionalGeneration.from_pretrained(
                        self.model_path,
                        config=config
                    ).to(self.device)
                
                logger.info("Model loaded successfully with fallback method")
            
            # Set model to evaluation mode
            self.model.eval()
            logger.info(f"Model loaded successfully on device: {self.device}")
            
        except Exception as e:
            logger.error(f"Error loading model: {str(e)}", exc_info=True)
            self.model = None
            self.tokenizer = None
            if not self.use_fallback:
                raise RuntimeError(
                    "Failed to load the model and fallback is disabled. "
                    f"Error: {str(e)}"
                )
            logger.warning(
                "Falling back to basic restoration. "
                "Model-based restoration will not be available."
            )

    def preprocess_input(self, text: str) -> str:
        """
        Preprocess input text before feeding it to the model.
        
        Args:
            text: Input text with placeholders for missing spans
            
        Returns:
            Preprocessed text
        """
        # Standardize placeholder format: <MISSING-0>, <MISSING-1>, etc.
        text = re.sub(r'<MISSING[^>]*>', lambda m: f"<extra_id_{m.group(0).split('-')[-1].strip('>')}>", text)
        return text.strip()

    def postprocess_output(self, text: str) -> str:
        """
        Postprocess model output to replace sentinel tokens with readable placeholders.
        
        Args:
            text: Model output text
            
        Returns:
            Postprocessed text with readable placeholders
        """
        # Replace sentinel tokens with readable placeholders
        text = re.sub(r'<extra_id_(\d+)>', lambda m: f"<MISSING-{m.group(1)}>", text)
        return text.strip()

    def extract_spans(self, text: str) -> List[Dict[str, Any]]:
        """
        Extract missing spans from the input text.
        
        Args:
            text: Input text with placeholders
            
        Returns:
            List of dictionaries containing span information
        """
        # Find all placeholders in the format <MISSING-N>
        placeholders = list(re.finditer(r'<MISSING-(\d+)>', text))
        spans = []
        
        for i, match in enumerate(placeholders):
            span_id = int(match.group(1))
            start = match.start()
            end = match.end()
            
            # Calculate context window (characters before and after the placeholder)
            context_window = 50  # characters
            context_start = max(0, start - context_window)
            context_end = min(len(text), end + context_window)
            context = text[context_start:context_end]
            
            spans.append({
                'id': span_id,
                'start': start,
                'end': end,
                'placeholder': match.group(0),
                'context': context,
                'context_start': context_start,
                'context_end': context_end,
            })
        
        return spans

    def generate_restorations(self, 
                            text: str,
                            temperature: float = 0.7,
                            top_k: int = 50,
                            top_p: float = 0.95) -> List[Dict[str, Any]]:
        """
        Generate restorations for missing spans in the input text.
        
        Args:
            text: Input text with placeholders for missing spans
            temperature: Sampling temperature (higher = more random)
            top_k: Top-k sampling parameter
            top_p: Nucleus sampling parameter
            
        Returns:
            List of restoration candidates with scores and other metadata
        """
        # Preprocess input and extract spans
        processed_text = self.preprocess_input(text)
        spans = self.extract_spans(text)
        
        if not spans:
            logger.warning("No missing spans found in the input text")
            return []
        
        # Prepare input for the model
        inputs = self.tokenizer(
            processed_text,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512
        ).to(self.device)
        
        # Generate restorations
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_length=512,
                num_beams=5,
                num_return_sequences=3,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                do_sample=True,
                output_scores=True,
                return_dict_in_generate=True,
            )
        
        # Decode the generated sequences
        generated_sequences = self.tokenizer.batch_decode(
            outputs.sequences, 
            skip_special_tokens=False,
            clean_up_tokenization_spaces=True
        )
        
        # Process the outputs
        results = []
        for i in range(3):
            seq = generated_sequences[i]
            
            # Postprocess the output
            restored_text = self.postprocess_output(seq)
            
            # Calculate confidence score (average token probability)
            if hasattr(outputs, 'scores'):
                # Get the logits for the generated tokens
                logits = torch.stack([scores[i] for scores in outputs.scores], dim=1)
                # Convert logits to probabilities
                probs = torch.softmax(logits, dim=-1)
                # Get the probability of the generated tokens
                token_probs = torch.gather(probs, 2, outputs.sequences[i, 1:].unsqueeze(-1)).squeeze(-1)
                # Calculate average log probability (avoiding log(0))
                avg_log_prob = (token_probs + 1e-10).log().mean().item()
                # Convert to confidence score (0-1)
                confidence = min(1.0, max(0.0, 1.0 + avg_log_prob / 20.0))  # Scale to reasonable range
            else:
                confidence = 0.5  # Default confidence if scores not available
            
            results.append({
                'text': restored_text,
                'confidence': confidence,
                'sequence_id': i,
            })
        
        return results
    
    def restore_text(
        self,
        text: str,
        max_length: int = 512,
        num_beams: int = 5,
        num_return_sequences: int = 1,
        temperature: float = 1.0,
        top_k: int = 50,
        top_p: float = 1.0,
        **generation_kwargs
    ) -> Union[str, List[Dict[str, Any]]]:
        """
        Restore missing or damaged text using the model.

        Args:
            text: Input text with missing or damaged spans
            max_length: Maximum length of the generated sequence
            num_beams: Number of beams for beam search
            num_return_sequences: Number of sequences to generate
            temperature: Value to control randomness in generation
            top_k: Number of highest probability vocabulary tokens to keep for top-k filtering
            top_p: If set to float < 1, only the smallest set of most probable tokens
                  with probabilities that add up to top_p or higher are kept for generation
            **generation_kwargs: Additional arguments for model generation

        Returns:
            If num_return_sequences == 1: A single restored string
            If num_return_sequences > 1: A list of dictionaries containing:
                - 'text': The restored text
                - 'score': The score of the generated sequence
        """
        try:
            # If model or tokenizer is not loaded, use fallback
            if self.model is None or self.tokenizer is None:
                if num_return_sequences == 1:
                    return self._fallback_restore(text)
                return [{'text': self._fallback_restore(text), 'score': 0.0}]
            
            # Preprocess input
            processed_text = self.preprocess_input(text)
            
            # Tokenize input
            inputs = self.tokenizer(
                processed_text,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_length
            ).to(self.device)
            
            # Prepare generation parameters
            gen_kwargs = {
                'max_length': max_length,
                'num_beams': num_beams,
                'num_return_sequences': num_return_sequences,
                'temperature': temperature,
                'top_k': top_k,
                'top_p': top_p,
                'return_dict_in_generate': True,
                'output_scores': True,
                **generation_kwargs
            }
            
            # Generate output
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    **gen_kwargs
                )
            
            # Process outputs
            if num_return_sequences == 1:
                # Single sequence
                restored_text = self.tokenizer.decode(
                    outputs.sequences[0],
                    skip_special_tokens=True
                )
                return self.postprocess_output(restored_text)
            else:
                # Multiple sequences with scores
                results = []
                for i in range(num_return_sequences):
                    try:
                        seq = outputs.sequences[i]
                        score = outputs.sequences_scores[i].item() if hasattr(outputs, 'sequences_scores') else 0.0
                        decoded = self.tokenizer.decode(seq, skip_special_tokens=True)
                        results.append({
                            'text': self.postprocess_output(decoded),
                            'score': score
                        })
                    except Exception as e:
                        logger.warning(f"Error processing sequence {i}: {str(e)}")
                        continue
                
                # Sort by score in descending order
                results.sort(key=lambda x: x['score'], reverse=True)
                return results
                
        except Exception as e:
            logger.error(f"Error during text restoration: {str(e)}", exc_info=True)
            if not self.use_fallback:
                raise RuntimeError(
                    "Text restoration failed and fallback is disabled. "
                    f"Error: {str(e)}"
                )
            logger.warning("Falling back to basic restoration due to error")
            if num_return_sequences == 1:
                return self._fallback_restore(text)
            return [{'text': self._fallback_restore(text), 'score': 0.0}]
    
    def _fallback_restore(self, text: str) -> str:
        """
        Basic fallback restoration when model is not available.
        
        Args:
            text: Input text to process
            
        Returns:
            Processed text with basic restoration
        """
        try:
            # Simple fallback that just cleans up the text
            # You can implement more sophisticated fallback logic here
            return text.replace('<MISSING>', '[UNK]').strip()
        except Exception as e:
            logger.error(f"Error in fallback restoration: {str(e)}")
            return text.strip() if text else ""

def load_restorer(model_path: Optional[str] = None, **kwargs) -> 'GeEzTextRestorer':
    """
    Load a text restorer from a saved model.
    
    Args:
        model_path: Path to the fine-tuned model. If None, will use default path.
        **kwargs: Additional arguments for GeEzTextRestorer
        
    Returns:
        GeEzTextRestorer instance
        
    Raises:
        RuntimeError: If model loading fails
    """
    import os
    from pathlib import Path
    
    # If no model path provided, use default location
    if model_path is None:
        model_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            'models',
            'geez_t5'
        )
    
    model_dir = Path(model_path)
    
    # Check if model directory exists
    if not model_dir.exists():
        raise FileNotFoundError(
            f"Model directory not found at {model_path}. "
            "Please ensure the model is downloaded and the path is correct."
        )
    
    # Check for required model files
    required_files = ['config.json', 'tokenizer.json']
    model_files = ['model.safetensors', 'pytorch_model.bin']
    
    # Check for at least one model file
    model_file = next((f for f in model_files if (model_dir / f).exists()), None)
    if not model_file:
        raise FileNotFoundError(
            f"Could not find model weights file. Expected one of: {', '.join(model_files)}")
    
    # Add the found model file to required files
    required_files.append(model_file)
    
    # Check for other required files
    missing_files = [f for f in required_files if not (model_dir / f).exists()]
    
    if missing_files:
        raise FileNotFoundError(
            f"Model is missing required files: {', '.join(missing_files)}. "
            f"Please ensure all model files are present in: {model_dir}"
        )
    
    try:
        logger.info(f"Loading model from {model_path}")
        restorer = GeEzTextRestorer(model_path=str(model_dir), **kwargs)
        
        # Verify model and tokenizer are properly loaded
        if restorer.model is None or restorer.tokenizer is None:
            raise RuntimeError("Failed to initialize model or tokenizer")
            
        logger.info("Model loaded successfully")
        return restorer
        
    except Exception as e:
        logger.error(f"Failed to load model from {model_path}: {str(e)}")
        logger.error("Please check that:")
        logger.error("1. The model files are not corrupted")
        logger.error("2. You have the required dependencies installed")
        logger.error("3. The model is compatible with the current version of transformers")
        logger.error(f"4. The model directory contains all required files: {', '.join(required_files)}")
        raise RuntimeError(
            f"Failed to load the model from {model_path}. "
            f"Error: {str(e)}"
        )


def main():
    """
    Command-line interface for the text restorer.
    
    Example usage:
        python -m app.restore --text "This is a test with [MASK] missing text"
        python -m app.restore --input-file input.txt --output-file output.json
    """
    import argparse
    import json
    import sys
    from pathlib import Path
    
    # Set up argument parser
    parser = argparse.ArgumentParser(description="Restore missing or damaged text in Ge'ez manuscripts.")
    
    # Input options
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument(
        '--text',
        type=str,
        help="Text to restore (with [MASK] for missing parts)"
    )
    input_group.add_argument(
        '--input-file',
        type=str,
        help="Path to input file containing text to restore"
    )
    
    # Output options
    parser.add_argument(
        '--output-file',
        type=str,
        help="Path to save the output (JSON format)",
        default=None
    )
    
    # Model options
    parser.add_argument(
        '--model-path',
        type=str,
        help="Path to the fine-tuned model",
        default=None
    )
    parser.add_argument(
        '--device',
        type=str,
        choices=['cpu', 'cuda', 'mps'],
        help="Device to run the model on",
        default=None
    )
    
    # Generation parameters
    parser.add_argument(
        '--num-return-sequences',
        type=int,
        default=3,
        help="Number of alternative sequences to generate"
    )
    parser.add_argument(
        '--num-beams',
        type=int,
        default=5,
        help="Number of beams for beam search"
    )
    parser.add_argument(
        '--max-length',
        type=int,
        default=512,
        help="Maximum length of generated sequences"
    )
    
    # Parse arguments
    args = parser.parse_args()
    
    # Set up logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler(sys.stdout)
        ]
    )
    
    try:
        # Load the text restorer
        restorer = load_restorer(
            model_path=args.model_path,
            device=args.device,
            num_beams=args.num_beams,
            max_length=args.max_length,
            num_return_sequences=args.num_return_sequences
        )
        
        # Process input text or file
        if args.text:
            input_text = args.text
        else:
            with open(args.input_file, 'r', encoding='utf-8') as f:
                input_text = f.read()
        
        if not input_text.strip():
            raise ValueError("Input text is empty")
        
        # Restore the text
        result = restorer.restore_text(
            input_text,
            num_return_sequences=args.num_return_sequences,
            num_beams=args.num_beams,
            max_length=args.max_length
        )
        
        # Prepare output
        output = {
            'input': input_text,
            'restored': result if isinstance(result, str) else result[0]['text'],
            'confidence': 0.0 if isinstance(result, str) else result[0]['score'],
            'alternatives': [
                {'text': alt['text'], 'score': alt['score']}
                for alt in result[1:]
            ] if not isinstance(result, str) else []
        }
        
        # Output the result
        if args.output_file:
            with open(args.output_file, 'w', encoding='utf-8') as f:
                json.dump(output, f, ensure_ascii=False, indent=2)
            print(f"Results saved to {args.output_file}")
        else:
            print("\n=== Restoration Results ===")
            print(f"Input:    {output['input']}")
            print(f"Restored: {output['restored']}")
            print(f"Confidence: {output['confidence']:.2f}")
            
            if output['alternatives']:
                print("\nAlternatives:")
                for i, alt in enumerate(output['alternatives'], 1):
                    print(f"  {i}. {alt['text']} (score: {alt['score']:.4f})")
        
        return 0
        
    except Exception as e:
        logger.error(f"Error: {str(e)}", exc_info=True)
        print(f"Error: {str(e)}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
