#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Echoes of Axum - Streamlit Demo App

This module provides a Streamlit-based user interface for the Echoes of Axum project,
which focuses on restoring and translating Ge'ez manuscripts.
"""

import os
import sys
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple

import streamlit as st
from streamlit import session_state as state
import torch
from PIL import Image, UnidentifiedImageError

# Add the parent directory to the path so we can import our modules
sys.path.append(str(Path(__file__).parent.parent))

# Import our modules
from app.restore import GeEzTextRestorer, load_restorer
from app.translation_service import get_translation_service
from app.retriever import BM25Retriever, load_retriever

# Set up logging
logging.basicConfig(
    format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)

# Constants
import os

# Get the absolute path to the project root
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))

DEFAULT_MODEL_PATHS = {
    'restorer': os.path.join(PROJECT_ROOT, 'models', 'geez_t5'),
    'translator': os.path.join(PROJECT_ROOT, 'models', 'geez_mt5_fixed'),
    'retriever': os.path.join(PROJECT_ROOT, 'data', 'processed', 'corpus.jsonl'),
}

# Initialize translation service
translation_service = get_translation_service()

# Get supported languages from the translation service
LANGUAGES = translation_service.get_supported_languages()

# Supported language names for display
LANGUAGE_NAMES = {
    'gez': "Ge'ez",
    'am': 'Amharic',
    'en': 'English'
}

# Default language codes
DEFAULT_SOURCE = 'gez'
DEFAULT_TARGET = 'am'

# Page config
st.set_page_config(
    page_title="Echoes of Axum - Ge'ez Manuscript Restoration",
    page_icon="📜",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS
st.markdown("""
    <style>
    .main .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }
    .stButton>button {
        width: 100%;
    }
    .stTextArea textarea {
        min-height: 200px;
    }
    .result-box {
        border: 1px solid #ccc;
        border-radius: 5px;
        padding: 1rem;
        margin-bottom: 1rem;
    }
    .confidence-high {
        color: #28a745;
        font-weight: bold;
    }
    .confidence-medium {
        color: #ffc107;
        font-weight: bold;
    }
    .confidence-low {
        color: #dc3545;
        font-weight: bold;
    }
    </style>
""", unsafe_allow_html=True)


def load_models():
    """Load all required models."""
    if 'models_loaded' in state and state.models_loaded:
        return

    try:
        # Initialize models with error handling
        with st.spinner("Loading models (this may take a few minutes)..."):
            # Load text restorer
            try:
                state.text_restorer = load_restorer(DEFAULT_MODEL_PATHS['restorer'])
                st.session_state['restorer_loaded'] = True
            except Exception as e:
                st.error(f"Failed to load text restoration model: {str(e)}")
                st.warning("Text restoration features will be disabled.")
                st.session_state['restorer_loaded'] = False
            
            # Load translation service
            try:
                state.translation_service = get_translation_service()
                st.session_state['translator_loaded'] = True
            except Exception as e:
                st.error(f"Failed to load translation service: {str(e)}")
                st.warning("Translation features will be disabled.")
                st.session_state['translator_loaded'] = False
            
            # Load retriever
            try:
                if os.path.exists(DEFAULT_MODEL_PATHS['retriever']):
                    state.retriever = load_retriever(DEFAULT_MODEL_PATHS['retriever'])
                    st.session_state['retriever_loaded'] = True
                else:
                    st.warning("Retriever data not found. Search functionality will be limited.")
                    st.session_state['retriever_loaded'] = False
            except Exception as e:
                st.error(f"Failed to load retriever: {str(e)}")
                st.session_state['retriever_loaded'] = False
        
        state.models_loaded = True
        
    except Exception as e:
        st.error(f"Unexpected error while loading models: {str(e)}")
        st.error("Please check the logs for more details and try restarting the application.")
        raise


def get_confidence_color(confidence: float) -> str:
    """Get CSS class for confidence level."""
    if confidence >= 0.7:
        return "confidence-high"
    elif confidence >= 0.4:
        return "confidence-medium"
    else:
        return "confidence-low"


def display_translation_result(result: Dict[str, Any]):
    """Display translation result in a formatted way."""
    if not result or 'translated_text' not in result:
        st.error("No translation result to display.")
        return
    
    with st.container():
        st.markdown("### Translation Results")
        
        col1, col2 = st.columns(2)
        
        with col1:
            source_lang = result.get('source_lang', 'unknown')
            st.markdown(f"**Source Text** ({LANGUAGE_NAMES.get(source_lang, source_lang)})")
            st.text_area("", result.get('source_text', ''), height=200, disabled=True)
        
        with col2:
            confidence = result.get('confidence', 0.0)
            confidence_color = get_confidence_color(confidence)
            target_lang = result.get('target_lang', 'unknown')
            
            st.markdown(f"**Translated Text** ({LANGUAGE_NAMES.get(target_lang, target_lang)})")
            st.text_area(
                "", 
                result['translated_text'], 
                height=200, 
                disabled=True,
                help=f"Confidence: {confidence:.1%}"
            )
            
            st.markdown(
                f"<div style='text-align: right;'>Confidence: "
                f"<span style='color:{confidence_color};'>{confidence:.0%}</span></div>", 
                unsafe_allow_html=True
            )


def display_restoration_result(result: Dict[str, Any]):
    """Display restoration result with improved formatting and placeholder handling."""
    if not result:
        st.warning("No restoration result to display.")
        return
    
    # Get the original text
    original_text = result.get('original_text', '').strip()
    if not original_text:
        st.warning("No text to display.")
        return
    
    # Display original text
    with st.expander("Original Text", expanded=True):
        st.text_area("", 
                    value=original_text, 
                    height=100, 
                    disabled=True, 
                    key="original_text_area")
    
    # Get the restored text
    restored_text = result.get('restored_text', original_text).strip()
    
    # Clean up the restored text
    if restored_text.startswith("Ge'ez:"):
        restored_text = restored_text.replace("Ge'ez:", "").strip()
    
    # Replace any remaining placeholders with Ge'ez placeholders
    import re
    
    # First, find all unique missing placeholders in the text
    missing_placeholders = set(re.findall(r'<MISSING-(\d+)>', restored_text))
    
    # Replace each placeholder with a meaningful Ge'ez placeholder
    for i in sorted([int(x) for x in missing_placeholders], reverse=True):
        placeholder = f'<MISSING-{i}>'
        restored_text = restored_text.replace(placeholder, f'[መሙያ-{i}]')
    
    # Clean up any remaining malformed placeholders
    restored_text = re.sub(r'\[?MISSING[^\]]*\]?', '[መሙያ]', restored_text)
    
    # Display the restored text
    st.subheader("Restored Text")
    st.text_area("", 
                value=restored_text, 
                height=150, 
                disabled=True, 
                key="restored_text_area")
    
    # Show a warning if we're in fallback mode
    if any(x in restored_text for x in ['[መሙያ]', 'MISSING']):
        st.warning("Note: Some text could not be restored. Sections marked with [መሙያ] indicate missing content.")
    
    # Display alternative restorations if available
    candidates = result.get('candidates', [])
    if len(candidates) > 1:  # Only show if we have actual alternatives
        st.subheader("Alternative Restorations")
        for i, candidate in enumerate(candidates[1:4]):  # Show top 3 alternatives (skip first as it's the main result)
            text = candidate.get('text', '')
            # Clean up the candidate text
            if text.startswith("Ge'ez:"):
                text = text.replace("Ge'ez:", "").strip()
            text = re.sub(r'<MISSING-\d+>', '[መሙያ]', text)
            text = re.sub(r'\[?MISSING-\d+\]?', '[መሙያ]', text)
            
            confidence = candidate.get('confidence', 0) * 100
            st.markdown(
                f"{i+1}. **({confidence:.1f}%)** {text}",
                unsafe_allow_html=True
            )
    
    # Show a warning if we're in fallback mode
    if any(x in restored_text for x in ['[መሙያ]', 'MISSING']):
        st.warning("Note: Some text could not be restored. Sections marked with [መሙያ] indicate missing content.")


def display_evidence_results(results: List[Dict[str, Any]]):
    """Display evidence retrieval results."""
    if not results:
        st.warning("No relevant evidence found.")
        return
    
    st.markdown("### Supporting Evidence")
    
    for i, doc in enumerate(results, 1):
        with st.expander(f"Evidence #{i} (Score: {doc['score']:.2f})", expanded=i == 1):
            st.markdown(doc['text'])
            
            # Show source if available
            if 'source' in doc and doc['source']:
                st.caption(f"Source: {doc['source']}")
            
            # Show metadata if available
            if 'metadata' in doc and doc['metadata']:
                with st.expander("Metadata"):
                    st.json(doc['metadata'])


def main():
    """Main function for the Streamlit app."""
    # Initialize session state
    if 'models_loaded' not in state:
        state.models_loaded = False
    if 'model_paths' not in state:
        state.model_paths = DEFAULT_MODEL_PATHS.copy()
    
    # Sidebar with model settings
    with st.sidebar:
        st.title("⚙️ Settings")
        
        st.markdown("### Model Paths")
        state.model_paths['restorer'] = st.text_input(
            "Restoration Model Path",
            value=state.model_paths.get('restorer', DEFAULT_MODEL_PATHS['restorer']),
            help="Path to the fine-tuned ByT5 model for text restoration."
        )
        
        state.model_paths['translator'] = st.text_input(
            "Translation Model Path",
            value=state.model_paths.get('translator', DEFAULT_MODEL_PATHS['translator']),
            help="Path to the fine-tuned mT5 model for translation."
        )
        
        state.model_paths['retriever'] = st.text_input(
            "Corpus Path",
            value=state.model_paths.get('retriever', DEFAULT_MODEL_PATHS['retriever']),
            help="Path to the JSONL corpus file for evidence retrieval."
        )
        
        # Reload models if paths changed
        if st.button("Reload Models"):
            state.models_loaded = False
            state.pop('restorer', None)
            state.pop('retriever', None)
            st.experimental_rerun()
        
        st.markdown("---")
        
        # About section
        st.markdown("### About")
        st.markdown("""
        **Echoes of Axum** is an AI-powered tool for restoring and translating 
        Ge'ez manuscripts. It can help reconstruct missing text and translate 
        between Ge'ez, Amharic, and English.
        
        *Missing text should be marked with `<MISSING-0>`, `<MISSING-1>`, etc.*
        """)
    
    # Main content
    st.title("📜 Echoes of Axum")
    st.markdown("### Ge'ez Manuscript Restoration & Translation")
    
    # Tab interface
    tab1, tab2 = st.tabs(["Restore Text", "Translate Text"])
    
    with tab1:
        st.markdown("""
        Restore missing or damaged text in Ge'ez manuscripts. 
        Mark missing sections with `<MISSING-0>`, `<MISSING-1>`, etc.
        """)
        
        # Text input
        input_text = st.text_area(
            "Enter text with missing spans:",
            height=200,
            placeholder="ይህ የጥንታዊ ጽሑፍ ነው። <MISSING-0> ነው። ይህ የጥንታዊ ጽሑፍ ነው።",
            help="Mark missing sections with <MISSING-0>, <MISSING-1>, etc.",
            key="restore_input"
        )
        
        # Restore button
        if st.button("Restore Text", key="restore_btn"):
            if not input_text.strip():
                st.warning("Please enter some text to restore.")
            else:
                with st.spinner("Restoring missing text..."):
                    try:
                        # Load models
                        load_models()
                        
                        # Check if models loaded successfully
                        if not state.restorer_loaded:
                            st.warning(
                                "⚠️ The restoration model is not available. The restoration feature will be disabled. "
                                "Please check the model path in the sidebar and ensure the model is properly downloaded."
                            )
                        
                        if not state.retriever_loaded:
                            st.warning(
                                "⚠️ The retriever is not available. Evidence retrieval will be disabled. "
                                "Please check the corpus path in the sidebar and ensure the corpus file exists."
                            )
                        
                        if state.restorer_loaded:
                            # Restore text
                            result = state.text_restorer.restore_text(
                                input_text,
                                num_return_sequences=3,
                                num_beams=5,
                                max_length=512,
                                temperature=0.7,
                                top_k=50,
                                top_p=0.95,
                                repetition_penalty=1.2,
                                length_penalty=1.0,
                                no_repeat_ngram_size=3,
                                early_stopping=True
                            )
                            
                            # Display results
                            display_restoration_result(result)
                            
                            # If we have a retriever, get supporting evidence
                            if state.retriever and result.get('restored_text'):
                                with st.spinner("Finding supporting evidence..."):
                                    evidence = state.retriever.retrieve(
                                        result['restored_text'],
                                        top_k=3
                                    )
                                    display_evidence_results(evidence)
                        
                    except Exception as e:
                        st.error(f"An error occurred during text restoration: {str(e)}")
                        logger.exception("Error in text restoration")
    
    with tab2:
        st.markdown("""
        Translate between Ge'ez, Amharic, and English. The source language can be auto-detected.
        """)
        
        # Auto-detect language option
        auto_detect = st.checkbox("Auto-detect source language", value=True, key="auto_detect")
        
        # Language selection
        col1, col2 = st.columns(2)
        
        with col1:
            if auto_detect:
                st.markdown("**Source Language**")
                st.markdown("*Auto-detecting...*")
                source_lang = None
            else:
                source_lang = st.selectbox(
                    "Source Language",
                    options=list(LANGUAGE_NAMES.keys()),
                    format_func=lambda x: LANGUAGE_NAMES[x],
                    index=0,  # Default to Ge'ez
                    key="source_lang"
                )
        
        with col2:
            target_options = list(LANGUAGE_NAMES.keys())
            if not auto_detect and source_lang in target_options:
                target_options.remove(source_lang)
                
            target_lang = st.selectbox(
                "Target Language",
                options=target_options,
                format_func=lambda x: LANGUAGE_NAMES[x],
                index=0 if auto_detect or source_lang != 'am' else 1,  # Default to Amharic if source is Ge'ez
                key="target_lang"
            )
        
        # Text input
        input_text = st.text_area(
            "Enter text to translate:",
            height=200,
            placeholder="Enter text to translate...",
            help="Enter text in the source language to translate to the target language.",
            key="translate_input"
        )
        
        # Advanced options
        with st.expander("Advanced Options"):
            col1, col2 = st.columns(2)
            with col1:
                num_beams = st.slider("Number of beams", 1, 10, 4, 1,
                                    help="Higher values can improve quality but slow down translation.")
            with col2:
                max_length = st.slider("Max length", 50, 1024, 512, 10,
                                     help="Maximum length of the generated translation.")
        
        # Translate button
        if st.button("Translate", key="translate_btn"):
            if not input_text.strip():
                st.warning("Please enter some text to translate.")
            else:
                with st.spinner("Translating..."):
                    try:
                        # Auto-detect language if needed
                        if auto_detect:
                            detected_lang, confidence = state.translation_service.detect_language(input_text)
                            st.info(f"Detected language: {LANGUAGE_NAMES.get(detected_lang, detected_lang)} "
                                  f"(confidence: {confidence:.0%})")
                            source_lang = detected_lang
                        
                        # Translate text using the translation service
                        result = state.translation_service.translate(
                            text=input_text,
                            source_lang=source_lang,
                            target_lang=target_lang
                        )
                        
                        # Display results
                        display_translation_result(result)
                        
                    except Exception as e:
                        st.error(f"An error occurred during translation: {str(e)}")
                        logger.exception("Error in translation")
    
    # Footer
    st.markdown("---")
    st.markdown(
        """
        <div style='text-align: center; color: #666; font-size: 0.9em; margin-top: 2rem;'>
            <p>Echoes of Axum - AI-Powered Ge'ez Manuscript Restoration</p>
            <p> 2023 - KAIST Project</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
