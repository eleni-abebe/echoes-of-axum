"""
Ge'ez Manuscript Text Restoration Application

This package provides a comprehensive solution for restoring and processing Ge'ez manuscript text
using state-of-the-art natural language processing techniques. The application includes modules for
text restoration, translation, and a user-friendly web interface.

Modules:
    - restore: Core functionality for text restoration using trained models
    - retriever: Document retrieval system for finding similar text passages
    - translate: Translation services for Ge'ez text
    - translation_service: Backend service for handling translation requests
    - ui_streamlit: Streamlit-based web interface for the application

Example Usage:
    >>> from app.restore import GeEzRestorer
    >>> restorer = GeEzRestorer(model_path='models/geez_restoration')
    >>> restored_text = restorer.restore("ይህ ፅሁፍ ያልተሟላ ነው።")
    >>> print(restored_text)

Version:
    0.1.0
"""

from .restore import GeEzRestorer
from .retriever import DocumentRetriever
from .translate import GeEzTranslator
from .ui_streamlit import run_streamlit_app

__version__ = "0.1.0"

__all__ = [
    'GeEzRestorer',
    'DocumentRetriever',
    'GeEzTranslator',
    'run_streamlit_app',
    '__version__',
]
