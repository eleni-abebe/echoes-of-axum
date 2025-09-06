"""
Pytest configuration and fixtures for the test suite.
"""

import os
import shutil
import tempfile
from pathlib import Path

import pytest
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

# Set up test directories
TEST_DATA_DIR = Path(__file__).parent / "test_data"
TEST_MODEL_DIR = Path("test_models")

# Create test directories if they don't exist
TEST_DATA_DIR.mkdir(exist_ok=True)
TEST_MODEL_DIR.mkdir(exist_ok=True)

# Sample test data
SAMPLE_TEXT = "ይህ ፅሁፍ ያልተሟላ ነው። [MASK] አሁን ይህን ፅሁፍ እናስተካክላለን።"
SAMPLE_CORPUS = [
    {"id": "doc1", "text": "የኢትዮጵያ ታሪክ በጣም ረጅም ነው።"},
    {"id": "doc2", "text": "ግዕዝ ቋንቋ ጥንታዊ ነው።"},
    {"id": "doc3", "text": "የግዕዝ አባጅ ስርዓት ልዩ ነው።"},
]

# Save sample corpus to file
with open(TEST_DATA_DIR / "sample_corpus.jsonl", "w", encoding="utf-8") as f:
    for item in SAMPLE_CORPUS:
        f.write(json.dumps(item, ensure_ascii=False) + "\n")

# Pytest fixtures
@pytest.fixture(scope="session")
def device():
    """Get the device to run tests on (CUDA if available, else CPU)."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")

@pytest.fixture(scope="session")
def test_data_dir():
    """Get the path to the test data directory."""
    return TEST_DATA_DIR

@pytest.fixture(scope="session")
def test_model_dir():
    """Get the path to the test model directory."""
    return TEST_MODEL_DIR

@pytest.fixture(scope="session")
def sample_text():
    """Get a sample Ge'ez text with a mask."""
    return SAMPLE_TEXT

@pytest.fixture(scope="session")
def sample_corpus():
    """Get a sample corpus for testing."""
    return SAMPLE_CORPUS

@pytest.fixture(scope="session")
def temp_dir():
    """Create and return a temporary directory that will be cleaned up after tests."""
    temp_dir = tempfile.mkdtemp()
    yield Path(temp_dir)
    shutil.rmtree(temp_dir, ignore_errors=True)

@pytest.fixture(scope="session")
def small_model(device):
    """Load a small model for testing."""
    model_name = "google/byt5-small"
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name).to(device)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    return model, tokenizer
