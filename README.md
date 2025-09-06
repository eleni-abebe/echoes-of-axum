# Echoes of Axum: AI Reconstruction of Lost Ge'ez Manuscripts

[![Python Version](https://img.shields.io/badge/python-3.8%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)
[![Tests](https://github.com/yourusername/echoes-of-axum/actions/workflows/ci.yml/badge.svg)](https://github.com/yourusername/echoes-of-axum/actions)
[![Documentation Status](https://readthedocs.org/projects/echoes-of-axum/badge/?version=latest)](https://echoes-of-axum.readthedocs.io/en/latest/?badge=latest)

A state-of-the-art deep learning system for restoring missing or damaged text in Ge'ez manuscripts using advanced sequence-to-sequence models. The system provides:

- **AI-Powered Text Restoration**: Reconstruct missing or damaged text with high accuracy
- **Evidence-Based Predictions**: Each restoration comes with supporting evidence from a curated corpus
- **Confidence Scoring**: Understand the reliability of each restoration
- **Multilingual Support**: Native handling of Ge'ez script with translations to Amharic and English
- **Interactive Interface**: User-friendly web interface built with Streamlit

## 🚀 Features

- **Advanced Models**: Utilizes T5, mT5, and ByT5 architectures fine-tuned for Ge'ez text
- **Context-Aware**: Considers surrounding context for more accurate restorations
- **Scalable**: Efficiently processes both individual texts and large document collections
- **Extensible**: Modular design for easy integration of new models and features
- **Reproducible**: Version-controlled training scripts and model configurations

## 📦 Installation

### Prerequisites

- Python 3.8 or higher
- pip (Python package manager)
- Git (for development)

### Quick Start

1. **Clone the repository**:
   ```bash
   git clone https://github.com/yourusername/echoes-of-axum.git
   cd echoes-of-axum
   ```

2. **Set up a virtual environment** (recommended):
   ```bash
   # Create and activate a virtual environment
   python -m venv .venv
   source .venv/bin/activate  # On Windows: .venv\Scripts\activate
   ```

3. **Install dependencies**:
   ```bash
   # Install core dependencies
   pip install -r requirements.txt
   
   # For development (optional)
   pip install -r requirements-dev.txt
   ```

## 🛠 Usage

### Command Line Interface

```bash
# Restore text from a file
python -m app.restore --input-file input.txt --output-file output.json

# Restore text directly from the command line
python -m app.restore --text "ይህ ፅሁፍ ያልተሟላ ነው። [MASK] አሁን ይህን ፅሁፍ እናስተካክላለን።"

# Start the web interface
streamlit run app/ui_streamlit.py
```

### Python API

```python
from app.restore import GeEzTextRestorer

# Initialize the restorer
restorer = GeEzTextRestorer(model_name="geez-restoration-t5-base")

# Restore text with missing or damaged portions
result = restorer.restore("ይህ ፅሁፍ ያልተሟላ ነው። [MASK] አሁን ይህን ፅሁፍ እናስተካክላለን።")

print(f"Restored text: {result['restored_text']}")
print(f"Confidence: {result['confidence']:.2f}")
```

## 🏗 Project Structure

```
echoes-of-axum/
├── app/                    # Application code
│   ├── __init__.py
│   ├── model_manager.py    # Model loading and management
│   ├── restore.py          # Text restoration logic
│   ├── retriever.py        # Document retrieval system
│   ├── translate.py        # Translation utilities
│   └── ui_streamlit.py     # Web interface
├── data/                   # Data storage
│   ├── raw/               # Raw text files
│   ├── clean/             # Processed text files
│   └── corpus.jsonl       # Indexed corpus for retrieval
├── models/                # Model checkpoints (git-ignored)
├── tests/                 # Unit and integration tests
├── training/              # Training scripts and utilities
├── utils/                 # Utility functions
├── .github/               # GitHub Actions workflows
├── docs/                  # Documentation
├── .gitignore
├── LICENSE
├── README.md
├── requirements.txt       # Core dependencies
└── requirements-dev.txt   # Development dependencies
```

## 📚 Documentation

For detailed documentation, including API reference and development guides, please visit our [documentation site](https://echoes-of-axum.readthedocs.io/).

## 🤝 Contributing

Contributions are welcome! Please read our [contributing guidelines](CONTRIBUTING.md) to get started.

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add some amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- The Ge'ez script community for preserving this ancient writing system
- Hugging Face for their Transformers library
- The open-source community for their invaluable contributions

---

<div align="center">
  Made with ❤️ by the Echoes of Axum Team
</div>
   pip install -r requirements.txt
   ```

### Usage

1. Prepare your data:
   - Place Ge'ez text files in `data/raw/`
   - Run the normalization script:
     ```bash
     python utils/normalize.py data/raw/your_file.txt data/clean/your_file.txt
     ```

2. Build the corpus:
   ```bash
   python data/make_corpus_jsonl.py
   ```

3. Start the Streamlit app:
   ```bash
   streamlit run app/ui_streamlit.py
   ```

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- Beta maṣāḥǝft for Ge'ez texts
- STEPBible for Ge'ez scriptures
- Hugging Face for the ByT5 and mT5 models
- Abyssinica SIL for the beautiful Ge'ez font
