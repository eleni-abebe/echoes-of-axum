# Contributing to Echoes of Axum

Thank you for considering contributing to the Echoes of Axum project! We welcome contributions of all kinds, including bug reports, feature requests, documentation improvements, and code contributions.

## Table of Contents

- [Code of Conduct](#code-of-conduct)
- [Getting Started](#getting-started)
- [Development Workflow](#development-workflow)
- [Code Style](#code-style)
- [Testing](#testing)
- [Documentation](#documentation)
- [Pull Request Process](#pull-request-process)
- [Reporting Issues](#reporting-issues)
- [License](#license)

## Code of Conduct

This project and everyone participating in it is governed by our [Code of Conduct](CODE_OF_CONDUCT.md). By participating, you are expected to uphold this code.

## Getting Started

1. **Fork the repository** on GitHub
2. **Clone your fork**
   ```bash
   git clone https://github.com/yourusername/echoes-of-axum.git
   cd echoes-of-axum
   ```
3. **Set up the development environment**
   ```bash
   # Create and activate a virtual environment
   python -m venv .venv
   source .venv/bin/activate  # On Windows: .venv\Scripts\activate

   # Install development dependencies
   pip install -r requirements-dev.txt
   ```
4. **Set up pre-commit hooks** (optional but recommended)
   ```bash
   pre-commit install
   ```

## Development Workflow

1. **Create a new branch** for your changes
   ```bash
   git checkout -b feature/your-feature-name
   # or
   git checkout -b bugfix/description-of-fix
   ```

2. **Make your changes** following the code style guidelines

3. **Run tests** to ensure nothing is broken
   ```bash
   pytest
   ```

4. **Commit your changes** with a descriptive message
   ```bash
   git add .
   git commit -m "Add feature: brief description of changes"
   ```

5. **Push your changes** to your fork
   ```bash
   git push origin your-branch-name
   ```

6. **Open a Pull Request** from your fork to the main repository

## Code Style

We use the following tools to maintain code quality:

- **Black** for code formatting
- **isort** for import sorting
- **flake8** for linting
- **mypy** for static type checking

### Auto-formatting

Before committing, run:

```bash
black .
isort .
```

Or use the pre-commit hooks which will run these automatically.

### Type Hints

Please add type hints to all new functions and methods. For example:

```python
def process_text(text: str, max_length: int = 512) -> dict[str, float]:
    """Process text and return results.
    
    Args:
        text: The input text to process
        max_length: Maximum length of the processed text
        
    Returns:
        A dictionary containing processing results
    """
    # Function implementation
```

## Testing

We use `pytest` for testing. To run the test suite:

```bash
# Run all tests
pytest

# Run tests with coverage report
pytest --cov=app tests/

# Run a specific test file
pytest tests/test_restore.py

# Run a specific test function
pytest tests/test_restore.py::test_restore_function
```

### Writing Tests

- Test files should be in the `tests/` directory
- Test files should be named `test_*.py` or `*_test.py`
- Test functions should start with `test_`
- Use fixtures for common test setup/teardown

## Documentation

We use Sphinx for documentation. To build the documentation locally:

```bash
cd docs
make html
```

Then open `docs/_build/html/index.html` in your browser.

### Writing Documentation

- Add docstrings to all public functions, classes, and methods
- Use Google-style docstrings
- Document all parameters, return values, and exceptions
- Add examples where helpful

## Pull Request Process

1. Ensure your code passes all tests and linting checks
2. Update the documentation as needed
3. Add or update tests for your changes
4. Ensure your branch is up to date with the latest changes from `main`
5. Open a pull request with a clear description of your changes
6. Reference any related issues in your PR description (e.g., "Fixes #123")

## Reporting Issues

When reporting issues, please include:

- A clear, descriptive title
- Steps to reproduce the issue
- Expected vs. actual behavior
- Any relevant error messages or logs
- Your environment (Python version, OS, etc.)

## License

By contributing to this project, you agree that your contributions will be licensed under the [MIT License](LICENSE).
