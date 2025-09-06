#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Cleanup script to free up disk space by removing unnecessary files.
"""

import os
import shutil
from pathlib import Path
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def cleanup_temp_files():
    """Remove temporary files and directories."""
    temp_dirs = [
        'models/geez_t5_enhanced',  # Old model checkpoints
        'models/geez_t5_quick',     # Old quick training checkpoints
        '__pycache__',
        '**/__pycache__',
        '**/*.pyc',
        '**/*.pyo',
        '**/*.pyd',
        '*.log',
        '**/*.log',
        '.mypy_cache',
        '**/.mypy_cache',
        '.pytest_cache',
        '**/.pytest_cache',
        '*.egg-info',
        '**/*.egg-info',
    ]
    
    for pattern in temp_dirs:
        for path in Path('.').rglob(pattern):
            try:
                if path.is_file():
                    path.unlink()
                    logger.info(f"Removed file: {path}")
                elif path.is_dir():
                    shutil.rmtree(path)
                    logger.info(f"Removed directory: {path}")
            except Exception as e:
                logger.warning(f"Failed to remove {path}: {e}")

def clear_training_checkpoints():
    """Remove all but the most recent model checkpoints."""
    model_dirs = [
        'models/geez_t5',
        'models/geez_t5_simple'
    ]
    
    for model_dir in model_dirs:
        if os.path.exists(model_dir):
            # Keep only the most recent checkpoint
            checkpoints = sorted(
                [d for d in os.listdir(model_dir) if d.startswith('epoch_')],
                key=lambda x: int(x.split('_')[-1]) if x.split('_')[-1].isdigit() else 0,
                reverse=True
            )
            
            # Remove all but the most recent checkpoint
            for checkpoint in checkpoints[1:]:
                checkpoint_path = os.path.join(model_dir, checkpoint)
                try:
                    shutil.rmtree(checkpoint_path)
                    logger.info(f"Removed old checkpoint: {checkpoint_path}")
                except Exception as e:
                    logger.warning(f"Failed to remove {checkpoint_path}: {e}")

def main():
    logger.info("Starting cleanup...")
    
    # Clean up temporary files
    logger.info("Cleaning up temporary files...")
    cleanup_temp_files()
    
    # Clean up old checkpoints
    logger.info("Cleaning up old checkpoints...")
    clear_training_checkpoints()
    
    logger.info("Cleanup complete!")

if __name__ == "__main__":
    main()
