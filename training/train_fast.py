#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Fast training configuration for Ge'ez T5 Model.

This is a faster version of the training script with smaller batch size and fewer epochs.
"""

import sys
from pathlib import Path

# Add parent directory to path to import from app
sys.path.append(str(Path(__file__).parent.parent))

# Import the original training script but with our modified config
from training.train_geez_t5 import main as train_main

def main():
    # Override the default config with faster training parameters
    import training.train_geez_t5 as train_script
    
    # Modify the config for faster training
    train_script.config.update({
        'batch_size': 8,          # Reduced from 16
        'num_epochs': 5,          # Reduced from 20
        'learning_rate': 1e-4,    # Reduced learning rate for stability
        'output_dir': str(Path(train_script.config['output_dir']).parent / 'geez_t5_fast'),
    })
    
    train_script.main()

if __name__ == "__main__":
    main()
