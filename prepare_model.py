"""
Script to train the model and save weights for distribution
This script should be run locally with your data before compilation
"""

import os
import torch
import numpy as np
from bearing_rul.core_model import CNN_BiLSTM_RUL


def save_trained_model(model, save_path, mean=None, std=None):
    """
    Save trained model with normalization parameters
    
    Args:
        model: Trained model
        save_path: Path to save the model
        mean: Training data mean
        std: Training data standard deviation
    """
    # Create directory if needed
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    # Prepare checkpoint
    checkpoint = {
        'model_state_dict': model.state_dict(),
        'model_config': {
            'input_size': 2560,
            'sequence_length': 10,
            'cnn_channels': 32,
            'lstm_hidden': 64
        },
        'training_info': {
            'dataset': 'PHM2012',
            'version': '1.0.0'
        }
    }
    
    # Add normalization parameters if provided
    if mean is not None:
        checkpoint['mean'] = mean
    if std is not None:
        checkpoint['std'] = std
    
    # Save
    torch.save(checkpoint, save_path)
    print(f"Model saved to: {save_path}")
    
    # Verify save
    file_size = os.path.getsize(save_path) / (1024 * 1024)  # MB
    print(f"File size: {file_size:.2f} MB")


def create_dummy_trained_model():
    """
    Create a dummy trained model for testing
    In production, this would load your actual trained weights
    """
    print("Creating model...")
    model = CNN_BiLSTM_RUL(
        input_size=2560,
        sequence_length=10,
        cnn_channels=32,
        lstm_hidden=64
    )
    
    # In production, you would load actual trained weights here:
    # model.load_state_dict(torch.load('path/to/trained/weights.pth'))
    
    # For now, we'll just initialize with random weights
    # This is just for demonstration - replace with your trained model
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {total_params:,}")
    
    return model


def main():
    """Main function to save model"""
    
    # Create model (in production, load your trained model)
    model = create_dummy_trained_model()
    
    # Example normalization parameters from training
    # Replace with actual values from your training
    mean = 0.0234  # Example
    std = 1.4567   # Example
    
    # Save model
    save_path = "pretrained/cnn_bilstm_phm2012.pth"
    save_trained_model(model, save_path, mean=mean, std=std)
    
    # Test loading
    print("\nTesting load...")
    checkpoint = torch.load(save_path, map_location='cpu')
    
    print("Checkpoint keys:", checkpoint.keys())
    if 'mean' in checkpoint:
        print(f"Normalization - Mean: {checkpoint['mean']:.4f}, Std: {checkpoint['std']:.4f}")
    
    print("\n✓ Model preparation complete!")
    print("Next steps:")
    print("1. Replace this dummy model with your trained model")
    print("2. Run compile_model.py to create binary version")
    print("3. Upload dist_package/ to GitHub")


if __name__ == "__main__":
    main()
