"""
Utility functions for bearing RUL prediction
"""
import os
import numpy as np
import pandas as pd
from typing import List, Tuple, Optional
import matplotlib.pyplot as plt
from datetime import datetime


def load_bearing_data(data_dir: str, bearing_name: str, 
                     max_files: Optional[int] = None) -> List[np.ndarray]:
    """
    Load bearing vibration data from directory
    
    Args:
        data_dir: Root directory containing bearing data
        bearing_name: Name of the bearing (e.g., 'Bearing1_1')
        max_files: Maximum number of files to load (None for all)
    
    Returns:
        List of vibration data arrays
    """
    bearing_path = os.path.join(data_dir, bearing_name)
    
    if not os.path.exists(bearing_path):
        raise FileNotFoundError(f"Bearing directory not found: {bearing_path}")
    
    csv_files = sorted([f for f in os.listdir(bearing_path) if f.endswith('.csv')])
    
    if max_files:
        csv_files = csv_files[:max_files]
    
    bearing_data = []
    for csv_file in csv_files:
        file_path = os.path.join(bearing_path, csv_file)
        df = pd.read_csv(file_path, header=None)
        vibration_data = df.iloc[:, 4].values  # Column 5 (index 4)
        bearing_data.append(vibration_data)
    
    return bearing_data


def create_sequences(data_list: List[np.ndarray], 
                    sequence_length: int = 10) -> Tuple[np.ndarray, np.ndarray]:
    """
    Create sequences for time series prediction
    
    Args:
        data_list: List of data arrays
        sequence_length: Length of each sequence
    
    Returns:
        Tuple of (sequences, labels)
    """
    sequences = []
    labels = []
    total_files = len(data_list)
    
    for i in range(len(data_list) - sequence_length + 1):
        sequence = np.array(data_list[i:i + sequence_length])
        sequences.append(sequence)
        
        # Calculate RUL label
        last_idx = i + sequence_length - 1
        rul = (total_files - last_idx - 1) / total_files
        labels.append(rul)
    
    return np.array(sequences), np.array(labels)


def plot_predictions(true_values: np.ndarray, 
                    predictions: np.ndarray,
                    save_path: Optional[str] = None,
                    title: str = "RUL Predictions"):
    """
    Plot RUL predictions vs true values
    
    Args:
        true_values: True RUL values
        predictions: Predicted RUL values
        save_path: Path to save the plot (optional)
        title: Plot title
    """
    plt.figure(figsize=(12, 6))
    
    # Plot true and predicted values
    plt.subplot(1, 2, 1)
    plt.plot(true_values, 'b-', label='True RUL', linewidth=2)
    plt.plot(predictions, 'r-', label='Predicted RUL', linewidth=1.5, alpha=0.8)
    plt.xlabel('Time Steps')
    plt.ylabel('RUL')
    plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Plot scatter comparison
    plt.subplot(1, 2, 2)
    plt.scatter(true_values, predictions, alpha=0.5)
    plt.plot([0, 1], [0, 1], 'r--', linewidth=2)
    plt.xlabel('True RUL')
    plt.ylabel('Predicted RUL')
    plt.title('Prediction vs Truth')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=100, bbox_inches='tight')
        print(f"Plot saved to {save_path}")
    
    plt.show()


def calculate_statistics(data: np.ndarray) -> dict:
    """
    Calculate statistics for data array
    
    Args:
        data: Input data array
    
    Returns:
        Dictionary with statistics
    """
    return {
        'mean': np.mean(data),
        'std': np.std(data),
        'min': np.min(data),
        'max': np.max(data),
        'median': np.median(data),
        'shape': data.shape
    }


def validate_data_format(data: np.ndarray, 
                        expected_seq_len: int = 10,
                        expected_signal_len: int = 2560) -> bool:
    """
    Validate data format for model input
    
    Args:
        data: Input data to validate
        expected_seq_len: Expected sequence length
        expected_signal_len: Expected signal length
    
    Returns:
        True if valid, raises ValueError if not
    """
    if data.ndim == 2:
        # Single sequence
        if data.shape != (expected_seq_len, expected_signal_len):
            raise ValueError(f"Expected shape ({expected_seq_len}, {expected_signal_len}), "
                           f"got {data.shape}")
    elif data.ndim == 3:
        # Batch of sequences
        if data.shape[1:] != (expected_seq_len, expected_signal_len):
            raise ValueError(f"Expected shape (batch, {expected_seq_len}, {expected_signal_len}), "
                           f"got {data.shape}")
    else:
        raise ValueError(f"Expected 2D or 3D array, got {data.ndim}D")
    
    return True


def export_results(predictions: np.ndarray, 
                  true_values: Optional[np.ndarray] = None,
                  metrics: Optional[dict] = None,
                  save_path: str = "results.csv"):
    """
    Export results to CSV file
    
    Args:
        predictions: Predicted values
        true_values: True values (optional)
        metrics: Dictionary of metrics (optional)
        save_path: Path to save CSV file
    """
    results_df = pd.DataFrame({
        'predictions': predictions.flatten()
    })
    
    if true_values is not None:
        results_df['true_values'] = true_values.flatten()
        results_df['error'] = results_df['true_values'] - results_df['predictions']
        results_df['abs_error'] = np.abs(results_df['error'])
    
    # Save main results
    results_df.to_csv(save_path, index=False)
    print(f"Results saved to {save_path}")
    
    # Save metrics if provided
    if metrics:
        metrics_path = save_path.replace('.csv', '_metrics.txt')
        with open(metrics_path, 'w') as f:
            f.write("Evaluation Metrics\n")
            f.write("=" * 30 + "\n")
            for key, value in metrics.items():
                f.write(f"{key}: {value:.6f}\n")
        print(f"Metrics saved to {metrics_path}")


class DataNormalizer:
    """Data normalization helper class"""
    
    def __init__(self):
        self.mean = None
        self.std = None
        self.fitted = False
    
    def fit(self, data: np.ndarray):
        """Fit normalization parameters"""
        self.mean = np.mean(data)
        self.std = np.std(data)
        self.fitted = True
        return self
    
    def transform(self, data: np.ndarray) -> np.ndarray:
        """Transform data using fitted parameters"""
        if not self.fitted:
            raise ValueError("Normalizer not fitted. Call fit() first.")
        return (data - self.mean) / (self.std + 1e-8)
    
    def fit_transform(self, data: np.ndarray) -> np.ndarray:
        """Fit and transform in one step"""
        self.fit(data)
        return self.transform(data)
    
    def inverse_transform(self, data: np.ndarray) -> np.ndarray:
        """Inverse transform normalized data"""
        if not self.fitted:
            raise ValueError("Normalizer not fitted. Call fit() first.")
        return data * self.std + self.mean
    
    def get_params(self) -> dict:
        """Get normalization parameters"""
        return {
            'mean': self.mean,
            'std': self.std,
            'fitted': self.fitted
        }
