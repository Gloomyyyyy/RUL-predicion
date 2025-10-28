"""
Bearing RUL Predictor
Public API for bearing remaining useful life prediction
"""
import os
import torch
import numpy as np
import pandas as pd
from typing import Union, List, Optional, Tuple
import warnings

warnings.filterwarnings('ignore')


class BearingRULPredictor:
    """
    Bearing Remaining Useful Life (RUL) Predictor
    
    This class provides a simple interface for RUL prediction of bearings
    using a pre-trained CNN-BiLSTM model.
    
    Attributes:
        model_path: Path to the pre-trained model file
        device: Computing device (cpu or cuda)
    """
    
    def __init__(self, model_path: str = None, device: str = 'auto'):
        """
        Initialize the predictor
        
        Args:
            model_path: Path to pre-trained model. If None, uses default model
            device: 'cpu', 'cuda' or 'auto' (auto-detect)
        """
        # Set device
        if device == 'auto':
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        
        # Load model
        self._load_model(model_path)
        
        # Normalization parameters (from training)
        self.mean = None
        self.std = None
        self.sequence_length = 10
        self.signal_length = 2560
        
        print(f"Predictor initialized on {self.device}")
    
    def _load_model(self, model_path: Optional[str] = None):
        """Load pre-trained model"""
        try:
            # Import the compiled model (will be .pyd in production)
            try:
                from . import model as compiled_model
                self.model = compiled_model.create_model()
            except ImportError:
                # Fallback to source code during development
                from .core_model import create_model
                self.model = create_model()
            
            # Load weights
            if model_path is None:
                # Use default pre-trained model
                current_dir = os.path.dirname(os.path.abspath(__file__))
                model_path = os.path.join(current_dir, '..', 'pretrained', 'cnn_bilstm_phm2012.pth')
            
            if os.path.exists(model_path):
                checkpoint = torch.load(model_path, map_location=self.device)
                
                # Handle different checkpoint formats
                if isinstance(checkpoint, dict):
                    if 'model_state_dict' in checkpoint:
                        self.model.load_state_dict(checkpoint['model_state_dict'])
                        # Load normalization parameters if available
                        if 'mean' in checkpoint:
                            self.mean = checkpoint['mean']
                        if 'std' in checkpoint:
                            self.std = checkpoint['std']
                    else:
                        self.model.load_state_dict(checkpoint)
                else:
                    self.model.load_state_dict(checkpoint)
                
                self.model.to(self.device)
                self.model.eval()
                print(f"Model loaded from {model_path}")
            else:
                print(f"Warning: Model file not found at {model_path}. Using randomly initialized model.")
                self.model.to(self.device)
                self.model.eval()
                
        except Exception as e:
            raise RuntimeError(f"Failed to load model: {str(e)}")
    
    def set_normalization_params(self, mean: float, std: float):
        """
        Set normalization parameters
        
        Args:
            mean: Mean value for normalization
            std: Standard deviation for normalization
        """
        self.mean = mean
        self.std = std
    
    def preprocess_data(self, data: np.ndarray) -> torch.Tensor:
        """
        Preprocess input data
        
        Args:
            data: Input vibration data array of shape (sequence_length, signal_length)
                  or (batch_size, sequence_length, signal_length)
        
        Returns:
            Preprocessed tensor ready for model input
        """
        # Convert to numpy array if needed
        if isinstance(data, list):
            data = np.array(data)
        
        # Ensure float32
        data = data.astype(np.float32)
        
        # Add batch dimension if needed
        if data.ndim == 2:
            data = np.expand_dims(data, axis=0)
        
        # Validate shape
        if data.shape[1] != self.sequence_length:
            raise ValueError(f"Expected sequence length {self.sequence_length}, got {data.shape[1]}")
        if data.shape[2] != self.signal_length:
            raise ValueError(f"Expected signal length {self.signal_length}, got {data.shape[2]}")
        
        # Normalize if parameters are available
        if self.mean is not None and self.std is not None:
            data = (data - self.mean) / (self.std + 1e-8)
        else:
            # Auto-normalize
            data_mean = data.mean()
            data_std = data.std()
            if data_std > 0:
                data = (data - data_mean) / data_std
        
        # Convert to tensor
        return torch.FloatTensor(data)
    
    def predict(self, data: Union[np.ndarray, List, pd.DataFrame]) -> np.ndarray:
        """
        Predict RUL for input data
        
        Args:
            data: Input vibration data
                  - numpy array: shape (sequence_length, signal_length) or 
                                 (batch_size, sequence_length, signal_length)
                  - list: nested list with same structure
                  - DataFrame: with appropriate shape
        
        Returns:
            RUL predictions as numpy array
        """
        # Convert DataFrame to numpy if needed
        if isinstance(data, pd.DataFrame):
            data = data.values
        
        # Preprocess
        input_tensor = self.preprocess_data(data)
        input_tensor = input_tensor.to(self.device)
        
        # Predict
        with torch.no_grad():
            predictions = self.model(input_tensor)
            predictions = predictions.cpu().numpy()
        
        # Remove unnecessary dimensions
        predictions = predictions.squeeze()
        
        return predictions
    
    def predict_from_files(self, file_paths: List[str], 
                          column_index: int = 4) -> Tuple[np.ndarray, np.ndarray]:
        """
        Predict RUL from CSV files
        
        Args:
            file_paths: List of CSV file paths (in temporal order)
            column_index: Column index containing vibration data (default: 4)
        
        Returns:
            Tuple of (predictions, processed_data)
        """
        # Load data from files
        data_sequences = []
        
        # Need at least sequence_length files
        if len(file_paths) < self.sequence_length:
            raise ValueError(f"Need at least {self.sequence_length} files, got {len(file_paths)}")
        
        # Load all files
        all_data = []
        for file_path in file_paths:
            df = pd.read_csv(file_path, header=None)
            vibration_data = df.iloc[:, column_index].values
            
            # Ensure correct length
            if len(vibration_data) != self.signal_length:
                # Pad or truncate
                if len(vibration_data) < self.signal_length:
                    vibration_data = np.pad(vibration_data, 
                                           (0, self.signal_length - len(vibration_data)), 
                                           'constant')
                else:
                    vibration_data = vibration_data[:self.signal_length]
            
            all_data.append(vibration_data)
        
        # Create sequences
        for i in range(len(all_data) - self.sequence_length + 1):
            sequence = np.array(all_data[i:i + self.sequence_length])
            data_sequences.append(sequence)
        
        data_array = np.array(data_sequences)
        
        # Predict
        predictions = self.predict(data_array)
        
        return predictions, data_array
    
    def calculate_metrics(self, predictions: np.ndarray, 
                         true_values: np.ndarray) -> dict:
        """
        Calculate evaluation metrics
        
        Args:
            predictions: Predicted RUL values
            true_values: True RUL values
        
        Returns:
            Dictionary containing metrics (Score, MAE, RMSE)
        """
        from sklearn.metrics import mean_absolute_error, mean_squared_error
        
        # Ensure arrays
        predictions = np.array(predictions).flatten()
        true_values = np.array(true_values).flatten()
        
        # Calculate metrics
        mae = mean_absolute_error(true_values, predictions)
        mse = mean_squared_error(true_values, predictions)
        rmse = np.sqrt(mse)
        
        # Calculate custom score
        score = self._scoring_function(predictions, true_values)
        
        return {
            'score': score,
            'mae': mae,
            'rmse': rmse
        }
    
    def _scoring_function(self, predicted: np.ndarray, real: np.ndarray) -> float:
        """Custom scoring function for RUL prediction"""
        score = 0
        num = predicted.shape[0]
        
        for i in range(num):
            err_i = ((real[i] - predicted[i]) / (real[i] + 1e-8)) * 100
            if err_i <= 0:
                score = score + np.exp(-np.log(0.5) * (err_i / 5))
            elif err_i > 0:
                score = score + np.exp(np.log(0.5) * (err_i / 20))
        
        return score / num
    
    def save_model(self, save_path: str, include_normalization: bool = True):
        """
        Save the current model
        
        Args:
            save_path: Path to save the model
            include_normalization: Whether to include normalization parameters
        """
        checkpoint = {
            'model_state_dict': self.model.state_dict(),
        }
        
        if include_normalization and self.mean is not None:
            checkpoint['mean'] = self.mean
            checkpoint['std'] = self.std
        
        torch.save(checkpoint, save_path)
        print(f"Model saved to {save_path}")


# Convenience function
def load_predictor(model_path: str = None) -> BearingRULPredictor:
    """
    Load a predictor with pre-trained model
    
    Args:
        model_path: Path to model file (optional)
    
    Returns:
        Initialized BearingRULPredictor
    """
    return BearingRULPredictor(model_path=model_path)
