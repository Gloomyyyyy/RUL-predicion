"""
Bearing RUL Prediction Package
A deep learning based solution for predicting Remaining Useful Life of bearings
"""

__version__ = "1.0.0"
__author__ = "Your Name"
__email__ = "your.email@example.com"

# Import main classes and functions for easy access
from .predictor import BearingRULPredictor, load_predictor

__all__ = [
    'BearingRULPredictor',
    'load_predictor',
]

# Package information
def get_info():
    """Get package information"""
    return {
        'name': 'bearing-rul-predictor',
        'version': __version__,
        'description': 'CNN-BiLSTM based bearing RUL prediction',
        'author': __author__,
        'model': 'CNN-BiLSTM',
        'dataset': 'PHM2012'
    }
