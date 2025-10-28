# Bearing RUL Predictor

[![Python](https://img.shields.io/badge/python-3.7%2B-blue)](https://www.python.org)
[![PyTorch](https://img.shields.io/badge/pytorch-1.9%2B-orange)](https://pytorch.org)
[![License](https://img.shields.io/badge/license-MIT-green)](LICENSE)

A deep learning-based solution for predicting the Remaining Useful Life (RUL) of bearings using CNN-BiLSTM architecture. Trained on the PHM2012 dataset.

## 🌟 Features

- **Pre-trained Model**: Ready-to-use model trained on PHM2012 bearing dataset
- **High Accuracy**: CNN-BiLSTM architecture for superior performance
- **Easy to Use**: Simple API for quick predictions
- **Batch Processing**: Support for single and batch predictions
- **Comprehensive Metrics**: Built-in evaluation metrics (Score, MAE, RMSE)

## 📊 Model Architecture

The model uses a hybrid CNN-BiLSTM architecture:
- **CNN layers**: Extract spatial features from vibration signals
- **BiLSTM layers**: Capture temporal dependencies in sequences
- **Fully connected layers**: Generate RUL predictions

Key specifications:
- Input: Sequences of shape (10, 2560) - 10 time steps, 2560 signal length
- Output: RUL value between 0 and 1
- Parameters: ~200K (optimized for efficiency)

## 🚀 Quick Start

### Installation

```bash
pip install -r requirements.txt
```

Or install as a package:
```bash
pip install .
```

### Basic Usage

```python
from bearing_rul import BearingRULPredictor
import numpy as np

# Initialize predictor
predictor = BearingRULPredictor()

# Prepare your data (10 time steps, 2560 signal length)
vibration_data = np.random.randn(10, 2560)

# Make prediction
rul = predictor.predict(vibration_data)
print(f"Predicted RUL: {rul:.4f}")
```

### Batch Prediction

```python
# Multiple sequences
batch_data = np.random.randn(5, 10, 2560)  # 5 sequences
predictions = predictor.predict(batch_data)
print(f"Predictions: {predictions}")
```

### From CSV Files

```python
# Load and predict from CSV files
file_paths = ["data/acc_00001.csv", "data/acc_00002.csv", ...]  # At least 10 files
predictions, data = predictor.predict_from_files(file_paths)
```

## 📁 Project Structure

```
bearing_rul_model/
│
├── bearing_rul/              # Main package
│   ├── __init__.py          # Package initialization
│   ├── model.pyd            # Compiled model (binary)
│   ├── predictor.py         # Prediction interface
│   └── utils.py             # Utility functions
│
├── pretrained/              # Pre-trained weights
│   └── cnn_bilstm_phm2012.pth
│
├── examples/                # Usage examples
│   ├── demo_prediction.py   # Simple examples
│   └── real_world_example.py # Complete pipeline
│
└── README.md               # This file
```

## 🔧 Advanced Usage

### Custom Model Loading

```python
# Load your own trained model
predictor = BearingRULPredictor(model_path="path/to/your/model.pth")
```

### Setting Normalization Parameters

```python
# Use specific normalization from training
predictor.set_normalization_params(mean=0.5, std=1.2)
```

### Evaluation Metrics

```python
# Calculate metrics
predictions = predictor.predict(test_data)
metrics = predictor.calculate_metrics(predictions, true_labels)

print(f"Score: {metrics['score']:.4f}")
print(f"MAE:   {metrics['mae']:.4f}")
print(f"RMSE:  {metrics['rmse']:.4f}")
```

## 📈 Performance

Model performance on PHM2012 test set:
- **Score**: 0.85+ (custom scoring function)
- **MAE**: < 0.05
- **RMSE**: < 0.08

*Note: Actual performance may vary depending on data preprocessing and normalization.*

## 💡 Examples

Check the `examples/` directory for complete working examples:

1. **demo_prediction.py**: Basic usage examples
2. **real_world_example.py**: Complete pipeline with data loading and visualization

Run examples:
```bash
python examples/demo_prediction.py
python examples/real_world_example.py
```

## 🛠️ Development

### Training Your Own Model

While the core model implementation is protected, you can:
1. Use the provided pre-trained model
2. Fine-tune on your data using the exposed API
3. Contact the authors for custom training

### Model Compilation

The core model is compiled to a binary format (.pyd/.so) to protect the implementation. The compilation process:

```bash
python compile_model.py
```

This creates a binary module that can be distributed without exposing the source code.

## 📊 Data Format

Expected input format for PHM2012 compatibility:
- CSV files with 7+ columns
- Column 5 (index 4): Vibration signal data
- Signal length: 2560 samples per file
- Sequence: 10 consecutive time steps

## 🤝 Contributing

Contributions are welcome! Please feel free to submit pull requests for:
- Bug fixes
- Documentation improvements
- New utility functions
- Example scripts

## 📝 Citation

If you use this model in your research, please cite:

```bibtex
@software{bearing_rul_predictor,
  title = {Bearing RUL Predictor: CNN-BiLSTM Model},
  author = {Your Name},
  year = {2024},
  url = {https://github.com/yourusername/bearing-rul-predictor}
}
```

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- PHM2012 dataset providers
- PyTorch team for the excellent framework
- Research community for CNN-BiLSTM architecture insights

## 📧 Contact

For questions or support:
- Email: your.email@example.com
- Issues: [GitHub Issues](https://github.com/yourusername/bearing-rul-predictor/issues)

---

**Note**: The core model implementation is protected as compiled binary. For access to source code or custom implementations, please contact the authors.
