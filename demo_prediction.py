"""
Simple example of using the Bearing RUL Predictor

This example demonstrates:
1. Loading the pre-trained model
2. Preparing input data
3. Making predictions
4. Evaluating results
"""

import numpy as np
from bearing_rul import BearingRULPredictor, load_predictor
from bearing_rul.utils import plot_predictions, calculate_statistics


def example_single_prediction():
    """Example: Single sequence prediction"""
    print("=" * 50)
    print("Example 1: Single Sequence Prediction")
    print("=" * 50)
    
    # Initialize predictor
    predictor = load_predictor()
    
    # Create dummy data (in real scenario, this would be your vibration data)
    # Shape: (sequence_length=10, signal_length=2560)
    dummy_sequence = np.random.randn(10, 2560)
    
    # Make prediction
    rul_prediction = predictor.predict(dummy_sequence)
    
    print(f"Input shape: {dummy_sequence.shape}")
    print(f"Predicted RUL: {rul_prediction:.4f}")
    print()
    
    return rul_prediction


def example_batch_prediction():
    """Example: Batch prediction for multiple sequences"""
    print("=" * 50)
    print("Example 2: Batch Prediction")
    print("=" * 50)
    
    # Initialize predictor
    predictor = BearingRULPredictor()
    
    # Create batch of sequences
    # Shape: (batch_size=5, sequence_length=10, signal_length=2560)
    batch_size = 5
    batch_data = np.random.randn(batch_size, 10, 2560)
    
    # Make predictions
    predictions = predictor.predict(batch_data)
    
    print(f"Batch input shape: {batch_data.shape}")
    print(f"Predictions shape: {predictions.shape}")
    print(f"Predicted RUL values: {predictions}")
    print()
    
    return predictions


def example_with_real_data_format():
    """Example: Using data in PHM2012 format"""
    print("=" * 50)
    print("Example 3: PHM2012 Data Format")
    print("=" * 50)
    
    # Initialize predictor
    predictor = BearingRULPredictor()
    
    # Simulate loading data from CSV files
    # In real use, you would load actual CSV files
    sequence_data = []
    for i in range(10):  # 10 time steps
        # Each CSV file contains vibration signal of length 2560
        vibration_signal = np.random.randn(2560) * 0.5 + np.sin(np.linspace(0, 10*np.pi, 2560)) * (1 - i/20)
        sequence_data.append(vibration_signal)
    
    # Convert to array
    sequence_array = np.array(sequence_data)
    
    # Set normalization parameters (from training data)
    # In production, these would be loaded with the model
    predictor.set_normalization_params(mean=0.0, std=1.0)
    
    # Predict
    rul_prediction = predictor.predict(sequence_array)
    
    print(f"Sequence shape: {sequence_array.shape}")
    print(f"Predicted RUL: {rul_prediction:.4f}")
    
    # Calculate statistics
    stats = calculate_statistics(sequence_array)
    print(f"\nData statistics:")
    for key, value in stats.items():
        if key != 'shape':
            print(f"  {key}: {value:.4f}")
    print()
    
    return rul_prediction


def example_evaluation():
    """Example: Evaluation with metrics"""
    print("=" * 50)
    print("Example 4: Model Evaluation")
    print("=" * 50)
    
    # Initialize predictor
    predictor = BearingRULPredictor()
    
    # Create test data
    num_samples = 20
    test_data = np.random.randn(num_samples, 10, 2560)
    
    # Create synthetic true labels (for demonstration)
    true_rul = np.linspace(1.0, 0.1, num_samples)  # Decreasing RUL
    
    # Make predictions
    predictions = predictor.predict(test_data)
    
    # Calculate metrics
    metrics = predictor.calculate_metrics(predictions, true_rul)
    
    print(f"Number of test samples: {num_samples}")
    print(f"Evaluation Metrics:")
    print(f"  Score: {metrics['score']:.4f}")
    print(f"  MAE:   {metrics['mae']:.4f}")
    print(f"  RMSE:  {metrics['rmse']:.4f}")
    
    # Plot results (optional)
    # plot_predictions(true_rul, predictions, save_path="example_predictions.png")
    
    return metrics


def example_custom_model_path():
    """Example: Loading a custom model"""
    print("=" * 50)
    print("Example 5: Custom Model Loading")
    print("=" * 50)
    
    # Path to your trained model
    custom_model_path = "path/to/your/model.pth"
    
    try:
        # Try to load custom model
        predictor = BearingRULPredictor(model_path=custom_model_path)
        print(f"Successfully loaded model from {custom_model_path}")
    except:
        # Fall back to default model
        print("Custom model not found, using default model")
        predictor = BearingRULPredictor()
    
    # Use the predictor
    test_data = np.random.randn(1, 10, 2560)
    prediction = predictor.predict(test_data)
    
    print(f"Prediction with custom model: {prediction[0]:.4f}")
    print()
    
    return prediction


def main():
    """Run all examples"""
    print("\n" + "="*60)
    print(" BEARING RUL PREDICTOR - USAGE EXAMPLES")
    print("="*60 + "\n")
    
    # Run examples
    example_single_prediction()
    example_batch_prediction()
    example_with_real_data_format()
    example_evaluation()
    example_custom_model_path()
    
    print("="*60)
    print(" All examples completed successfully!")
    print("="*60)


if __name__ == "__main__":
    main()
