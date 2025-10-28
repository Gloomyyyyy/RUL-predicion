"""
Real-world example: Predicting RUL from CSV files

This example shows how to:
1. Load vibration data from CSV files
2. Create sequences for prediction
3. Make RUL predictions
4. Visualize and save results
"""

import os
import sys
import numpy as np
import pandas as pd
from pathlib import Path

# Add parent directory to path for imports
sys.path.append(str(Path(__file__).parent.parent))

from bearing_rul import BearingRULPredictor
from bearing_rul.utils import (
    load_bearing_data, 
    create_sequences,
    plot_predictions,
    export_results,
    DataNormalizer
)


def predict_from_bearing_data(data_dir: str, bearing_name: str, 
                             model_path: str = None):
    """
    Complete pipeline for RUL prediction from bearing data
    
    Args:
        data_dir: Directory containing bearing folders
        bearing_name: Name of the bearing to analyze
        model_path: Path to pre-trained model (optional)
    """
    print(f"\nProcessing bearing: {bearing_name}")
    print("="*50)
    
    # Step 1: Load bearing data
    print("1. Loading data...")
    try:
        bearing_data = load_bearing_data(data_dir, bearing_name)
        print(f"   Loaded {len(bearing_data)} CSV files")
        print(f"   Signal length: {len(bearing_data[0])}")
    except FileNotFoundError as e:
        print(f"Error: {e}")
        return None
    
    # Step 2: Create sequences
    print("\n2. Creating sequences...")
    sequences, true_labels = create_sequences(bearing_data, sequence_length=10)
    print(f"   Created {len(sequences)} sequences")
    print(f"   Sequence shape: {sequences[0].shape}")
    
    # Step 3: Initialize predictor
    print("\n3. Initializing predictor...")
    predictor = BearingRULPredictor(model_path=model_path)
    
    # Step 4: Normalize data
    print("\n4. Normalizing data...")
    normalizer = DataNormalizer()
    sequences_normalized = normalizer.fit_transform(sequences)
    predictor.set_normalization_params(normalizer.mean, normalizer.std)
    
    # Step 5: Make predictions
    print("\n5. Making predictions...")
    predictions = predictor.predict(sequences_normalized)
    print(f"   Predictions shape: {predictions.shape}")
    
    # Step 6: Calculate metrics
    print("\n6. Evaluating predictions...")
    metrics = predictor.calculate_metrics(predictions, true_labels)
    print(f"   Score: {metrics['score']:.4f}")
    print(f"   MAE:   {metrics['mae']:.4f}")
    print(f"   RMSE:  {metrics['rmse']:.4f}")
    
    # Step 7: Visualize results
    print("\n7. Visualizing results...")
    output_dir = "output"
    os.makedirs(output_dir, exist_ok=True)
    
    plot_path = os.path.join(output_dir, f"{bearing_name}_predictions.png")
    plot_predictions(true_labels, predictions, save_path=plot_path, 
                    title=f"RUL Predictions - {bearing_name}")
    
    # Step 8: Export results
    print("\n8. Exporting results...")
    results_path = os.path.join(output_dir, f"{bearing_name}_results.csv")
    export_results(predictions, true_labels, metrics, save_path=results_path)
    
    print("\n" + "="*50)
    print("Processing completed successfully!")
    
    return {
        'bearing': bearing_name,
        'predictions': predictions,
        'true_labels': true_labels,
        'metrics': metrics
    }


def batch_process_bearings(data_dir: str, bearing_list: list, 
                          model_path: str = None):
    """
    Process multiple bearings and compare results
    
    Args:
        data_dir: Root directory of bearing data
        bearing_list: List of bearing names to process
        model_path: Path to pre-trained model
    """
    print("\n" + "="*60)
    print(" BATCH PROCESSING MULTIPLE BEARINGS")
    print("="*60)
    
    all_results = []
    
    for bearing_name in bearing_list:
        result = predict_from_bearing_data(data_dir, bearing_name, model_path)
        if result:
            all_results.append(result)
    
    # Summary
    if all_results:
        print("\n" + "="*60)
        print(" SUMMARY OF ALL BEARINGS")
        print("="*60)
        
        summary_df = pd.DataFrame([
            {
                'Bearing': r['bearing'],
                'Score': r['metrics']['score'],
                'MAE': r['metrics']['mae'],
                'RMSE': r['metrics']['rmse']
            }
            for r in all_results
        ])
        
        print("\n", summary_df.to_string(index=False))
        
        # Save summary
        summary_df.to_csv("output/summary_all_bearings.csv", index=False)
        print("\nSummary saved to: output/summary_all_bearings.csv")
    
    return all_results


def demo_with_sample_data():
    """
    Demo with generated sample data (when real data is not available)
    """
    print("\n" + "="*60)
    print(" DEMO WITH SAMPLE DATA")
    print("="*60)
    
    # Create sample data directory
    sample_dir = "sample_data"
    bearing_name = "Sample_Bearing_1"
    bearing_path = os.path.join(sample_dir, bearing_name)
    os.makedirs(bearing_path, exist_ok=True)
    
    # Generate sample CSV files
    print("\nGenerating sample CSV files...")
    num_files = 50  # Number of time steps
    
    for i in range(num_files):
        # Simulate degrading bearing signal
        t = np.linspace(0, 10*np.pi, 2560)
        degradation = 1 + (i / num_files) * 2  # Increasing amplitude
        noise_level = 0.5 + (i / num_files) * 0.5  # Increasing noise
        
        signal = (
            np.sin(t) * degradation +  # Main frequency
            np.sin(3*t) * degradation * 0.3 +  # Harmonic
            np.random.randn(2560) * noise_level  # Noise
        )
        
        # Create DataFrame with proper format
        # Columns: Hour, Minute, Second, Microsecond, Vibration, ...
        df = pd.DataFrame({
            'col1': [0] * 2560,
            'col2': [0] * 2560,
            'col3': [0] * 2560,
            'col4': [0] * 2560,
            'col5': signal,  # Vibration data in column 5 (index 4)
            'col6': [0] * 2560,
            'col7': [0] * 2560
        })
        
        # Save to CSV
        csv_path = os.path.join(bearing_path, f"acc_{i+1:05d}.csv")
        df.to_csv(csv_path, header=False, index=False)
    
    print(f"Generated {num_files} sample CSV files in {bearing_path}")
    
    # Process the sample data
    result = predict_from_bearing_data(sample_dir, bearing_name)
    
    return result


def main():
    """Main function to run examples"""
    
    # Check if real data directory exists
    real_data_dir = "D:\\PyCharm\\pytorch\\PHM2012Data"  # Adjust this path
    
    if os.path.exists(real_data_dir):
        # Use real data
        print("Found PHM2012 data directory!")
        
        # Process single bearing
        predict_from_bearing_data(
            data_dir=real_data_dir,
            bearing_name="Bearing1_1"
        )
        
        # Process multiple bearings
        # batch_process_bearings(
        #     data_dir=real_data_dir,
        #     bearing_list=["Bearing1_1", "Bearing1_2", "Bearing2_1"]
        # )
        
    else:
        # Use sample data for demonstration
        print("PHM2012 data not found. Using generated sample data...")
        demo_with_sample_data()


if __name__ == "__main__":
    main()
