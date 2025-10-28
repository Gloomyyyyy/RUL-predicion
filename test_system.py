"""
Test script to verify the entire system works correctly
"""

import os
import sys
import numpy as np
import torch
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent))

def test_imports():
    """Test if all modules can be imported"""
    print("Testing imports...")
    
    try:
        from bearing_rul import BearingRULPredictor, load_predictor
        print("✓ Main module imported successfully")
        
        from bearing_rul.utils import DataNormalizer, calculate_statistics
        print("✓ Utils module imported successfully")
        
        return True
    except ImportError as e:
        print(f"✗ Import failed: {e}")
        return False


def test_model_creation():
    """Test if model can be created"""
    print("\nTesting model creation...")
    
    try:
        from bearing_rul.core_model import CNN_BiLSTM_RUL
        
        model = CNN_BiLSTM_RUL()
        print("✓ Model created successfully")
        
        # Check model structure
        param_count = sum(p.numel() for p in model.parameters())
        print(f"  Model parameters: {param_count:,}")
        
        return True
    except Exception as e:
        print(f"✗ Model creation failed: {e}")
        return False


def test_predictor():
    """Test predictor functionality"""
    print("\nTesting predictor...")
    
    try:
        from bearing_rul import BearingRULPredictor
        
        # Create predictor
        predictor = BearingRULPredictor()
        print("✓ Predictor initialized")
        
        # Test with dummy data
        test_data = np.random.randn(10, 2560).astype(np.float32)
        
        # Make prediction
        result = predictor.predict(test_data)
        print(f"✓ Prediction successful: {result:.4f}")
        
        # Test batch prediction
        batch_data = np.random.randn(3, 10, 2560).astype(np.float32)
        batch_results = predictor.predict(batch_data)
        print(f"✓ Batch prediction successful: {batch_results}")
        
        return True
    except Exception as e:
        print(f"✗ Predictor test failed: {e}")
        return False


def test_utils():
    """Test utility functions"""
    print("\nTesting utilities...")
    
    try:
        from bearing_rul.utils import DataNormalizer, calculate_statistics, validate_data_format
        
        # Test normalizer
        normalizer = DataNormalizer()
        data = np.random.randn(100)
        normalized = normalizer.fit_transform(data)
        print("✓ Data normalizer works")
        
        # Test statistics
        stats = calculate_statistics(data)
        print(f"✓ Statistics calculated: {list(stats.keys())}")
        
        # Test validation
        valid_data = np.random.randn(10, 2560)
        validate_data_format(valid_data)
        print("✓ Data validation works")
        
        return True
    except Exception as e:
        print(f"✗ Utils test failed: {e}")
        return False


def test_model_save_load():
    """Test model saving and loading"""
    print("\nTesting model save/load...")
    
    try:
        from bearing_rul.core_model import CNN_BiLSTM_RUL
        import tempfile
        
        # Create model
        model1 = CNN_BiLSTM_RUL()
        
        # Save model
        with tempfile.NamedTemporaryFile(suffix='.pth', delete=False) as tmp:
            temp_path = tmp.name
            
        torch.save(model1.state_dict(), temp_path)
        print(f"✓ Model saved to {temp_path}")
        
        # Load model
        model2 = CNN_BiLSTM_RUL()
        model2.load_state_dict(torch.load(temp_path, map_location='cpu'))
        print("✓ Model loaded successfully")
        
        # Clean up
        os.remove(temp_path)
        
        return True
    except Exception as e:
        print(f"✗ Save/load test failed: {e}")
        return False


def run_all_tests():
    """Run all tests"""
    print("="*60)
    print(" BEARING RUL MODEL - SYSTEM TEST")
    print("="*60)
    
    tests = [
        ("Imports", test_imports),
        ("Model Creation", test_model_creation),
        ("Predictor", test_predictor),
        ("Utilities", test_utils),
        ("Save/Load", test_model_save_load)
    ]
    
    results = []
    for test_name, test_func in tests:
        success = test_func()
        results.append((test_name, success))
    
    # Summary
    print("\n" + "="*60)
    print(" TEST SUMMARY")
    print("="*60)
    
    for test_name, success in results:
        status = "✓ PASS" if success else "✗ FAIL"
        print(f"{test_name:20} {status}")
    
    total = len(results)
    passed = sum(1 for _, s in results if s)
    
    print("-"*60)
    print(f"Total: {passed}/{total} tests passed")
    
    if passed == total:
        print("\n🎉 All tests passed! The system is ready to use.")
        return True
    else:
        print("\n⚠️ Some tests failed. Please check the errors above.")
        return False


def test_compiled_module():
    """Test if compiled module exists and works"""
    print("\nTesting compiled module...")
    
    try:
        # Try to import compiled module
        from bearing_rul import model
        print("✓ Compiled module found")
        
        # Try to create model from compiled module
        test_model = model.create_model()
        print("✓ Model created from compiled module")
        
        # Test forward pass
        test_input = torch.randn(1, 10, 2560)
        output = test_model(test_input)
        print(f"✓ Forward pass successful, output shape: {output.shape}")
        
        return True
        
    except ImportError:
        print("ℹ️ Compiled module not found (this is normal before compilation)")
        print("  Run 'python compile_model.py' to create the compiled module")
        return False
    except Exception as e:
        print(f"✗ Compiled module test failed: {e}")
        return False


if __name__ == "__main__":
    # Run basic tests
    success = run_all_tests()
    
    # Check for compiled module
    print()
    compiled_exists = test_compiled_module()
    
    # Final message
    print("\n" + "="*60)
    if success and not compiled_exists:
        print("ℹ️ System is ready for compilation!")
        print("Next step: Run 'python compile_model.py' to protect your code")
    elif success and compiled_exists:
        print("✨ System is fully ready for distribution!")
        print("Your model is compiled and protected.")
    else:
        print("⚠️ Please fix the issues before proceeding")
    print("="*60)
