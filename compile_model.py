"""
Compile Python source code to .pyd files to hide implementation

This script uses Cython to compile the core model implementation
into a binary extension that cannot be easily reverse-engineered.
"""

import os
import sys
import shutil
from pathlib import Path
from setuptools import setup, Extension
from Cython.Build import cythonize
import numpy as np


def compile_model():
    """Compile the core model to .pyd file"""
    
    print("="*60)
    print(" COMPILING MODEL TO BINARY")
    print("="*60)
    
    # Files to compile
    source_file = "bearing_rul/core_model.py"
    
    # Check if source exists
    if not os.path.exists(source_file):
        print(f"Error: Source file {source_file} not found!")
        return False
    
    # Backup original file
    backup_file = source_file + ".backup"
    shutil.copy2(source_file, backup_file)
    print(f"Created backup: {backup_file}")
    
    # Rename .py to .pyx for Cython
    pyx_file = source_file.replace('.py', '.pyx')
    shutil.copy2(source_file, pyx_file)
    
    try:
        # Setup compilation
        ext_modules = [
            Extension(
                "bearing_rul.model",  # Module name
                [pyx_file],
                include_dirs=[np.get_include()],
                extra_compile_args=['-O3'],  # Optimization
            )
        ]
        
        # Compile
        setup(
            name="bearing_rul_model",
            ext_modules=cythonize(
                ext_modules,
                compiler_directives={
                    'language_level': "3",
                    'always_allow_keywords': True,
                }
            ),
            zip_safe=False,
            script_args=['build_ext', '--inplace']
        )
        
        print("\n✓ Compilation successful!")
        
        # Clean up
        print("\nCleaning up...")
        
        # Remove .pyx file
        if os.path.exists(pyx_file):
            os.remove(pyx_file)
        
        # Remove original .py file (keeping only .pyd)
        if os.path.exists(source_file):
            os.remove(source_file)
            print(f"Removed source file: {source_file}")
        
        # Remove build directories
        for dir_name in ['build', 'bearing_rul.egg-info']:
            if os.path.exists(dir_name):
                shutil.rmtree(dir_name)
                print(f"Removed directory: {dir_name}")
        
        # Remove .c files
        c_file = pyx_file.replace('.pyx', '.c')
        if os.path.exists(c_file):
            os.remove(c_file)
            print(f"Removed C file: {c_file}")
        
        print("\n✓ Cleanup complete!")
        
        # Verify .pyd file exists
        pyd_files = list(Path('bearing_rul').glob('model*.pyd')) + \
                   list(Path('bearing_rul').glob('model*.so'))
        
        if pyd_files:
            print(f"\n✓ Binary module created: {pyd_files[0]}")
            print("\nThe model implementation is now hidden in a compiled binary!")
            return True
        else:
            print("\n✗ Warning: Compiled module not found!")
            return False
            
    except Exception as e:
        print(f"\n✗ Compilation failed: {str(e)}")
        
        # Restore original file
        if os.path.exists(backup_file):
            shutil.copy2(backup_file, source_file)
            print(f"Restored original file from backup")
        
        return False
    
    finally:
        # Clean up backup
        if os.path.exists(backup_file):
            os.remove(backup_file)


def test_compiled_module():
    """Test if the compiled module works"""
    print("\n" + "="*60)
    print(" TESTING COMPILED MODULE")
    print("="*60)
    
    try:
        # Try to import compiled module
        from bearing_rul import model
        print("✓ Successfully imported compiled module")
        
        # Try to create model
        test_model = model.create_model()
        print("✓ Successfully created model instance")
        
        # Check model structure
        param_count = sum(p.numel() for p in test_model.parameters())
        print(f"✓ Model has {param_count:,} parameters")
        
        print("\n✓ All tests passed! The compiled module works correctly.")
        return True
        
    except ImportError as e:
        print(f"✗ Failed to import module: {str(e)}")
        return False
    except Exception as e:
        print(f"✗ Test failed: {str(e)}")
        return False


def create_distribution():
    """Create distribution package without source code"""
    print("\n" + "="*60)
    print(" CREATING DISTRIBUTION PACKAGE")
    print("="*60)
    
    dist_dir = "dist_package"
    
    # Create distribution directory structure
    dirs_to_create = [
        f"{dist_dir}/bearing_rul",
        f"{dist_dir}/pretrained",
        f"{dist_dir}/examples",
    ]
    
    for dir_path in dirs_to_create:
        os.makedirs(dir_path, exist_ok=True)
    
    # Files to include (excluding core_model.py)
    files_to_copy = [
        ("bearing_rul/__init__.py", f"{dist_dir}/bearing_rul/__init__.py"),
        ("bearing_rul/predictor.py", f"{dist_dir}/bearing_rul/predictor.py"),
        ("bearing_rul/utils.py", f"{dist_dir}/bearing_rul/utils.py"),
        ("examples/demo_prediction.py", f"{dist_dir}/examples/demo_prediction.py"),
        ("examples/real_world_example.py", f"{dist_dir}/examples/real_world_example.py"),
        ("requirements.txt", f"{dist_dir}/requirements.txt"),
        ("README.md", f"{dist_dir}/README.md"),
        ("setup.py", f"{dist_dir}/setup.py"),
    ]
    
    # Copy files
    for src, dst in files_to_copy:
        if os.path.exists(src):
            shutil.copy2(src, dst)
            print(f"Copied: {src}")
    
    # Copy compiled module
    pyd_files = list(Path('bearing_rul').glob('model*.pyd')) + \
               list(Path('bearing_rul').glob('model*.so'))
    
    if pyd_files:
        shutil.copy2(str(pyd_files[0]), f"{dist_dir}/bearing_rul/")
        print(f"Copied compiled module: {pyd_files[0].name}")
    
    print(f"\n✓ Distribution package created in: {dist_dir}/")
    print("  This package contains the compiled model without source code!")
    
    return True


def main():
    """Main compilation process"""
    
    # Check dependencies
    try:
        import Cython
        import numpy
        print(f"Cython version: {Cython.__version__}")
        print(f"NumPy version: {numpy.__version__}")
    except ImportError as e:
        print(f"Error: Missing dependency - {e}")
        print("\nPlease install required packages:")
        print("  pip install cython numpy")
        sys.exit(1)
    
    # Compile model
    if compile_model():
        # Test compiled module
        if test_compiled_module():
            # Create distribution
            create_distribution()
            
            print("\n" + "="*60)
            print(" COMPILATION COMPLETE!")
            print("="*60)
            print("\nYour model is now protected in a binary format.")
            print("Users can use the model but cannot see the implementation.")
            print("\nTo upload to GitHub, use the 'dist_package' directory.")
        else:
            print("\n✗ Module test failed. Please check the compilation.")
    else:
        print("\n✗ Compilation failed. Please check the error messages.")


if __name__ == "__main__":
    main()
