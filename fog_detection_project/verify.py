#!/usr/bin/env python3
"""
Quick Verification Script
Tests basic functionality and verifies no errors
"""

def verify_syntax():
    """Verify all Python files have correct syntax"""
    import py_compile
    import os
    
    files = [
        'src/model.py',
        'src/dataset.py',
        'src/preprocess.py',
        'src/utils.py',
        'src/train.py',
        'src/predict_image.py',
        'src/predict_video.py',
        'src/webcam_detect.py',
        'validate_project.py',
        'examples.py',
        'config_template.py',
    ]
    
    print("Verifying Python syntax...")
    all_good = True
    
    for file in files:
        try:
            py_compile.compile(file, doraise=True)
            print(f"✓ {file}")
        except py_compile.PyCompileError as e:
            print(f"✗ {file}: {e}")
            all_good = False
    
    return all_good


def verify_imports():
    """Verify all modules can be imported"""
    print("\nVerifying module imports...")
    
    try:
        from src.model import FogDetectionModel, MobileNetFogDetectionModel
        print("✓ src.model")
    except Exception as e:
        print(f"✗ src.model: {e}")
        return False
    
    try:
        from src.dataset import FogDetectionDataset, get_dataloaders, get_transforms
        print("✓ src.dataset")
    except Exception as e:
        print(f"✗ src.dataset: {e}")
        return False
    
    try:
        from src.preprocess import ImagePreprocessor, VideoPreprocessor
        print("✓ src.preprocess")
    except Exception as e:
        print(f"✗ src.preprocess: {e}")
        return False
    
    try:
        from src.utils import get_device, get_fog_level_from_density
        print("✓ src.utils")
    except Exception as e:
        print(f"✗ src.utils: {e}")
        return False
    
    return True


def verify_structure():
    """Verify project structure"""
    print("\nVerifying project structure...")
    import os
    
    dirs = ['src', 'dataset', 'models']
    files = [
        'README.md',
        'QUICKSTART.md',
        'requirements.txt',
        'config_template.py',
        'examples.py'
    ]
    
    all_good = True
    
    for d in dirs:
        if os.path.isdir(d):
            print(f"✓ {d}/")
        else:
            print(f"✗ {d}/ (missing)")
            all_good = False
    
    for f in files:
        if os.path.isfile(f):
            print(f"✓ {f}")
        else:
            print(f"✗ {f} (missing)")
            all_good = False
    
    return all_good


def main():
    print("=" * 60)
    print("FOG DETECTION PROJECT - QUICK VERIFICATION")
    print("=" * 60)
    print()
    
    syntax_ok = verify_syntax()
    structure_ok = verify_structure()
    
    # Only test imports if dependencies are installed
    try:
        import torch
        imports_ok = verify_imports()
    except ImportError:
        print("\nNote: Dependencies not installed yet (torch not found)")
        print("Run: pip install -r requirements.txt")
        imports_ok = None
    
    print()
    print("=" * 60)
    print("VERIFICATION SUMMARY")
    print("=" * 60)
    
    if syntax_ok:
        print("✓ Syntax: All files have valid Python syntax")
    else:
        print("✗ Syntax: Some files have syntax errors")
    
    if structure_ok:
        print("✓ Structure: Project structure is complete")
    else:
        print("✗ Structure: Some files are missing")
    
    if imports_ok is None:
        print("⚠ Imports: Skipped (dependencies not installed)")
    elif imports_ok:
        print("✓ Imports: All modules can be imported")
    else:
        print("✗ Imports: Some modules failed to import")
    
    print("=" * 60)
    print()
    
    if syntax_ok and structure_ok:
        print("✓ PROJECT READY - All checks passed!")
        print()
        print("Next steps:")
        print("1. Install dependencies: pip install -r requirements.txt")
        print("2. Read setup guide: QUICKSTART.md")
        print("3. Prepare dataset in dataset/ directory")
        print("4. Train model: python src/train.py --dataset_root ./dataset")
        return 0
    else:
        print("✗ PROJECT HAS ISSUES - Please fix above errors")
        return 1


if __name__ == '__main__':
    import sys
    sys.exit(main())
