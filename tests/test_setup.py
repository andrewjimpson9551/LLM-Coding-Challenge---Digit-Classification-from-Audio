#!/usr/bin/env python3
"""
Test script to verify the digit classification setup.
"""

import sys
import os

def test_imports():
    """Test if all required packages can be imported."""
    print("Testing imports...")
    
    try:
        import torch
        print(f"✓ PyTorch {torch.__version__}")
    except ImportError as e:
        print(f"✗ PyTorch import failed: {e}")
        return False
    
    try:
        import torchaudio
        print(f"✓ TorchAudio {torchaudio.__version__}")
    except ImportError as e:
        print(f"✗ TorchAudio import failed: {e}")
        return False
    
    try:
        import librosa
        print(f"✓ Librosa {librosa.__version__}")
    except ImportError as e:
        print(f"✗ Librosa import failed: {e}")
        return False
    
    try:
        import numpy as np
        print(f"✓ NumPy {np.__version__}")
    except ImportError as e:
        print(f"✗ NumPy import failed: {e}")
        return False
    
    try:
        import sklearn
        print(f"✓ Scikit-learn {sklearn.__version__}")
    except ImportError as e:
        print(f"✗ Scikit-learn import failed: {e}")
        return False
    
    try:
        import matplotlib
        print(f"✓ Matplotlib {matplotlib.__version__}")
    except ImportError as e:
        print(f"✗ Matplotlib import failed: {e}")
        return False
    
    try:
        import soundfile
        print(f"✓ SoundFile {soundfile.__version__}")
    except ImportError as e:
        print(f"✗ SoundFile import failed: {e}")
        return False
    
    try:
        import pyaudio
        print(f"✓ PyAudio")
    except ImportError as e:
        print(f"✗ PyAudio import failed: {e}")
        print("  Note: PyAudio is optional for live microphone support")
    
    try:
        import datasets
        print(f"✓ Datasets {datasets.__version__}")
    except ImportError as e:
        print(f"✗ Datasets import failed: {e}")
        return False
    
    return True

def test_local_modules():
    """Test if local modules can be imported."""
    print("\nTesting local modules...")
    
    try:
        import sys
        from pathlib import Path
        sys.path.append(str(Path(__file__).parent.parent / "src"))
        
        from src.utils.audio_utils import AudioProcessor
        print("✓ src.utils.audio_utils.AudioProcessor")
    except ImportError as e:
        print(f"✗ audio_utils import failed: {e}")
        return False
    
    try:
        from src.models.model import DigitClassifier
        print("✓ src.models.model.DigitClassifier")
    except ImportError as e:
        print(f"✗ model import failed: {e}")
        return False
    
    try:
        from src.data.data_loader import FSDDDataset
        print("✓ src.data.data_loader.FSDDDataset")
    except ImportError as e:
        print(f"✗ data_loader import failed: {e}")
        return False
    
    return True

def test_cuda():
    """Test CUDA availability."""
    print("\nTesting CUDA...")
    
    import torch
    
    if torch.cuda.is_available():
        print(f"✓ CUDA available: {torch.cuda.get_device_name(0)}")
        print(f"  CUDA version: {torch.version.cuda}")
        print(f"  GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    else:
        print("⚠ CUDA not available, will use CPU")
    
    return True

def test_model_creation():
    """Test if model can be created."""
    print("\nTesting model creation...")
    
    try:
        import sys
        from pathlib import Path
        sys.path.append(str(Path(__file__).parent.parent / "src"))
        
        from src.models.model import DigitClassifier, count_parameters, get_model_size_mb
        
        model = DigitClassifier(n_mels=128, n_classes=10)
        print(f"✓ Model created successfully")
        print(f"  Parameters: {count_parameters(model):,}")
        print(f"  Size: {get_model_size_mb(model):.2f} MB")
        
        # Test forward pass
        import torch
        dummy_input = torch.randn(1, 1, 128, 32)  # (batch, channels, mel_bins, time_frames)
        output = model(dummy_input)
        print(f"  Output shape: {output.shape}")
        
        return True
        
    except Exception as e:
        print(f"✗ Model creation failed: {e}")
        return False

def test_audio_processor():
    """Test audio processor."""
    print("\nTesting audio processor...")
    
    try:
        import sys
        from pathlib import Path
        sys.path.append(str(Path(__file__).parent.parent / "src"))
        
        from src.utils.audio_utils import AudioProcessor
        import numpy as np
        
        processor = AudioProcessor()
        print("✓ AudioProcessor created")
        
        # Test with dummy audio
        dummy_audio = np.random.randn(8000)  # 1 second at 8kHz
        mel_spec = processor.extract_mel_spectrogram(dummy_audio)
        print(f"  Mel-spectrogram shape: {mel_spec.shape}")
        
        tensor = processor.preprocess_for_model(dummy_audio)
        print(f"  Preprocessed tensor shape: {tensor.shape}")
        
        return True
        
    except Exception as e:
        print(f"✗ Audio processor test failed: {e}")
        return False

def test_dataset_loading():
    """Test dataset loading (this will download the dataset)."""
    print("\nTesting dataset loading...")
    
    try:
        import sys
        from pathlib import Path
        sys.path.append(str(Path(__file__).parent.parent / "src"))
        
        from src.data.data_loader import get_dataset_info
        get_dataset_info()
        print("✓ Dataset info retrieved successfully")
        return True
        
    except Exception as e:
        print(f"✗ Dataset loading failed: {e}")
        print("  This might be due to network issues or dataset availability")
        return False

def main():
    """Run all tests."""
    print("=" * 50)
    print("Digit Classification Setup Test")
    print("=" * 50)
    
    tests = [
        ("Imports", test_imports),
        ("Local Modules", test_local_modules),
        ("CUDA", test_cuda),
        ("Model Creation", test_model_creation),
        ("Audio Processor", test_audio_processor),
        ("Dataset Loading", test_dataset_loading),
    ]
    
    passed = 0
    total = len(tests)
    
    for test_name, test_func in tests:
        try:
            if test_func():
                passed += 1
            else:
                print(f"✗ {test_name} test failed")
        except Exception as e:
            print(f"✗ {test_name} test failed with exception: {e}")
    
    print("\n" + "=" * 50)
    print(f"Test Results: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 All tests passed! You're ready to train the model.")
        print("\nNext steps:")
        print("1. Run: python train_model.py")
        print("2. Test with: python predict.py --live")
    else:
        print("⚠ Some tests failed. Please check the errors above.")
        print("\nCommon issues:")
        print("- Install missing packages: pip install -r requirements.txt")
        print("- For PyAudio issues on Windows: pip install pipwin && pipwin install pyaudio")
        print("- For CUDA issues: Install PyTorch with CUDA support")
    
    return passed == total

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
