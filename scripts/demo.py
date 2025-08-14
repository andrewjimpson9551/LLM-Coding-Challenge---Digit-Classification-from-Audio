#!/usr/bin/env python3
"""
Demo script for the Digit Classification from Audio system.
This script demonstrates the key features of the system.
"""

import os
import sys
import time
import numpy as np
import matplotlib.pyplot as plt
from typing import Optional

def check_model_exists():
    """Check if trained model exists."""
    if not os.path.exists('digit_classifier.pth'):
        print("❌ Trained model not found!")
        print("Please train the model first:")
        print("  python train_model.py")
        return False
    return True

def demo_dataset_info():
    """Demonstrate dataset information."""
    print("\n" + "="*50)
    print("DATASET DEMO")
    print("="*50)
    
    try:
        from data_loader import get_dataset_info
        get_dataset_info()
    except Exception as e:
        print(f"Error loading dataset info: {e}")

def demo_model_info():
    """Demonstrate model information."""
    print("\n" + "="*50)
    print("MODEL DEMO")
    print("="*50)
    
    try:
        from model import DigitClassifier, count_parameters, get_model_size_mb
        
        # Create model
        model = DigitClassifier(n_mels=128, n_classes=10)
        
        print(f"Model Architecture:")
        print(f"  - Input: Mel-spectrogram (128 mel bins)")
        print(f"  - Output: 10 classes (digits 0-9)")
        print(f"  - Parameters: {count_parameters(model):,}")
        print(f"  - Model size: {get_model_size_mb(model):.2f} MB")
        
        # Test forward pass
        import torch
        dummy_input = torch.randn(1, 1, 128, 32)
        output = model(dummy_input)
        print(f"  - Output shape: {output.shape}")
        
        # Show model structure
        print(f"\nModel layers:")
        for name, module in model.named_children():
            print(f"  {name}: {module}")
        
    except Exception as e:
        print(f"Error in model demo: {e}")

def demo_audio_processing():
    """Demonstrate audio processing."""
    print("\n" + "="*50)
    print("AUDIO PROCESSING DEMO")
    print("="*50)
    
    try:
        from audio_utils import AudioProcessor
        import librosa
        
        # Create processor
        processor = AudioProcessor()
        
        # Generate dummy audio (simulating a spoken digit)
        sample_rate = 8000
        duration = 1.0
        t = np.linspace(0, duration, int(sample_rate * duration))
        
        # Create a simple tone that could represent a spoken digit
        frequency = 440  # Hz
        audio = 0.3 * np.sin(2 * np.pi * frequency * t)
        audio += 0.1 * np.random.randn(len(audio))  # Add some noise
        
        print(f"Generated audio:")
        print(f"  - Duration: {duration}s")
        print(f"  - Sample rate: {sample_rate} Hz")
        print(f"  - Shape: {audio.shape}")
        
        # Process audio
        mel_spec = processor.extract_mel_spectrogram(audio)
        print(f"  - Mel-spectrogram shape: {mel_spec.shape}")
        
        # Preprocess for model
        tensor = processor.preprocess_for_model(audio)
        print(f"  - Model input tensor shape: {tensor.shape}")
        
        # Plot the processing steps
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        
        # Original audio
        axes[0, 0].plot(t, audio)
        axes[0, 0].set_title('Original Audio')
        axes[0, 0].set_xlabel('Time (s)')
        axes[0, 0].set_ylabel('Amplitude')
        axes[0, 0].grid(True)
        
        # Mel-spectrogram
        im = axes[0, 1].imshow(mel_spec, aspect='auto', origin='lower')
        axes[0, 1].set_title('Mel-Spectrogram')
        axes[0, 1].set_xlabel('Time Frames')
        axes[0, 1].set_ylabel('Mel Frequency Bins')
        plt.colorbar(im, ax=axes[0, 1])
        
        # Normalized mel-spectrogram
        axes[1, 0].imshow(mel_spec, aspect='auto', origin='lower', cmap='viridis')
        axes[1, 0].set_title('Normalized Mel-Spectrogram')
        axes[1, 0].set_xlabel('Time Frames')
        axes[1, 0].set_ylabel('Mel Frequency Bins')
        
        # Tensor visualization
        tensor_np = tensor.squeeze().numpy()
        axes[1, 1].imshow(tensor_np, aspect='auto', origin='lower', cmap='viridis')
        axes[1, 1].set_title('Model Input Tensor')
        axes[1, 1].set_xlabel('Time Frames')
        axes[1, 1].set_ylabel('Mel Frequency Bins')
        
        plt.tight_layout()
        plt.savefig('audio_processing_demo.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        print("✓ Audio processing demo completed")
        print("  - Plot saved as 'audio_processing_demo.png'")
        
    except Exception as e:
        print(f"Error in audio processing demo: {e}")

def demo_prediction():
    """Demonstrate prediction capabilities."""
    print("\n" + "="*50)
    print("PREDICTION DEMO")
    print("="*50)
    
    if not check_model_exists():
        return
    
    try:
        from predict import DigitPredictor
        from audio_utils import AudioProcessor
        
        # Initialize predictor
        predictor = DigitPredictor('digit_classifier.pth')
        
        # Create dummy audio for demonstration
        processor = AudioProcessor()
        sample_rate = 8000
        duration = 1.0
        t = np.linspace(0, duration, int(sample_rate * duration))
        
        # Generate different tones to simulate different digits
        test_audios = []
        for i in range(3):
            frequency = 400 + i * 100  # Different frequencies
            audio = 0.3 * np.sin(2 * np.pi * frequency * t)
            audio += 0.05 * np.random.randn(len(audio))
            test_audios.append(audio)
        
        print("Testing predictions with synthetic audio...")
        
        for i, audio in enumerate(test_audios):
            predicted_digit, probabilities, inference_time = predictor.predict_audio(audio)
            
            print(f"\nTest {i+1}:")
            print(f"  Predicted digit: {predicted_digit}")
            print(f"  Confidence: {np.max(probabilities):.3f}")
            print(f"  Inference time: {inference_time*1000:.1f}ms")
            print(f"  Top 3 predictions:")
            
            # Get top 3 predictions
            top_indices = np.argsort(probabilities)[-3:][::-1]
            for idx in top_indices:
                print(f"    {idx}: {probabilities[idx]:.3f}")
        
        print("\n✓ Prediction demo completed")
        
    except Exception as e:
        print(f"Error in prediction demo: {e}")

def demo_live_mode():
    """Demonstrate live microphone mode."""
    print("\n" + "="*50)
    print("LIVE MICROPHONE DEMO")
    print("="*50)
    
    if not check_model_exists():
        return
    
    try:
        import pyaudio
    except ImportError:
        print("❌ PyAudio not available. Live microphone demo skipped.")
        print("Install PyAudio for live microphone support:")
        print("  pip install pyaudio")
        print("  (On Windows: pip install pipwin && pipwin install pyaudio)")
        return
    
    try:
        from predict import DigitPredictor
        
        predictor = DigitPredictor('digit_classifier.pth')
        
        print("Live microphone mode ready!")
        print("Instructions:")
        print("1. Press Enter when ready to record")
        print("2. Speak a digit (0-9) clearly")
        print("3. Wait for prediction")
        print("4. Press Ctrl+C to exit")
        print("\nStarting in 3 seconds...")
        time.sleep(3)
        
        # This will start the live mode
        predictor.predict_live(duration=1.0, threshold=0.3)
        
    except Exception as e:
        print(f"Error in live microphone demo: {e}")

def interactive_menu():
    """Interactive menu for demos."""
    while True:
        print("\n" + "="*50)
        print("DIGIT CLASSIFICATION DEMO MENU")
        print("="*50)
        print("1. Dataset Information")
        print("2. Model Information")
        print("3. Audio Processing Demo")
        print("4. Prediction Demo")
        print("5. Live Microphone Demo")
        print("6. Run All Demos")
        print("0. Exit")
        
        choice = input("\nEnter your choice (0-6): ").strip()
        
        if choice == '0':
            print("Goodbye!")
            break
        elif choice == '1':
            demo_dataset_info()
        elif choice == '2':
            demo_model_info()
        elif choice == '3':
            demo_audio_processing()
        elif choice == '4':
            demo_prediction()
        elif choice == '5':
            demo_live_mode()
        elif choice == '6':
            demo_dataset_info()
            demo_model_info()
            demo_audio_processing()
            demo_prediction()
            demo_live_mode()
        else:
            print("Invalid choice. Please try again.")

def main():
    """Main demo function."""
    print("🎤 Digit Classification from Audio - Demo")
    print("="*50)
    
    # Check if we're in the right directory
    if not os.path.exists('llm-coding-challenge-audio.md'):
        print("❌ Please run this script from the project directory")
        return
    
    # Check dependencies
    try:
        import torch
        import librosa
        import numpy as np
        print("✓ Core dependencies available")
    except ImportError as e:
        print(f"❌ Missing dependency: {e}")
        print("Please install requirements: pip install -r requirements.txt")
        return
    
    # Run interactive menu
    interactive_menu()

if __name__ == "__main__":
    main()
