#!/usr/bin/env python3
"""
Basic usage example for Audio Digit Classification.

This example demonstrates how to:
1. Load a trained model
2. Process audio files
3. Make predictions
4. Handle live audio input
"""

import sys
import os
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

import torch
import numpy as np
from src.models import DigitClassifier
from src.utils import AudioProcessor
from src.config import AUDIO_CONFIG, MODEL_CONFIG

def load_model(model_path: str) -> DigitClassifier:
    """Load a trained model from checkpoint."""
    model = DigitClassifier(
        input_channels=MODEL_CONFIG["input_channels"],
        num_classes=MODEL_CONFIG["num_classes"],
        dropout_rate=MODEL_CONFIG["dropout_rate"],
        use_batch_norm=MODEL_CONFIG["use_batch_norm"]
    )
    
    checkpoint = torch.load(model_path, map_location='cpu')
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    return model

def predict_from_audio_file(model: DigitClassifier, audio_file: str) -> tuple:
    """Predict digit from audio file."""
    # Initialize audio processor
    processor = AudioProcessor(
        sample_rate=AUDIO_CONFIG["sample_rate"],
        n_mels=AUDIO_CONFIG["n_mels"],
        n_fft=AUDIO_CONFIG["n_fft"],
        hop_length=AUDIO_CONFIG["hop_length"],
        duration=AUDIO_CONFIG["duration"]
    )
    
    # Load and process audio
    audio = processor.load_audio(audio_file)
    features = processor.preprocess_for_model(audio)
    
    # Make prediction
    with torch.no_grad():
        output = model(features.unsqueeze(0))
        probabilities = torch.softmax(output, dim=1)
        prediction = torch.argmax(output, dim=1).item()
        confidence = probabilities.max().item()
    
    return prediction, confidence

def predict_from_audio_array(model: DigitClassifier, audio: np.ndarray) -> tuple:
    """Predict digit from audio array."""
    # Initialize audio processor
    processor = AudioProcessor(
        sample_rate=AUDIO_CONFIG["sample_rate"],
        n_mels=AUDIO_CONFIG["n_mels"],
        n_fft=AUDIO_CONFIG["n_fft"],
        hop_length=AUDIO_CONFIG["hop_length"],
        duration=AUDIO_CONFIG["duration"]
    )
    
    # Process audio
    features = processor.preprocess_for_model(audio)
    
    # Make prediction
    with torch.no_grad():
        output = model(features.unsqueeze(0))
        probabilities = torch.softmax(output, dim=1)
        prediction = torch.argmax(output, dim=1).item()
        confidence = probabilities.max().item()
    
    return prediction, confidence

def get_top_predictions(model: DigitClassifier, audio: np.ndarray, top_k: int = 3) -> list:
    """Get top-k predictions with confidence scores."""
    processor = AudioProcessor(
        sample_rate=AUDIO_CONFIG["sample_rate"],
        n_mels=AUDIO_CONFIG["n_mels"],
        n_fft=AUDIO_CONFIG["n_fft"],
        hop_length=AUDIO_CONFIG["hop_length"],
        duration=AUDIO_CONFIG["duration"]
    )
    
    features = processor.preprocess_for_model(audio)
    
    with torch.no_grad():
        output = model(features.unsqueeze(0))
        probabilities = torch.softmax(output, dim=1)
        
        # Get top-k predictions
        top_probs, top_indices = torch.topk(probabilities, top_k, dim=1)
        
        predictions = []
        for i in range(top_k):
            digit = top_indices[0][i].item()
            confidence = top_probs[0][i].item()
            predictions.append((digit, confidence))
    
    return predictions

def main():
    """Main function demonstrating basic usage."""
    print("Audio Digit Classification - Basic Usage Example")
    print("=" * 50)
    
    # Model path
    model_path = "../models/checkpoints/best_model.pth"
    
    if not os.path.exists(model_path):
        print(f"Model not found at {model_path}")
        print("Please train the model first using: python scripts/train.py")
        return
    
    # Load model
    print("Loading model...")
    model = load_model(model_path)
    print("Model loaded successfully!")
    
    # Example 1: Predict from audio file
    print("\nExample 1: Predict from audio file")
    print("-" * 30)
    
    audio_file = "example_audio.wav"  # Replace with actual audio file
    if os.path.exists(audio_file):
        prediction, confidence = predict_from_audio_file(model, audio_file)
        print(f"Audio file: {audio_file}")
        print(f"Predicted digit: {prediction}")
        print(f"Confidence: {confidence:.2f}")
    else:
        print(f"Audio file {audio_file} not found. Skipping file prediction example.")
    
    # Example 2: Predict from synthetic audio
    print("\nExample 2: Predict from synthetic audio")
    print("-" * 30)
    
    # Generate synthetic audio for digit 5
    sample_rate = AUDIO_CONFIG["sample_rate"]
    duration = AUDIO_CONFIG["duration"]
    t = np.linspace(0, duration, int(sample_rate * duration))
    
    # Create audio for digit 5 (frequency pattern)
    base_freq = 150 + 5 * 30
    audio = np.sin(2 * np.pi * base_freq * t) * 0.3
    audio += 0.1 * np.sin(2 * np.pi * base_freq * 2 * t)
    audio += 0.05 * np.sin(2 * np.pi * base_freq * 3 * t)
    audio += np.random.normal(0, 0.05, len(audio))
    
    prediction, confidence = predict_from_audio_array(model, audio)
    print(f"Synthetic audio (digit 5)")
    print(f"Predicted digit: {prediction}")
    print(f"Confidence: {confidence:.2f}")
    
    # Example 3: Get top-k predictions
    print("\nExample 3: Top-k predictions")
    print("-" * 30)
    
    top_predictions = get_top_predictions(model, audio, top_k=3)
    print("Top 3 predictions:")
    for i, (digit, conf) in enumerate(top_predictions, 1):
        print(f"  {i}. Digit {digit}: {conf:.3f}")
    
    # Example 4: Batch processing
    print("\nExample 4: Batch processing")
    print("-" * 30)
    
    # Generate multiple synthetic audio samples
    digits = [0, 1, 2, 3, 4]
    results = []
    
    for digit in digits:
        base_freq = 150 + digit * 30
        audio_sample = np.sin(2 * np.pi * base_freq * t) * 0.3
        audio_sample += 0.1 * np.sin(2 * np.pi * base_freq * 2 * t)
        audio_sample += np.random.normal(0, 0.05, len(audio_sample))
        
        pred, conf = predict_from_audio_array(model, audio_sample)
        results.append((digit, pred, conf))
    
    print("Batch prediction results:")
    print("True\tPredicted\tConfidence")
    print("-" * 30)
    for true_digit, pred_digit, conf in results:
        status = "✓" if true_digit == pred_digit else "✗"
        print(f"{true_digit}\t{pred_digit}\t\t{conf:.3f} {status}")
    
    print("\nBasic usage example completed!")

if __name__ == "__main__":
    main()
