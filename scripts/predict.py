import torch
import torch.nn.functional as F
import numpy as np
import argparse
import time
import os
from typing import Tuple, Optional

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from models.model import DigitClassifier
from utils.audio_utils import AudioProcessor
import matplotlib.pyplot as plt
import librosa

class DigitPredictor:
    """Class for making digit predictions from audio."""
    
    def __init__(self, model_path: str, device: str = 'cuda' if torch.cuda.is_available() else 'cpu'):
        """
        Initialize predictor.
        
        Args:
            model_path: Path to trained model
            device: Device to run inference on
        """
        self.device = device
        self.audio_processor = AudioProcessor(
            sample_rate=8000,
            n_mels=128,
            n_fft=1024,
            hop_length=256,
            duration=1.0
        )
        
        # Load model
        self.model = self._load_model(model_path)
        self.model.eval()
        
        print(f"Model loaded from {model_path}")
        print(f"Running on device: {device}")
    
    def _load_model(self, model_path: str) -> DigitClassifier:
        """Load trained model."""
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found: {model_path}")
        
        # Create model instance
        model = DigitClassifier(n_mels=128, n_classes=10)
        
        # Load checkpoint
        checkpoint = torch.load(model_path, map_location=self.device)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.to(self.device)
        
        return model
    
    def predict_audio(self, audio: np.ndarray) -> Tuple[int, np.ndarray, float]:
        """
        Predict digit from audio.
        
        Args:
            audio: Audio array
            
        Returns:
            Tuple of (predicted_digit, probabilities, inference_time)
        """
        start_time = time.time()
        
        # Preprocess audio
        audio_tensor = self.audio_processor.preprocess_for_model(audio, augment=False)
        audio_tensor = audio_tensor.to(self.device)
        
        # Make prediction
        with torch.no_grad():
            outputs = self.model(audio_tensor)
            probabilities = F.softmax(outputs, dim=1)
            predicted_digit = torch.argmax(probabilities, dim=1).item()
        
        inference_time = time.time() - start_time
        
        return predicted_digit, probabilities.cpu().numpy()[0], inference_time
    
    def predict_file(self, audio_path: str) -> Tuple[int, np.ndarray, float]:
        """
        Predict digit from audio file.
        
        Args:
            audio_path: Path to audio file
            
        Returns:
            Tuple of (predicted_digit, probabilities, inference_time)
        """
        # Load audio
        audio = self.audio_processor.load_audio(audio_path)
        
        return self.predict_audio(audio)
    
    def predict_live(self, duration: float = 1.0, threshold: float = 0.5) -> Optional[Tuple[int, np.ndarray]]:
        """
        Predict digit from live microphone input.
        
        Args:
            duration: Recording duration in seconds
            threshold: Confidence threshold for prediction
            
        Returns:
            Tuple of (predicted_digit, probabilities) if confident, None otherwise
        """
        # Initialize audio capture
        capture = LiveAudioCapture(sample_rate=8000, duration=duration)
        
        try:
            print(f"Recording {duration} seconds of audio...")
            audio = capture.record_audio(duration)
            
            # Make prediction
            predicted_digit, probabilities, inference_time = self.predict_audio(audio)
            confidence = np.max(probabilities)
            
            print(f"Inference time: {inference_time*1000:.1f}ms")
            print(f"Confidence: {confidence:.3f}")
            
            if confidence > threshold:
                return predicted_digit, probabilities
            else:
                print(f"Low confidence ({confidence:.3f}), prediction rejected")
                return None
                
        finally:
            capture.stop_stream()
    
    def plot_prediction(self, audio: np.ndarray, predicted_digit: int, 
                       probabilities: np.ndarray, save_path: Optional[str] = None):
        """Plot audio waveform and prediction results."""
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))
        
        # Plot waveform
        time_axis = np.linspace(0, len(audio) / 8000, len(audio))
        ax1.plot(time_axis, audio)
        ax1.set_title(f'Predicted Digit: {predicted_digit}')
        ax1.set_xlabel('Time (s)')
        ax1.set_ylabel('Amplitude')
        ax1.grid(True)
        
        # Plot probabilities
        digits = range(10)
        bars = ax2.bar(digits, probabilities)
        ax2.set_title('Prediction Probabilities')
        ax2.set_xlabel('Digit')
        ax2.set_ylabel('Probability')
        ax2.set_xticks(digits)
        ax2.set_ylim(0, 1)
        
        # Highlight predicted digit
        bars[predicted_digit].set_color('red')
        
        # Add probability values on bars
        for i, (bar, prob) in enumerate(zip(bars, probabilities)):
            ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f'{prob:.3f}', ha='center', va='bottom')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()

def main():
    """Main prediction function."""
    parser = argparse.ArgumentParser(description='Digit Classification from Audio')
    parser.add_argument('--model_path', type=str, default='digit_classifier.pth',
                       help='Path to trained model')
    parser.add_argument('--audio_path', type=str, help='Path to audio file for prediction')
    parser.add_argument('--live', action='store_true', help='Use live microphone input')
    parser.add_argument('--duration', type=float, default=1.0,
                       help='Recording duration for live mode (seconds)')
    parser.add_argument('--threshold', type=float, default=0.5,
                       help='Confidence threshold for live predictions')
    parser.add_argument('--plot', action='store_true', help='Plot prediction results')
    parser.add_argument('--output', type=str, help='Output path for plots')
    
    args = parser.parse_args()
    
    # Check if model exists
    if not os.path.exists(args.model_path):
        print(f"Model not found: {args.model_path}")
        print("Please train the model first using: python train_model.py")
        return
    
    # Initialize predictor
    predictor = DigitPredictor(args.model_path)
    
    if args.live:
        print("Live microphone mode")
        print("Speak a digit (0-9) when prompted...")
        
        while True:
            try:
                input("Press Enter to record (or Ctrl+C to exit)...")
                
                result = predictor.predict_live(args.duration, args.threshold)
                
                if result is not None:
                    predicted_digit, probabilities = result
                    print(f"Predicted digit: {predicted_digit}")
                    print("Probabilities:")
                    for i, prob in enumerate(probabilities):
                        print(f"  {i}: {prob:.3f}")
                else:
                    print("No confident prediction made")
                
                print("-" * 50)
                
            except KeyboardInterrupt:
                print("\nExiting...")
                break
    
    elif args.audio_path:
        print(f"Predicting digit from file: {args.audio_path}")
        
        if not os.path.exists(args.audio_path):
            print(f"Audio file not found: {args.audio_path}")
            return
        
        # Load and predict
        predicted_digit, probabilities, inference_time = predictor.predict_file(args.audio_path)
        
        print(f"Predicted digit: {predicted_digit}")
        print(f"Inference time: {inference_time*1000:.1f}ms")
        print("Probabilities:")
        for i, prob in enumerate(probabilities):
            print(f"  {i}: {prob:.3f}")
        
        # Plot if requested
        if args.plot:
            audio = predictor.audio_processor.load_audio(args.audio_path)
            output_path = args.output if args.output else 'prediction_result.png'
            predictor.plot_prediction(audio, predicted_digit, probabilities, output_path)
    
    else:
        print("Please specify either --audio_path or --live mode")
        parser.print_help()

if __name__ == "__main__":
    main()
