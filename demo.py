#!/usr/bin/env python3
"""
Comprehensive demo script for Audio Digit Classification project.
Showcases model testing, live prediction, and visualization capabilities.
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent / "src"))

import torch
import numpy as np
import matplotlib.pyplot as plt
import time
import argparse
from models.model import DigitClassifier, count_parameters, get_model_size_mb
from utils.audio_utils import AudioProcessor
import librosa
import soundfile as sf

class DigitClassificationDemo:
    """Demo class for showcasing the digit classification system."""
    
    def __init__(self, model_path: str = "models/checkpoints/best_model.pth"):
        """Initialize the demo."""
        self.model_path = model_path
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Load model
        self.model = self._load_model()
        self.audio_processor = AudioProcessor(
            sample_rate=8000,
            n_mels=128,
            n_fft=1024,
            hop_length=256,
            duration=1.0
        )
        
        print(f"🎯 Digit Classification Demo")
        print(f"📁 Model: {model_path}")
        print(f"🖥️  Device: {self.device}")
        print(f"📊 Parameters: {count_parameters(self.model):,}")
        print(f"💾 Model Size: {get_model_size_mb(self.model):.2f} MB")
        print("=" * 50)
    
    def _load_model(self):
        """Load the trained model."""
        if not Path(self.model_path).exists():
            raise FileNotFoundError(f"Model not found: {self.model_path}")
        
        model = DigitClassifier(n_mels=128, n_classes=10)
        checkpoint = torch.load(self.model_path, map_location=self.device)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.to(self.device)
        model.eval()
        
        return model
    
    def test_synthetic_audio(self, num_samples: int = 5):
        """Test model with synthetic audio samples."""
        print(f"\n🧪 Testing with {num_samples} synthetic samples per digit...")
        
        results = []
        for digit in range(10):
            digit_results = []
            for _ in range(num_samples):
                # Generate synthetic audio
                duration = 1.0
                sample_rate = 8000
                t = np.linspace(0, duration, int(sample_rate * duration))
                
                # Create frequency pattern for this digit
                base_freq = 200 + digit * 50
                audio = np.sin(2 * np.pi * base_freq * t) * 0.5
                audio += np.random.normal(0, 0.1, len(audio))
                
                # Predict
                audio_tensor = self.audio_processor.preprocess_for_model(audio, augment=False)
                audio_tensor = audio_tensor.to(self.device)
                
                with torch.no_grad():
                    outputs = self.model(audio_tensor)
                    probabilities = torch.softmax(outputs, dim=1)
                    predicted_digit = torch.argmax(probabilities, dim=1).item()
                    confidence = probabilities[0][predicted_digit].item()
                
                digit_results.append({
                    'predicted': predicted_digit,
                    'confidence': confidence,
                    'correct': predicted_digit == digit
                })
            
            results.append(digit_results)
        
        # Display results
        print("\n📈 Test Results:")
        print("-" * 60)
        total_correct = 0
        total_tests = 0
        
        for digit in range(10):
            correct = sum(1 for r in results[digit] if r['correct'])
            total = len(results[digit])
            accuracy = (correct / total) * 100
            avg_confidence = np.mean([r['confidence'] for r in results[digit]])
            
            total_correct += correct
            total_tests += total
            
            print(f"Digit {digit}: {correct}/{total} correct ({accuracy:.1f}%) | Avg Confidence: {avg_confidence:.3f}")
        
        overall_accuracy = (total_correct / total_tests) * 100
        print("-" * 60)
        print(f"Overall Accuracy: {overall_accuracy:.1f}% ({total_correct}/{total_tests})")
        
        return overall_accuracy
    
    def generate_audio_samples(self, output_dir: str = "demo_samples"):
        """Generate and save audio samples for each digit."""
        print(f"\n🎵 Generating audio samples in '{output_dir}'...")
        
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)
        
        for digit in range(10):
            # Generate audio
            duration = 1.0
            sample_rate = 8000
            t = np.linspace(0, duration, int(sample_rate * duration))
            
            base_freq = 200 + digit * 50
            audio = np.sin(2 * np.pi * base_freq * t) * 0.5
            audio += np.random.normal(0, 0.1, len(audio))
            
            # Save audio file
            filename = output_path / f"digit_{digit}.wav"
            sf.write(filename, audio, sample_rate)
            
            print(f"  Saved: {filename}")
        
        print(f"✅ Generated {10} audio samples")
        return output_path
    
    def visualize_predictions(self, audio_dir: str = "demo_samples"):
        """Visualize predictions for generated audio samples."""
        print(f"\n📊 Visualizing predictions...")
        
        audio_path = Path(audio_dir)
        if not audio_path.exists():
            print(f"Audio directory not found: {audio_dir}")
            return
        
        # Create subplot
        fig, axes = plt.subplots(2, 5, figsize=(15, 8))
        fig.suptitle('Digit Classification Predictions', fontsize=16)
        
        for digit in range(10):
            row, col = digit // 5, digit % 5
            ax = axes[row, col]
            
            # Load audio
            audio_file = audio_path / f"digit_{digit}.wav"
            if not audio_file.exists():
                continue
            
            audio, sr = librosa.load(audio_file, sr=8000)
            
            # Make prediction
            audio_tensor = self.audio_processor.preprocess_for_model(audio, augment=False)
            audio_tensor = audio_tensor.to(self.device)
            
            with torch.no_grad():
                outputs = self.model(audio_tensor)
                probabilities = torch.softmax(outputs, dim=1)
                predicted_digit = torch.argmax(probabilities, dim=1).item()
                confidence = probabilities[0][predicted_digit].item()
            
            # Plot waveform
            time_axis = np.linspace(0, len(audio) / sr, len(audio))
            ax.plot(time_axis, audio, 'b-', alpha=0.7)
            ax.set_title(f'Digit {digit} → Predicted {predicted_digit}\nConfidence: {confidence:.3f}')
            ax.set_xlabel('Time (s)')
            ax.set_ylabel('Amplitude')
            ax.grid(True, alpha=0.3)
            
            # Color code based on correctness
            if predicted_digit == digit:
                ax.set_facecolor('lightgreen')
            else:
                ax.set_facecolor('lightcoral')
        
        plt.tight_layout()
        plt.savefig('demo_predictions.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        print("✅ Visualization saved as 'demo_predictions.png'")
    
    def benchmark_inference(self, num_runs: int = 100):
        """Benchmark inference speed."""
        print(f"\n⚡ Benchmarking inference speed ({num_runs} runs)...")
        
        # Generate test audio
        duration = 1.0
        sample_rate = 8000
        t = np.linspace(0, duration, int(sample_rate * duration))
        audio = np.sin(2 * np.pi * 500 * t) * 0.5
        audio += np.random.normal(0, 0.1, len(audio))
        
        # Preprocess once
        audio_tensor = self.audio_processor.preprocess_for_model(audio, augment=False)
        audio_tensor = audio_tensor.to(self.device)
        
        # Warm up
        for _ in range(10):
            with torch.no_grad():
                _ = self.model(audio_tensor)
        
        # Benchmark
        times = []
        for _ in range(num_runs):
            start_time = time.time()
            with torch.no_grad():
                _ = self.model(audio_tensor)
            torch.cuda.synchronize() if torch.cuda.is_available() else None
            end_time = time.time()
            times.append((end_time - start_time) * 1000)  # Convert to ms
        
        avg_time = np.mean(times)
        std_time = np.std(times)
        min_time = np.min(times)
        max_time = np.max(times)
        
        print(f"📊 Inference Speed Results:")
        print(f"  Average: {avg_time:.2f} ms")
        print(f"  Std Dev: {std_time:.2f} ms")
        print(f"  Min: {min_time:.2f} ms")
        print(f"  Max: {max_time:.2f} ms")
        print(f"  Throughput: {1000/avg_time:.1f} predictions/second")
        
        return avg_time
    
    def run_full_demo(self):
        """Run the complete demo."""
        print("🚀 Starting Full Demo...")
        
        # Test with synthetic audio
        accuracy = self.test_synthetic_audio(num_samples=3)
        
        # Generate audio samples
        audio_dir = self.generate_audio_samples()
        
        # Visualize predictions
        self.visualize_predictions(str(audio_dir))
        
        # Benchmark inference
        avg_inference_time = self.benchmark_inference()
        
        # Summary
        print("\n" + "=" * 50)
        print("🎉 Demo Summary:")
        print(f"  ✅ Model Accuracy: {accuracy:.1f}%")
        print(f"  ⚡ Avg Inference Time: {avg_inference_time:.2f} ms")
        print(f"  📁 Audio Samples: {audio_dir}")
        print(f"  📊 Visualization: demo_predictions.png")
        print("=" * 50)
        
        return accuracy > 90  # Success if >90% accuracy

def main():
    """Main demo function."""
    parser = argparse.ArgumentParser(description='Digit Classification Demo')
    parser.add_argument('--model', type=str, default='models/checkpoints/best_model.pth',
                       help='Path to trained model')
    parser.add_argument('--test-only', action='store_true', help='Run only the test')
    parser.add_argument('--benchmark-only', action='store_true', help='Run only the benchmark')
    parser.add_argument('--visualize-only', action='store_true', help='Run only visualization')
    
    args = parser.parse_args()
    
    try:
        demo = DigitClassificationDemo(args.model)
        
        if args.test_only:
            demo.test_synthetic_audio()
        elif args.benchmark_only:
            demo.benchmark_inference()
        elif args.visualize_only:
            demo.generate_audio_samples()
            demo.visualize_predictions()
        else:
            success = demo.run_full_demo()
            if success:
                print("\n🎊 Demo completed successfully!")
            else:
                print("\n⚠ Demo completed with some issues.")
    
    except Exception as e:
        print(f"❌ Demo failed: {e}")
        return False
    
    return True

if __name__ == "__main__":
    main()
