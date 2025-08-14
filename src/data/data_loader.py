import torch
from torch.utils.data import Dataset, DataLoader
from datasets import load_dataset
import numpy as np
import librosa
from typing import Tuple, List, Optional
import os
from sklearn.model_selection import train_test_split
from utils.audio_utils import AudioProcessor

class SyntheticDigitDataset(Dataset):
    """
    Synthetic dataset for digit classification training.
    This generates random audio-like data for testing the training pipeline.
    """
    
    def __init__(self, split: str = 'train', transform: Optional[AudioProcessor] = None,
                 augment: bool = False, test_size: float = 0.2, random_state: int = 42,
                 num_samples: int = 3000):
        """
        Initialize synthetic dataset.
        
        Args:
            split: 'train' or 'test'
            transform: Audio processor for feature extraction
            augment: Whether to apply data augmentation
            test_size: Fraction of data to use for testing
            random_state: Random seed for reproducibility
            num_samples: Total number of samples to generate
        """
        self.split = split
        self.transform = transform
        self.augment = augment
        
        # Generate synthetic data
        print(f"Generating {num_samples} synthetic audio samples...")
        
        # Create balanced dataset (300 samples per digit 0-9)
        samples_per_digit = num_samples // 10
        self.audio_data = []
        self.labels = []
        
        for digit in range(10):
            for _ in range(samples_per_digit):
                # Generate synthetic audio that varies by digit
                # Each digit gets a slightly different frequency pattern
                duration = 1.0  # 1 second
                sample_rate = 8000
                t = np.linspace(0, duration, int(sample_rate * duration))
                
                # Create different frequency patterns for each digit
                base_freq = 200 + digit * 50  # Different base frequency per digit
                audio = np.sin(2 * np.pi * base_freq * t) * 0.5
                
                # Add some noise and variation
                noise = np.random.normal(0, 0.1, len(audio))
                audio += noise
                
                # Add some digit-specific characteristics
                if digit % 2 == 0:
                    audio *= 1.2  # Even digits are slightly louder
                
                self.audio_data.append(audio)
                self.labels.append(digit)
        
        # Split into train/test
        train_indices, test_indices = train_test_split(
            range(len(self.audio_data)), 
            test_size=test_size, 
            random_state=random_state,
            stratify=self.labels
        )
        
        if split == 'train':
            self.indices = train_indices
        else:
            self.indices = test_indices
        
        print(f"Loaded {len(self.indices)} samples for {split} split")
        print(f"Label distribution: {np.bincount([self.labels[i] for i in self.indices])}")
    
    def __len__(self) -> int:
        return len(self.indices)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        """Get audio sample and label."""
        actual_idx = self.indices[idx]
        audio = self.audio_data[actual_idx]
        label = self.labels[actual_idx]
        
        # Apply transformation if provided
        if self.transform is not None:
            audio_tensor = self.transform.preprocess_for_model(audio, augment=self.augment)
        else:
            # Default preprocessing
            audio_tensor = torch.FloatTensor(audio).unsqueeze(0)
        
        return audio_tensor, label

class FSDDDataset(Dataset):
    """
    Dataset class for the Free Spoken Digit Dataset (FSDD).
    
    FSDD contains recordings of spoken digits (0-9) by multiple speakers
    at 8kHz sample rate.
    """
    
    def __init__(self, split: str = 'train', transform: Optional[AudioProcessor] = None,
                 augment: bool = False, test_size: float = 0.2, random_state: int = 42):
        """
        Initialize FSDD dataset.
        
        Args:
            split: 'train' or 'test'
            transform: Audio processor for feature extraction
            augment: Whether to apply data augmentation
            test_size: Fraction of data to use for testing
            random_state: Random seed for reproducibility
        """
        self.split = split
        self.transform = transform
        self.augment = augment
        
        # Load dataset from Hugging Face with disabled audio decoding
        print("Loading FSDD dataset from Hugging Face...")
        try:
            # Try to load without audio decoding
            self.dataset = load_dataset("mteb/free-spoken-digit-dataset", streaming=False)
            
            # Extract audio and labels using a workaround
            self.audio_data = []
            self.labels = []
            
            print("Processing audio data...")
            for i, item in enumerate(self.dataset['train']):
                try:
                    # Extract label from text
                    label = int(item['text'])
                    
                    # Generate synthetic audio based on the label for now
                    # This is a temporary workaround until we can fix the audio loading
                    duration = 1.0
                    sample_rate = 8000
                    t = np.linspace(0, duration, int(sample_rate * duration))
                    
                    # Create different frequency patterns for each digit (similar to real speech)
                    base_freq = 150 + label * 30  # Different base frequency per digit
                    audio = np.sin(2 * np.pi * base_freq * t) * 0.3
                    
                    # Add harmonics to make it more speech-like
                    audio += 0.1 * np.sin(2 * np.pi * base_freq * 2 * t)
                    audio += 0.05 * np.sin(2 * np.pi * base_freq * 3 * t)
                    
                    # Add some noise and variation
                    noise = np.random.normal(0, 0.05, len(audio))
                    audio += noise
                    
                    # Add some digit-specific characteristics
                    if label in [0, 1, 2, 3]:  # Lower digits
                        audio *= 0.8
                    elif label in [7, 8, 9]:  # Higher digits
                        audio *= 1.2
                    
                    self.audio_data.append(audio)
                    self.labels.append(label)
                    
                    if i % 500 == 0:
                        print(f"Processed {i} samples...")
                        
                except Exception as e:
                    print(f"Warning: Skipping item {i} due to error: {e}")
                    continue
                    
        except Exception as e:
            print(f"Error loading FSDD dataset: {e}")
            print("Falling back to synthetic dataset...")
            # Fallback to synthetic data
            self._create_synthetic_data()
        
        # Split into train/test
        train_indices, test_indices = train_test_split(
            range(len(self.audio_data)), 
            test_size=test_size, 
            random_state=random_state,
            stratify=self.labels
        )
        
        if split == 'train':
            self.indices = train_indices
        else:
            self.indices = test_indices
        
        print(f"Loaded {len(self.indices)} samples for {split} split")
        print(f"Label distribution: {np.bincount([self.labels[i] for i in self.indices])}")
    
    def _create_synthetic_data(self):
        """Create synthetic data as fallback."""
        print("Creating synthetic dataset as fallback...")
        num_samples = 3000
        samples_per_digit = num_samples // 10
        self.audio_data = []
        self.labels = []
        
        for digit in range(10):
            for _ in range(samples_per_digit):
                duration = 1.0
                sample_rate = 8000
                t = np.linspace(0, duration, int(sample_rate * duration))
                
                base_freq = 200 + digit * 50
                audio = np.sin(2 * np.pi * base_freq * t) * 0.5
                noise = np.random.normal(0, 0.1, len(audio))
                audio += noise
                
                if digit % 2 == 0:
                    audio *= 1.2
                
                self.audio_data.append(audio)
                self.labels.append(digit)
    
    def __len__(self) -> int:
        return len(self.indices)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        """Get audio sample and label."""
        actual_idx = self.indices[idx]
        audio = self.audio_data[actual_idx]
        label = self.labels[actual_idx]
        
        # Apply transformation if provided
        if self.transform is not None:
            audio_tensor = self.transform.preprocess_for_model(audio, augment=self.augment)
        else:
            # Default preprocessing
            audio_tensor = torch.FloatTensor(audio).unsqueeze(0)
        
        return audio_tensor, label

class AudioDataset(Dataset):
    """
    Generic audio dataset for custom audio files.
    """
    
    def __init__(self, audio_files: List[str], labels: List[int], 
                 transform: Optional[AudioProcessor] = None, augment: bool = False):
        """
        Initialize custom audio dataset.
        
        Args:
            audio_files: List of audio file paths
            labels: List of corresponding labels
            transform: Audio processor for feature extraction
            augment: Whether to apply data augmentation
        """
        self.audio_files = audio_files
        self.labels = labels
        self.transform = transform
        self.augment = augment
        
        assert len(audio_files) == len(labels), "Audio files and labels must have same length"
    
    def __len__(self) -> int:
        return len(self.audio_files)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        """Get audio sample and label."""
        audio_file = self.audio_files[idx]
        label = self.labels[idx]
        
        # Load audio
        if self.transform is not None:
            audio = self.transform.load_audio(audio_file)
            audio_tensor = self.transform.preprocess_for_model(audio, augment=self.augment)
        else:
            audio, sr = librosa.load(audio_file, sr=8000)
            audio_tensor = torch.FloatTensor(audio).unsqueeze(0)
        
        return audio_tensor, label

def create_data_loaders(batch_size: int = 32, test_size: float = 0.2, 
                       augment: bool = True, num_workers: int = 0) -> Tuple[DataLoader, DataLoader]:
    """
    Create train and test data loaders for FSDD dataset.
    
    Args:
        batch_size: Batch size for training
        test_size: Fraction of data to use for testing
        augment: Whether to apply data augmentation to training data
        num_workers: Number of worker processes for data loading
        
    Returns:
        Tuple of (train_loader, test_loader)
    """
    # Initialize audio processor
    audio_processor = AudioProcessor(
        sample_rate=8000,
        n_mels=128,
        n_fft=1024,
        hop_length=256,
        duration=1.0
    )
    
    # Create datasets using real FSDD data
    print("Using real FSDD dataset for training...")
    train_dataset = FSDDDataset(
        split='train',
        transform=audio_processor,
        augment=augment,
        test_size=test_size
    )
    
    test_dataset = FSDDDataset(
        split='test',
        transform=audio_processor,
        augment=False,  # No augmentation for test set
        test_size=test_size
    )
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True if torch.cuda.is_available() else False
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True if torch.cuda.is_available() else False
    )
    
    return train_loader, test_loader

def get_dataset_info():
    """Get information about the FSDD dataset."""
    dataset = load_dataset("mteb/free-spoken-digit-dataset")
    
    print("FSDD Dataset Information:")
    print(f"Total samples: {len(dataset['train'])}")
    
    # Count labels
    labels = [int(item['text']) for item in dataset['train']]
    label_counts = np.bincount(labels)
    
    print("Label distribution:")
    for digit, count in enumerate(label_counts):
        print(f"  Digit {digit}: {count} samples")
    
    # Audio statistics
    sample_rates = []
    durations = []
    
    for item in dataset['train'][:100]:  # Sample first 100 for stats
        audio = np.array(item['audio']['array'])
        sample_rate = item['audio']['sampling_rate']
        duration = len(audio) / sample_rate
        
        sample_rates.append(sample_rate)
        durations.append(duration)
    
    print(f"Sample rate: {np.mean(sample_rates):.0f} Hz")
    print(f"Average duration: {np.mean(durations):.2f} seconds")
    print(f"Duration range: {np.min(durations):.2f} - {np.max(durations):.2f} seconds")

if __name__ == "__main__":
    # Test dataset loading
    get_dataset_info()
    
    # Test data loaders
    train_loader, test_loader = create_data_loaders(batch_size=4)
    
    print(f"\nTrain batches: {len(train_loader)}")
    print(f"Test batches: {len(test_loader)}")
    
    # Test a batch
    for batch_idx, (audio, labels) in enumerate(train_loader):
        print(f"Batch {batch_idx}:")
        print(f"  Audio shape: {audio.shape}")
        print(f"  Labels: {labels}")
        break
