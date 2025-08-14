import librosa
import numpy as np
import torch
import soundfile as sf
from typing import Tuple, Optional
import pyaudio
import wave
import threading
import queue
import time

class AudioProcessor:
    """Audio processing utilities for digit classification."""
    
    def __init__(self, sample_rate: int = 8000, n_mels: int = 128, n_fft: int = 1024, 
                 hop_length: int = 256, duration: float = 1.0):
        """
        Initialize audio processor.
        
        Args:
            sample_rate: Target sample rate (FSDD uses 8kHz)
            n_mels: Number of mel frequency bins
            n_fft: FFT window size
            hop_length: Number of samples between frames
            duration: Target audio duration in seconds
        """
        self.sample_rate = sample_rate
        self.n_mels = n_mels
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.duration = duration
        self.target_length = int(sample_rate * duration)
    
    def load_audio(self, file_path: str) -> np.ndarray:
        """Load and resample audio file."""
        audio, sr = librosa.load(file_path, sr=self.sample_rate)
        return audio
    
    def pad_or_truncate(self, audio: np.ndarray) -> np.ndarray:
        """Pad or truncate audio to target length."""
        if len(audio) > self.target_length:
            audio = audio[:self.target_length]
        elif len(audio) < self.target_length:
            audio = np.pad(audio, (0, self.target_length - len(audio)), 'constant')
        return audio
    
    def extract_mel_spectrogram(self, audio: np.ndarray) -> np.ndarray:
        """Extract mel-spectrogram features."""
        # Ensure audio is the right length
        audio = self.pad_or_truncate(audio)
        
        # Extract mel-spectrogram
        mel_spec = librosa.feature.melspectrogram(
            y=audio,
            sr=self.sample_rate,
            n_mels=self.n_mels,
            n_fft=self.n_fft,
            hop_length=self.hop_length
        )
        
        # Convert to log scale
        mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
        
        # Normalize to [0, 1]
        mel_spec_norm = (mel_spec_db - mel_spec_db.min()) / (mel_spec_db.max() - mel_spec_db.min() + 1e-8)
        
        return mel_spec_norm
    
    def augment_audio(self, audio: np.ndarray) -> np.ndarray:
        """Apply data augmentation to audio."""
        # Random pitch shift
        if np.random.random() > 0.5:
            steps = np.random.uniform(-2, 2)
            audio = librosa.effects.pitch_shift(audio, sr=self.sample_rate, n_steps=steps)
        
        # Random time stretch
        if np.random.random() > 0.5:
            rate = np.random.uniform(0.8, 1.2)
            audio = librosa.effects.time_stretch(audio, rate=rate)
        
        return audio
    
    def preprocess_for_model(self, audio: np.ndarray, augment: bool = False) -> torch.Tensor:
        """Complete preprocessing pipeline for model input."""
        if augment:
            audio = self.augment_audio(audio)
        
        mel_spec = self.extract_mel_spectrogram(audio)
        
        # Convert to tensor and add channel dimension
        tensor = torch.FloatTensor(mel_spec).unsqueeze(0)  # (1, n_mels, time)
        
        return tensor

class LiveAudioCapture:
    """Real-time audio capture for live digit classification."""
    
    def __init__(self, sample_rate: int = 8000, chunk_size: int = 1024, 
                 duration: float = 1.0, channels: int = 1):
        self.sample_rate = sample_rate
        self.chunk_size = chunk_size
        self.duration = duration
        self.channels = channels
        self.audio = pyaudio.PyAudio()
        self.stream = None
        self.audio_queue = queue.Queue()
        self.is_recording = False
        
    def start_stream(self):
        """Start audio stream."""
        self.stream = self.audio.open(
            format=pyaudio.paFloat32,
            channels=self.channels,
            rate=self.sample_rate,
            input=True,
            frames_per_buffer=self.chunk_size,
            stream_callback=self._audio_callback
        )
        self.stream.start_stream()
        self.is_recording = True
    
    def _audio_callback(self, in_data, frame_count, time_info, status):
        """Callback for audio stream."""
        if self.is_recording:
            audio_data = np.frombuffer(in_data, dtype=np.float32)
            self.audio_queue.put(audio_data)
        return (in_data, pyaudio.paContinue)
    
    def get_audio_chunk(self, timeout: float = 1.0) -> Optional[np.ndarray]:
        """Get audio chunk from queue."""
        try:
            return self.audio_queue.get(timeout=timeout)
        except queue.Empty:
            return None
    
    def stop_stream(self):
        """Stop audio stream."""
        self.is_recording = False
        if self.stream:
            self.stream.stop_stream()
            self.stream.close()
        self.audio.terminate()
    
    def record_audio(self, duration: float = None) -> np.ndarray:
        """Record audio for specified duration."""
        if duration is None:
            duration = self.duration
        
        if not self.is_recording:
            self.start_stream()
        
        # Collect audio chunks
        audio_chunks = []
        target_samples = int(self.sample_rate * duration)
        collected_samples = 0
        
        while collected_samples < target_samples:
            chunk = self.get_audio_chunk()
            if chunk is not None:
                audio_chunks.append(chunk)
                collected_samples += len(chunk)
        
        # Concatenate chunks
        audio = np.concatenate(audio_chunks)
        return audio[:target_samples]

def save_audio(audio: np.ndarray, file_path: str, sample_rate: int = 8000):
    """Save audio to WAV file."""
    sf.write(file_path, audio, sample_rate)

def load_audio_file(file_path: str, sample_rate: int = 8000) -> np.ndarray:
    """Load audio file with specified sample rate."""
    audio, sr = librosa.load(file_path, sr=sample_rate)
    return audio
