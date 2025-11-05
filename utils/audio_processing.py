"""
Audio processing utilities for Half-Truth HAD project
"""

import numpy as np
import librosa
import soundfile as sf
from typing import Tuple, Optional, List, Dict
import torch
import torchaudio
from scipy import signal


class AudioProcessor:
    """Audio processing utilities for HAD dataset"""
    
    def __init__(self, sample_rate: int = 16000, n_fft: int = 1024, 
                 hop_length: int = 256, n_mels: int = 80):
        self.sample_rate = sample_rate
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.n_mels = n_mels
        
    def load_audio(self, file_path: str) -> np.ndarray:
        """Load audio file and normalize"""
        audio, sr = librosa.load(file_path, sr=self.sample_rate)
        return audio
    
    def save_audio(self, audio: np.ndarray, file_path: str) -> None:
        """Save audio to file"""
        sf.write(file_path, audio, self.sample_rate)
    
    def normalize_audio(self, audio: np.ndarray) -> np.ndarray:
        """Normalize audio to [-1, 1] range"""
        return audio / np.max(np.abs(audio))
    
    def trim_silence(self, audio: np.ndarray, threshold: float = 0.01) -> np.ndarray:
        """Trim silence from beginning and end"""
        # Find non-silent regions
        non_silent = np.where(np.abs(audio) > threshold)[0]
        if len(non_silent) == 0:
            return audio
        return audio[non_silent[0]:non_silent[-1]+1]
    
    def add_noise(self, audio: np.ndarray, noise_factor: float = 0.005) -> np.ndarray:
        """Add Gaussian noise to audio"""
        noise = np.random.normal(0, noise_factor, audio.shape)
        return audio + noise
    
    def time_shift(self, audio: np.ndarray, shift_max: float = 0.2) -> np.ndarray:
        """Random time shift augmentation"""
        shift = np.random.randint(-int(shift_max * self.sample_rate), 
                                 int(shift_max * self.sample_rate))
        return np.roll(audio, shift)
    
    def pitch_shift(self, audio: np.ndarray, n_steps: float = 2.0) -> np.ndarray:
        """Pitch shift augmentation"""
        return librosa.effects.pitch_shift(audio, sr=self.sample_rate, n_steps=n_steps)
    
    def speed_change(self, audio: np.ndarray, speed_factor: float = 1.1) -> np.ndarray:
        """Speed change augmentation"""
        return librosa.effects.time_stretch(audio, rate=speed_factor)


class FeatureExtractor:
    """Feature extraction for audio analysis"""
    
    def __init__(self, sample_rate: int = 16000, n_fft: int = 1024,
                 hop_length: int = 256, n_mels: int = 80):
        self.sample_rate = sample_rate
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.n_mels = n_mels
        
    def extract_mel_spectrogram(self, audio: np.ndarray) -> np.ndarray:
        """Extract mel spectrogram"""
        mel_spec = librosa.feature.melspectrogram(
            y=audio,
            sr=self.sample_rate,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            n_mels=self.n_mels
        )
        return librosa.power_to_db(mel_spec, ref=np.max)
    
    def extract_mfcc(self, audio: np.ndarray, n_mfcc: int = 13) -> np.ndarray:
        """Extract MFCC features"""
        return librosa.feature.mfcc(
            y=audio,
            sr=self.sample_rate,
            n_mfcc=n_mfcc,
            n_fft=self.n_fft,
            hop_length=self.hop_length
        )
    
    def extract_spectral_features(self, audio: np.ndarray) -> Dict[str, np.ndarray]:
        """Extract various spectral features"""
        features = {}
        
        # Spectral centroid
        features['spectral_centroid'] = librosa.feature.spectral_centroid(
            y=audio, sr=self.sample_rate, hop_length=self.hop_length
        )[0]
        
        # Spectral rolloff
        features['spectral_rolloff'] = librosa.feature.spectral_rolloff(
            y=audio, sr=self.sample_rate, hop_length=self.hop_length
        )[0]
        
        # Zero crossing rate
        features['zcr'] = librosa.feature.zero_crossing_rate(
            audio, hop_length=self.hop_length
        )[0]
        
        # RMS energy
        features['rms'] = librosa.feature.rms(
            y=audio, hop_length=self.hop_length
        )[0]
        
        return features
    
    def extract_chroma(self, audio: np.ndarray) -> np.ndarray:
        """Extract chroma features"""
        return librosa.feature.chroma_stft(
            y=audio, sr=self.sample_rate, hop_length=self.hop_length
        )
    
    def extract_tonnetz(self, audio: np.ndarray) -> np.ndarray:
        """Extract tonnetz features"""
        return librosa.feature.tonnetz(
            y=audio, sr=self.sample_rate
        )
    
    def extract_all_features(self, audio: np.ndarray) -> Dict[str, np.ndarray]:
        """Extract all available features"""
        features = {}
        
        # Basic features
        features['mel_spectrogram'] = self.extract_mel_spectrogram(audio)
        features['mfcc'] = self.extract_mfcc(audio)
        features['chroma'] = self.extract_chroma(audio)
        features['tonnetz'] = self.extract_tonnetz(audio)
        
        # Spectral features
        spectral_features = self.extract_spectral_features(audio)
        features.update(spectral_features)
        
        return features


class AudioAugmentation:
    """Audio augmentation techniques for training"""
    
    def __init__(self, sample_rate: int = 16000):
        self.sample_rate = sample_rate
        
    def mixup(self, audio1: np.ndarray, audio2: np.ndarray, 
              alpha: float = 0.2) -> Tuple[np.ndarray, float]:
        """Mixup augmentation"""
        lam = np.random.beta(alpha, alpha)
        mixed_audio = lam * audio1 + (1 - lam) * audio2
        return mixed_audio, lam
    
    def cutmix(self, audio1: np.ndarray, audio2: np.ndarray, 
               cut_ratio: float = 0.5) -> np.ndarray:
        """CutMix augmentation"""
        cut_length = int(len(audio1) * cut_ratio)
        cut_start = np.random.randint(0, len(audio1) - cut_length)
        
        mixed_audio = audio1.copy()
        mixed_audio[cut_start:cut_start + cut_length] = audio2[cut_start:cut_start + cut_length]
        
        return mixed_audio
    
    def spec_augment(self, mel_spec: np.ndarray, 
                    time_mask_param: int = 10,
                    freq_mask_param: int = 4) -> np.ndarray:
        """Spectrogram augmentation"""
        # Time masking
        if time_mask_param > 0:
            tau = mel_spec.shape[1]
            t = np.random.randint(0, time_mask_param)
            t0 = np.random.randint(0, tau - t)
            mel_spec[:, t0:t0+t] = 0
        
        # Frequency masking
        if freq_mask_param > 0:
            nu = mel_spec.shape[0]
            f = np.random.randint(0, freq_mask_param)
            f0 = np.random.randint(0, nu - f)
            mel_spec[f0:f0+f, :] = 0
        
        return mel_spec


def create_audio_segments(audio: np.ndarray, segment_length: float, 
                         overlap: float = 0.5, sample_rate: int = 16000) -> List[np.ndarray]:
    """Create overlapping audio segments"""
    segment_samples = int(segment_length * sample_rate)
    hop_samples = int(segment_samples * (1 - overlap))
    
    segments = []
    for start in range(0, len(audio) - segment_samples + 1, hop_samples):
        segment = audio[start:start + segment_samples]
        segments.append(segment)
    
    return segments


def align_audio_to_text(audio: np.ndarray, text: str, 
                       sample_rate: int = 16000) -> Dict[str, Tuple[int, int]]:
    """Simple alignment between audio and text (placeholder)"""
    # This is a simplified version - in practice, you'd use forced alignment
    words = text.split()
    word_duration = len(audio) / len(words) / sample_rate
    
    alignment = {}
    for i, word in enumerate(words):
        start_time = i * word_duration
        end_time = (i + 1) * word_duration
        alignment[word] = (int(start_time * sample_rate), int(end_time * sample_rate))
    
    return alignment


def calculate_audio_quality_metrics(audio: np.ndarray, sample_rate: int = 16000) -> Dict[str, float]:
    """Calculate audio quality metrics"""
    metrics = {}
    
    # Signal-to-noise ratio
    signal_power = np.mean(audio ** 2)
    noise_power = np.var(audio - np.mean(audio))
    metrics['snr'] = 10 * np.log10(signal_power / noise_power) if noise_power > 0 else float('inf')
    
    # Dynamic range
    metrics['dynamic_range'] = 20 * np.log10(np.max(np.abs(audio)) / (np.mean(np.abs(audio)) + 1e-8))
    
    # Zero crossing rate
    zcr = np.mean(librosa.feature.zero_crossing_rate(audio)[0])
    metrics['zcr'] = zcr
    
    # Spectral centroid
    spectral_centroid = np.mean(librosa.feature.spectral_centroid(y=audio, sr=sample_rate)[0])
    metrics['spectral_centroid'] = spectral_centroid
    
    return metrics
