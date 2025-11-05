"""
Dataset class for Half-Truth HAD project
"""

import os
import json
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from typing import Dict, List, Tuple, Optional, Union
import librosa
from .audio_processing import AudioProcessor, FeatureExtractor


class HADDataset(Dataset):
    """Dataset class for Half-Truth HAD project"""
    
    def __init__(self, data_path: str, split: str = "train", 
                 transform=None, target_transform=None,
                 feature_type: str = "mel_spectrogram",
                 max_length: float = 10.0):
        """
        Initialize HAD Dataset
        
        Args:
            data_path: Path to dataset directory
            split: Dataset split ('train', 'validation', 'test')
            transform: Transform to apply to audio
            target_transform: Transform to apply to labels
            feature_type: Type of features to extract
            max_length: Maximum audio length in seconds
        """
        self.data_path = data_path
        self.split = split
        self.transform = transform
        self.target_transform = target_transform
        self.feature_type = feature_type
        self.max_length = max_length
        
        # Initialize processors
        self.audio_processor = AudioProcessor()
        self.feature_extractor = FeatureExtractor()
        
        # Load dataset metadata
        self.metadata = self._load_metadata()
        self.samples = self._load_samples()
        
    def _load_metadata(self) -> Dict:
        """Load dataset metadata"""
        metadata_path = os.path.join(self.data_path, "metadata.json")
        if os.path.exists(metadata_path):
            with open(metadata_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        else:
            # Create default metadata if not exists
            return {
                "dataset_info": {
                    "name": "Half-Truth HAD",
                    "version": "1.0",
                    "total_samples": 0,
                    "languages": ["en"],
                    "license": "MIT"
                },
                "samples": []
            }
    
    def _load_samples(self) -> List[Dict]:
        """Load sample information"""
        samples = []
        
        # Load authentic samples
        authentic_path = os.path.join(self.data_path, self.split, "authentic")
        if os.path.exists(authentic_path):
            for filename in os.listdir(authentic_path):
                if filename.endswith('.wav'):
                    sample_id = filename.replace('.wav', '')
                    sample_info = {
                        "sample_id": sample_id,
                        "file_path": os.path.join(authentic_path, filename),
                        "label": "authentic",
                        "original_text": f"Sample text for {sample_id}",
                        "manipulated_text": None,
                        "manipulation_details": None,
                        "speaker_info": {
                            "speaker_id": f"spk_{sample_id}",
                            "gender": "unknown",
                            "age_range": "unknown",
                            "accent": "unknown"
                        }
                    }
                    samples.append(sample_info)
        
        # Load manipulated samples
        manipulated_path = os.path.join(self.data_path, self.split, "manipulated")
        if os.path.exists(manipulated_path):
            for filename in os.listdir(manipulated_path):
                if filename.endswith('.wav'):
                    sample_id = filename.replace('.wav', '')
                    sample_info = {
                        "sample_id": sample_id,
                        "file_path": os.path.join(manipulated_path, filename),
                        "label": "manipulated",
                        "original_text": f"Original text for {sample_id}",
                        "manipulated_text": f"Manipulated text for {sample_id}",
                        "manipulation_details": {
                            "replaced_words": ["word1"],
                            "replaced_with": ["word2"],
                            "start_time": 1.0,
                            "end_time": 2.0,
                            "confidence": 0.9,
                            "method": "synthetic"
                        },
                        "speaker_info": {
                            "speaker_id": f"spk_{sample_id}",
                            "gender": "unknown",
                            "age_range": "unknown",
                            "accent": "unknown"
                        }
                    }
                    samples.append(sample_info)
        
        return samples
    
    def __len__(self) -> int:
        """Return dataset size"""
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, Dict]:
        """
        Get dataset item
        
        Returns:
            features: Audio features (mel spectrogram, MFCC, etc.)
            label: Binary label (0: authentic, 1: manipulated)
            metadata: Additional information about the sample
        """
        sample = self.samples[idx]
        
        # Load audio
        audio = self.audio_processor.load_audio(sample["file_path"])
        
        # Truncate or pad to max_length
        max_samples = int(self.max_length * self.audio_processor.sample_rate)
        if len(audio) > max_samples:
            audio = audio[:max_samples]
        else:
            audio = np.pad(audio, (0, max_samples - len(audio)), mode='constant')
        
        # Extract features
        if self.feature_type == "mel_spectrogram":
            features = self.feature_extractor.extract_mel_spectrogram(audio)
        elif self.feature_type == "mfcc":
            features = self.feature_extractor.extract_mfcc(audio)
        elif self.feature_type == "raw":
            features = audio
        else:
            # Default to mel spectrogram
            features = self.feature_extractor.extract_mel_spectrogram(audio)
        
        # Convert to tensor
        if isinstance(features, np.ndarray):
            features = torch.from_numpy(features).float()
        
        # Apply transforms
        if self.transform:
            features = self.transform(features)
        
        # Get label
        label = 1 if sample["label"] == "manipulated" else 0
        if self.target_transform:
            label = self.target_transform(label)
        
        # Prepare metadata
        metadata = {
            "sample_id": sample["sample_id"],
            "file_path": sample["file_path"],
            "original_text": sample["original_text"],
            "manipulated_text": sample["manipulated_text"],
            "manipulation_details": sample["manipulation_details"],
            "speaker_info": sample["speaker_info"]
        }
        
        return features, label, metadata
    
    def get_sample_by_id(self, sample_id: str) -> Optional[Dict]:
        """Get sample by ID"""
        for sample in self.samples:
            if sample["sample_id"] == sample_id:
                return sample
        return None
    
    def get_manipulation_info(self, sample_id: str) -> Optional[Dict]:
        """Get manipulation information for a sample"""
        sample = self.get_sample_by_id(sample_id)
        if sample and sample["label"] == "manipulated":
            return sample["manipulation_details"]
        return None
    
    def get_speaker_info(self, sample_id: str) -> Optional[Dict]:
        """Get speaker information for a sample"""
        sample = self.get_sample_by_id(sample_id)
        if sample:
            return sample["speaker_info"]
        return None
    
    def get_class_distribution(self) -> Dict[str, int]:
        """Get class distribution"""
        distribution = {"authentic": 0, "manipulated": 0}
        for sample in self.samples:
            distribution[sample["label"]] += 1
        return distribution
    
    def save_metadata(self, output_path: str) -> None:
        """Save dataset metadata"""
        self.metadata["samples"] = self.samples
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(self.metadata, f, indent=2, ensure_ascii=False)


class HADDataLoader:
    """DataLoader wrapper for HAD dataset"""
    
    def __init__(self, dataset: HADDataset, batch_size: int = 32, 
                 shuffle: bool = True, num_workers: int = 4):
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.num_workers = num_workers
        
    def get_dataloader(self) -> DataLoader:
        """Get PyTorch DataLoader"""
        return DataLoader(
            self.dataset,
            batch_size=self.batch_size,
            shuffle=self.shuffle,
            num_workers=self.num_workers,
            pin_memory=True,
            drop_last=True
        )


def create_sample_data(data_path: str, num_samples: int = 100) -> None:
    """Create sample data for testing"""
    import librosa
    import soundfile as sf
    
    # Create directories
    for split in ["train", "validation", "test"]:
        for label in ["authentic", "manipulated"]:
            dir_path = os.path.join(data_path, split, label)
            os.makedirs(dir_path, exist_ok=True)
    
    # Generate sample audio files
    sample_rate = 16000
    duration = 3.0  # seconds
    
    for split in ["train", "validation", "test"]:
        for label in ["authentic", "manipulated"]:
            for i in range(num_samples // 6):  # Divide by 6 (3 splits * 2 labels)
                # Generate synthetic audio
                t = np.linspace(0, duration, int(sample_rate * duration))
                
                if label == "authentic":
                    # Generate natural-like speech pattern
                    frequency = 200 + 50 * np.sin(2 * np.pi * 0.5 * t)
                    audio = 0.3 * np.sin(2 * np.pi * frequency * t)
                    audio += 0.1 * np.random.normal(0, 1, len(t))
                else:
                    # Generate slightly different pattern for manipulated
                    frequency = 200 + 50 * np.sin(2 * np.pi * 0.5 * t)
                    audio = 0.3 * np.sin(2 * np.pi * frequency * t)
                    # Add some artifacts
                    audio += 0.05 * np.sin(2 * np.pi * 1000 * t)
                    audio += 0.1 * np.random.normal(0, 1, len(t))
                
                # Normalize
                audio = audio / np.max(np.abs(audio))
                
                # Save file
                filename = f"{split}_{label}_{i:04d}.wav"
                file_path = os.path.join(data_path, split, label, filename)
                sf.write(file_path, audio, sample_rate)
    
    print(f"Created {num_samples} sample audio files in {data_path}")


def collate_fn(batch):
    """Custom collate function for variable length sequences"""
    features, labels, metadata = zip(*batch)
    
    # Stack features
    features = torch.stack(features)
    labels = torch.tensor(labels, dtype=torch.long)
    
    return features, labels, metadata
