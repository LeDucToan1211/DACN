"""
HAD Dataset class for real Half-Truth HAD dataset
"""

import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from typing import Dict, List, Tuple, Optional
import librosa
import soundfile as sf
from .audio_processing import AudioProcessor, FeatureExtractor


class HADRealDataset(Dataset):
    """Dataset class for real Half-Truth HAD dataset"""
    
    def __init__(self, data_path: str, label_file: str = "HAD_train_label.txt",
                 transform=None, target_transform=None,
                 feature_type: str = "mel_spectrogram",
                 max_length: float = 10.0):
        """
        Initialize HAD Real Dataset
        
        Args:
            data_path: Path to dataset directory containing audio files
            label_file: Name of the label file
            transform: Transform to apply to audio
            target_transform: Transform to apply to labels
            feature_type: Type of features to extract
            max_length: Maximum audio length in seconds
        """
        self.data_path = data_path
        self.label_file = os.path.join(data_path, label_file)
        self.transform = transform
        self.target_transform = target_transform
        self.feature_type = feature_type
        self.max_length = max_length
        
        # Initialize processors
        self.audio_processor = AudioProcessor()
        self.feature_extractor = FeatureExtractor()
        
        # Load dataset
        self.samples = self._load_dataset()
        
    def _load_dataset(self) -> List[Dict]:
        """Load dataset from label file"""
        samples = []
        
        if not os.path.exists(self.label_file):
            raise FileNotFoundError(f"Label file not found: {self.label_file}")
        
        with open(self.label_file, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                
                try:
                    # Parse line: filename segments label
                    parts = line.split(' ', 2)
                    if len(parts) < 3:
                        print(f"Warning: Invalid line {line_num}: {line}")
                        continue
                    
                    filename = parts[0]
                    segments_str = parts[1]
                    label = int(parts[2])
                    
                    # Check if audio file exists
                    audio_path = os.path.join(self.data_path, f"{filename}.wav")
                    if not os.path.exists(audio_path):
                        print(f"Warning: Audio file not found: {audio_path}")
                        continue
                    
                    # Parse segments
                    manipulation_info = self._parse_segments(segments_str)
                    
                    sample_info = {
                        "sample_id": filename,
                        "file_path": audio_path,
                        "label": label,
                        "manipulation_info": manipulation_info,
                        "line_number": line_num
                    }
                    
                    samples.append(sample_info)
                    
                except Exception as e:
                    print(f"Error parsing line {line_num}: {line} - {e}")
                    continue
        
        print(f"Loaded {len(samples)} samples from {self.label_file}")
        return samples
    
    def _parse_segments(self, segments_str: str) -> List[Dict]:
        """Parse manipulation segments from string"""
        manipulation_info = []
        
        # Split by '/' to get individual segments
        segments = segments_str.split('/')
        
        for segment in segments:
            try:
                # Format: start_time-end_time-label
                # T = True (authentic), F = False (manipulated)
                if '-' not in segment:
                    continue
                
                # Find the last '-' to separate time range from label
                last_dash_idx = segment.rfind('-')
                time_range = segment[:last_dash_idx]
                label_char = segment[last_dash_idx + 1:]
                
                # Parse time range
                start_time, end_time = map(float, time_range.split('-'))
                
                # Convert label
                is_authentic = (label_char == 'T')
                
                manipulation_info.append({
                    "start_time": start_time,
                    "end_time": end_time,
                    "is_authentic": is_authentic,
                    "is_manipulated": not is_authentic
                })
                
            except Exception as e:
                print(f"Error parsing segment '{segment}': {e}")
                continue
        
        return manipulation_info
    
    def __len__(self) -> int:
        """Return dataset size"""
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, Dict]:
        """
        Get dataset item
        
        Returns:
            features: Audio features (mel spectrogram, MFCC, etc.)
            label: Binary label (0: manipulated, 1: authentic)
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
        
        # Ensure audio is not empty
        if len(audio) == 0:
            audio = np.zeros(max_samples, dtype=np.float32)
        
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
        
        # Convert to tensor and add channel dimension
        if isinstance(features, np.ndarray):
            features = torch.from_numpy(features).float()
            # Add channel dimension for CNN models
            if len(features.shape) == 2:  # (height, width)
                features = features.unsqueeze(0)  # (1, height, width)
        
        # Apply transforms
        if self.transform:
            features = self.transform(features)
        
        # Get label (0: manipulated, 1: authentic)
        label = sample["label"]
        if self.target_transform:
            label = self.target_transform(label)
        
        # Prepare metadata (convert to simple types for DataLoader compatibility)
        metadata = {
            "sample_id": sample["sample_id"],
            "file_path": sample["file_path"],
            "line_number": sample["line_number"]
        }
        
        return features, label, metadata
    
    def get_sample_by_id(self, sample_id: str) -> Optional[Dict]:
        """Get sample by ID"""
        for sample in self.samples:
            if sample["sample_id"] == sample_id:
                return sample
        return None
    
    def get_manipulation_info(self, sample_id: str) -> Optional[List[Dict]]:
        """Get manipulation information for a sample"""
        sample = self.get_sample_by_id(sample_id)
        if sample:
            return sample["manipulation_info"]
        return None
    
    def get_class_distribution(self) -> Dict[str, int]:
        """Get class distribution"""
        distribution = {"manipulated": 0, "authentic": 0}
        for sample in self.samples:
            if sample["label"] == 0:
                distribution["manipulated"] += 1
            else:
                distribution["authentic"] += 1
        return distribution
    
    def get_manipulation_statistics(self) -> Dict:
        """Get statistics about manipulation segments"""
        stats = {
            "total_samples": len(self.samples),
            "total_segments": 0,
            "authentic_segments": 0,
            "manipulated_segments": 0,
            "avg_segments_per_sample": 0,
            "segment_durations": []
        }
        
        for sample in self.samples:
            manipulation_info = sample["manipulation_info"]
            stats["total_segments"] += len(manipulation_info)
            
            for segment in manipulation_info:
                duration = segment["end_time"] - segment["start_time"]
                stats["segment_durations"].append(duration)
                
                if segment["is_authentic"]:
                    stats["authentic_segments"] += 1
                else:
                    stats["manipulated_segments"] += 1
        
        if stats["total_samples"] > 0:
            stats["avg_segments_per_sample"] = stats["total_segments"] / stats["total_samples"]
        
        if stats["segment_durations"]:
            stats["avg_segment_duration"] = np.mean(stats["segment_durations"])
            stats["min_segment_duration"] = np.min(stats["segment_durations"])
            stats["max_segment_duration"] = np.max(stats["segment_durations"])
        
        return stats
    
    def create_segmentation_labels(self, sample_idx: int, frame_length: int = 1024, 
                                 hop_length: int = 256, sample_rate: int = 16000) -> np.ndarray:
        """Create frame-level labels for segmentation"""
        sample = self.samples[sample_idx]
        audio = self.audio_processor.load_audio(sample["file_path"])
        
        # Calculate number of frames
        n_frames = int((len(audio) - frame_length) / hop_length) + 1
        
        # Initialize labels (0 = manipulated, 1 = authentic)
        frame_labels = np.ones(n_frames, dtype=int)
        
        # Set manipulated regions
        for segment in sample["manipulation_info"]:
            if segment["is_manipulated"]:
                start_frame = int(segment["start_time"] * sample_rate / hop_length)
                end_frame = int(segment["end_time"] * sample_rate / hop_length)
                
                # Ensure indices are within bounds
                start_frame = max(0, min(start_frame, n_frames - 1))
                end_frame = max(0, min(end_frame, n_frames - 1))
                
                frame_labels[start_frame:end_frame + 1] = 0
        
        return frame_labels


def create_had_dataloader(dataset: HADRealDataset, batch_size: int = 32, 
                         shuffle: bool = True, num_workers: int = 4) -> DataLoader:
    """Create DataLoader for HAD dataset"""
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True
    )


def analyze_had_dataset(data_path: str, label_file: str = "HAD_train_label.txt") -> Dict:
    """Analyze HAD dataset and return statistics"""
    try:
        dataset = HADRealDataset(data_path, label_file)
        
        analysis = {
            "dataset_info": {
                "total_samples": len(dataset),
                "data_path": data_path,
                "label_file": label_file
            },
            "class_distribution": dataset.get_class_distribution(),
            "manipulation_statistics": dataset.get_manipulation_statistics()
        }
        
        return analysis
        
    except Exception as e:
        return {"error": str(e)}


if __name__ == "__main__":
    # Test the dataset
    data_path = "data/HAD_train"
    label_file = "HAD_train_label.txt"
    
    try:
        dataset = HADRealDataset(data_path, label_file)
        print(f"Dataset loaded successfully!")
        print(f"Total samples: {len(dataset)}")
        print(f"Class distribution: {dataset.get_class_distribution()}")
        print(f"Manipulation statistics: {dataset.get_manipulation_statistics()}")
        
        # Test getting a sample
        if len(dataset) > 0:
            features, label, metadata = dataset[0]
            print(f"\nSample 0:")
            print(f"Features shape: {features.shape}")
            print(f"Label: {label}")
            print(f"Sample ID: {metadata['sample_id']}")
            print(f"Manipulation info: {metadata['manipulation_info']}")
            
    except Exception as e:
        print(f"Error: {e}")
