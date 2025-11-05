#!/usr/bin/env python3
"""
Segment-level audio analysis for detecting partial deepfakes
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import librosa
from typing import List, Tuple, Dict
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from pathlib import Path

class SegmentAnalyzer:
    """Analyze audio segments for partial deepfake detection"""
    
    def __init__(self, model, feature_extractor, device='cpu', segment_length=1.0, overlap=0.5):
        """
        Initialize segment analyzer
        
        Args:
            model: Trained deepfake detection model
            feature_extractor: Feature extractor for audio
            device: Device to run on
            segment_length: Length of each segment in seconds
            overlap: Overlap between segments (0.0 to 1.0)
        """
        self.model = model
        self.feature_extractor = feature_extractor
        self.device = device
        self.segment_length = segment_length
        self.overlap = overlap
        self.sample_rate = 16000
        
    def analyze_audio_segments(self, audio_path: str) -> Dict:
        """
        Analyze audio file and return segment-level results
        
        Returns:
            Dict containing:
                - overall_prediction: Overall prediction for entire audio
                - overall_confidence: Overall confidence score
                - segments: List of segment results
                - timeline: Timeline visualization data
        """
        try:
            # Load audio
            audio, sr = librosa.load(audio_path, sr=self.sample_rate, mono=True)
            duration = len(audio) / sr
            
            print(f"Analyzing audio: {audio_path}")
            print(f"Duration: {duration:.2f} seconds")
            
            # Create segments
            segments = self._create_segments(audio, sr)
            print(f"Created {len(segments)} segments")
            
            # Analyze each segment
            segment_results = []
            for i, (start_time, end_time, segment_audio) in enumerate(segments):
                result = self._analyze_segment(segment_audio, start_time, end_time, i)
                segment_results.append(result)
            
            # Calculate overall prediction
            overall_result = self._calculate_overall_prediction(segment_results)
            
            # Create timeline data
            timeline_data = self._create_timeline_data(segment_results, duration)
            
            return {
                'overall_prediction': overall_result['prediction'],
                'overall_confidence': overall_result['confidence'],
                'overall_class_id': overall_result['class_id'],
                'segments': segment_results,
                'timeline': timeline_data,
                'duration': duration,
                'total_segments': len(segments)
            }
            
        except Exception as e:
            print(f"Error analyzing audio segments: {e}")
            return None
    
    def _create_segments(self, audio: np.ndarray, sr: int) -> List[Tuple[float, float, np.ndarray]]:
        """Create overlapping segments from audio"""
        segment_samples = int(self.segment_length * sr)
        overlap_samples = int(self.overlap * segment_samples)
        step_samples = segment_samples - overlap_samples
        
        segments = []
        start_sample = 0
        
        while start_sample + segment_samples <= len(audio):
            end_sample = start_sample + segment_samples
            start_time = start_sample / sr
            end_time = end_sample / sr
            
            segment_audio = audio[start_sample:end_sample]
            segments.append((start_time, end_time, segment_audio))
            
            start_sample += step_samples
        
        # Handle last segment if it's significant
        if start_sample < len(audio) - segment_samples // 2:
            start_time = start_sample / sr
            end_time = len(audio) / sr
            segment_audio = audio[start_sample:]
            segments.append((start_time, end_time, segment_audio))
        
        return segments
    
    def _analyze_segment(self, segment_audio: np.ndarray, start_time: float, end_time: float, segment_id: int) -> Dict:
        """Analyze a single audio segment"""
        try:
            # Extract features
            mel_spec = self.feature_extractor.extract_mel_spectrogram(segment_audio)
            
            # Convert to tensor
            features = torch.from_numpy(mel_spec).float()
            if len(features.shape) == 2:
                features = features.unsqueeze(0)  # Add channel dimension
            features = features.unsqueeze(0)  # Add batch dimension
            features = features.to(self.device)
            
            # Make prediction
            with torch.no_grad():
                outputs = self.model(features)
                probabilities = torch.softmax(outputs, dim=1)
                predicted_class = torch.argmax(outputs, dim=1).item()
                confidence = probabilities.max().item()
            
            # Interpret results
            if predicted_class == 0:
                prediction = "Manipulated (Giả)"
                confidence_percent = confidence * 100
            else:
                prediction = "Authentic (Thật)"
                confidence_percent = confidence * 100
            
            return {
                'segment_id': segment_id,
                'start_time': start_time,
                'end_time': end_time,
                'duration': end_time - start_time,
                'prediction': prediction,
                'confidence': confidence_percent,
                'class_id': predicted_class,
                'probabilities': {
                    'manipulated': probabilities[0][0].item() * 100,
                    'authentic': probabilities[0][1].item() * 100
                }
            }
            
        except Exception as e:
            print(f"Error analyzing segment {segment_id}: {e}")
            return {
                'segment_id': segment_id,
                'start_time': start_time,
                'end_time': end_time,
                'duration': end_time - start_time,
                'prediction': "Error",
                'confidence': 0.0,
                'class_id': -1,
                'probabilities': {'manipulated': 0.0, 'authentic': 0.0}
            }
    
    def _calculate_overall_prediction(self, segment_results: List[Dict]) -> Dict:
        """Calculate overall prediction from segment results"""
        if not segment_results:
            return {'prediction': 'Error', 'confidence': 0.0, 'class_id': -1}
        
        # Weight by duration (time-based) rather than confidence
        total_duration = 0
        manipulated_duration = 0
        authentic_duration = 0
        
        for segment in segment_results:
            if segment['class_id'] == -1:  # Skip error segments
                continue
                
            duration = segment['duration']
            total_duration += duration
            
            if segment['class_id'] == 0:  # Manipulated
                manipulated_duration += duration
            else:  # Authentic
                authentic_duration += duration
        
        if total_duration == 0:
            return {'prediction': 'Error', 'confidence': 0.0, 'class_id': -1}
        
        manipulated_ratio = manipulated_duration / total_duration
        authentic_ratio = authentic_duration / total_duration
        
        if manipulated_ratio > authentic_ratio:
            prediction = "Manipulated (Giả)"
            confidence = manipulated_ratio * 100
            class_id = 0
        else:
            prediction = "Authentic (Thật)"
            confidence = authentic_ratio * 100
            class_id = 1
        
        return {
            'prediction': prediction,
            'confidence': confidence,
            'class_id': class_id
        }
    
    def _create_timeline_data(self, segment_results: List[Dict], total_duration: float) -> Dict:
        """Create timeline visualization data"""
        timeline_segments = []
        
        for segment in segment_results:
            timeline_segments.append({
                'start_time': segment['start_time'],
                'end_time': segment['end_time'],
                'prediction': segment['prediction'],
                'confidence': segment['confidence'],
                'class_id': segment['class_id'],
                'color': 'red' if segment['class_id'] == 0 else 'green'
            })
        
        return {
            'segments': timeline_segments,
            'total_duration': total_duration,
            'manipulated_segments': len([s for s in segment_results if s['class_id'] == 0]),
            'authentic_segments': len([s for s in segment_results if s['class_id'] == 1])
        }
    
    def create_timeline_visualization(self, analysis_result: Dict, save_path: str = None) -> str:
        """Create timeline visualization of segment analysis"""
        try:
            fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))
            
            # Timeline visualization
            ax1.set_title('Timeline Analysis - Audio Deepfake Detection', fontsize=14, fontweight='bold')
            ax1.set_xlabel('Time (seconds)')
            ax1.set_ylabel('Segments')
            ax1.set_ylim(-0.5, 1.5)
            
            # Draw segments
            for i, segment in enumerate(analysis_result['timeline']['segments']):
                start_time = segment['start_time']
                end_time = segment['end_time']
                color = segment['color']
                confidence = segment['confidence']
                
                # Create rectangle for segment
                rect = patches.Rectangle((start_time, 0), end_time - start_time, 1, 
                                       linewidth=1, edgecolor='black', facecolor=color, alpha=0.7)
                ax1.add_patch(rect)
                
                # Add confidence text
                mid_time = (start_time + end_time) / 2
                ax1.text(mid_time, 0.5, f'{confidence:.1f}%', 
                        ha='center', va='center', fontsize=8, fontweight='bold')
            
            ax1.set_xlim(0, analysis_result['duration'])
            ax1.grid(True, alpha=0.3)
            
            # Legend
            authentic_patch = patches.Patch(color='green', label='Authentic (Thật)')
            manipulated_patch = patches.Patch(color='red', label='Manipulated (Giả)')
            ax1.legend(handles=[authentic_patch, manipulated_patch], loc='upper right')
            
            # Summary statistics
            ax2.axis('off')
            summary_text = f"""
            Overall Analysis Summary:
            
            • Total Duration: {analysis_result['duration']:.2f} seconds
            • Total Segments: {analysis_result['total_segments']}
            • Authentic Segments: {analysis_result['timeline']['authentic_segments']}
            • Manipulated Segments: {analysis_result['timeline']['manipulated_segments']}
            
            Overall Result: {analysis_result['overall_prediction']}
            Overall Confidence: {analysis_result['overall_confidence']:.1f}%
            """
            
            ax2.text(0.1, 0.9, summary_text, transform=ax2.transAxes, fontsize=12,
                    verticalalignment='top', bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
            
            plt.tight_layout()
            
            if save_path:
                plt.savefig(save_path, dpi=300, bbox_inches='tight')
                print(f"Timeline visualization saved to: {save_path}")
            
            return save_path if save_path else "Timeline visualization created"
            
        except Exception as e:
            print(f"Error creating timeline visualization: {e}")
            return None
