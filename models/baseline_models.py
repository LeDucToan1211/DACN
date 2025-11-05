"""
Baseline models for Half-Truth HAD project
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional
import math


class SimpleCNN(nn.Module):
    """Simple CNN model for audio deepfake detection"""
    
    def __init__(self, input_channels: int = 1, num_classes: int = 2, 
                 dropout_rate: float = 0.5):
        super(SimpleCNN, self).__init__()
        
        # Convolutional layers
        self.conv1 = nn.Conv2d(input_channels, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.conv4 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        
        # Batch normalization
        self.bn1 = nn.BatchNorm2d(32)
        self.bn2 = nn.BatchNorm2d(64)
        self.bn3 = nn.BatchNorm2d(128)
        self.bn4 = nn.BatchNorm2d(256)
        
        # Pooling
        self.pool = nn.MaxPool2d(2, 2)
        
        # Dropout
        self.dropout = nn.Dropout(dropout_rate)
        
        # Global average pooling
        self.global_avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        
        # Classifier
        self.fc = nn.Linear(256, num_classes)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: (batch_size, channels, height, width)
        
        # Conv block 1
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.pool(x)
        
        # Conv block 2
        x = F.relu(self.bn2(self.conv2(x)))
        x = self.pool(x)
        
        # Conv block 3
        x = F.relu(self.bn3(self.conv3(x)))
        x = self.pool(x)
        
        # Conv block 4
        x = F.relu(self.bn4(self.conv4(x)))
        x = self.pool(x)
        
        # Global average pooling
        x = self.global_avg_pool(x)
        x = x.view(x.size(0), -1)
        
        # Dropout and classification
        x = self.dropout(x)
        x = self.fc(x)
        
        return x


class ResNetAudio(nn.Module):
    """ResNet-based model for audio deepfake detection"""
    
    def __init__(self, input_channels: int = 1, num_classes: int = 2,
                 dropout_rate: float = 0.5):
        super(ResNetAudio, self).__init__()
        
        # Initial convolution
        self.conv1 = nn.Conv2d(input_channels, 64, kernel_size=7, stride=2, padding=3)
        self.bn1 = nn.BatchNorm2d(64)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        
        # Residual blocks
        self.layer1 = self._make_layer(64, 64, 2)
        self.layer2 = self._make_layer(64, 128, 2, stride=2)
        self.layer3 = self._make_layer(128, 256, 2, stride=2)
        self.layer4 = self._make_layer(256, 512, 2, stride=2)
        
        # Global average pooling
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        
        # Classifier
        self.dropout = nn.Dropout(dropout_rate)
        self.fc = nn.Linear(512, num_classes)
        
    def _make_layer(self, in_channels: int, out_channels: int, 
                   blocks: int, stride: int = 1) -> nn.Module:
        layers = []
        
        # First block with potential downsampling
        layers.append(BasicBlock(in_channels, out_channels, stride))
        
        # Remaining blocks
        for _ in range(1, blocks):
            layers.append(BasicBlock(out_channels, out_channels))
        
        return nn.Sequential(*layers)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Initial convolution
        x = self.conv1(x)
        x = self.bn1(x)
        x = F.relu(x)
        x = self.maxpool(x)
        
        # Residual layers
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        
        # Global average pooling
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        
        # Classification
        x = self.dropout(x)
        x = self.fc(x)
        
        return x


class BasicBlock(nn.Module):
    """Basic residual block"""
    
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super(BasicBlock, self).__init__()
        
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, 
                              stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3,
                              stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        
        # Shortcut connection
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1,
                         stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        
        out += self.shortcut(residual)
        out = F.relu(out)
        
        return out


class AttentionCNN(nn.Module):
    """CNN with attention mechanism for audio deepfake detection"""
    
    def __init__(self, input_channels: int = 1, num_classes: int = 2,
                 dropout_rate: float = 0.5):
        super(AttentionCNN, self).__init__()
        
        # Feature extraction backbone
        self.backbone = nn.Sequential(
            nn.Conv2d(input_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )
        
        # Attention mechanism
        self.attention = SpatialAttention(256)
        
        # Global average pooling
        self.global_avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        
        # Classifier
        self.dropout = nn.Dropout(dropout_rate)
        self.fc = nn.Linear(256, num_classes)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Extract features
        features = self.backbone(x)
        
        # Apply attention
        attended_features = self.attention(features)
        
        # Global pooling
        pooled = self.global_avg_pool(attended_features)
        pooled = pooled.view(pooled.size(0), -1)
        
        # Classification
        output = self.dropout(pooled)
        output = self.fc(output)
        
        return output


class SpatialAttention(nn.Module):
    """Spatial attention module"""
    
    def __init__(self, channels: int):
        super(SpatialAttention, self).__init__()
        
        self.conv = nn.Conv2d(channels, 1, kernel_size=1)
        self.sigmoid = nn.Sigmoid()
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Generate attention map
        attention_map = self.conv(x)
        attention_map = self.sigmoid(attention_map)
        
        # Apply attention
        attended_x = x * attention_map
        
        return attended_x


class LSTMClassifier(nn.Module):
    """LSTM-based classifier for audio deepfake detection"""
    
    def __init__(self, input_size: int = 80, hidden_size: int = 128,
                 num_layers: int = 2, num_classes: int = 2,
                 dropout_rate: float = 0.5, bidirectional: bool = True):
        super(LSTMClassifier, self).__init__()
        
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        
        # LSTM layers
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout_rate if num_layers > 1 else 0,
            bidirectional=bidirectional,
            batch_first=True
        )
        
        # Attention mechanism
        self.attention = TemporalAttention(hidden_size * (2 if bidirectional else 1))
        
        # Classifier
        lstm_output_size = hidden_size * (2 if bidirectional else 1)
        self.dropout = nn.Dropout(dropout_rate)
        self.fc = nn.Linear(lstm_output_size, num_classes)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: (batch_size, sequence_length, input_size)
        
        # LSTM forward pass
        lstm_out, (hidden, cell) = self.lstm(x)
        
        # Apply attention
        attended_out = self.attention(lstm_out)
        
        # Classification
        output = self.dropout(attended_out)
        output = self.fc(output)
        
        return output


class TemporalAttention(nn.Module):
    """Temporal attention module for LSTM"""
    
    def __init__(self, hidden_size: int):
        super(TemporalAttention, self).__init__()
        
        self.attention = nn.Linear(hidden_size, 1)
        self.softmax = nn.Softmax(dim=1)
        
    def forward(self, lstm_out: torch.Tensor) -> torch.Tensor:
        # lstm_out shape: (batch_size, sequence_length, hidden_size)
        
        # Compute attention weights
        attention_weights = self.attention(lstm_out)  # (batch_size, sequence_length, 1)
        attention_weights = self.softmax(attention_weights)  # (batch_size, sequence_length, 1)
        
        # Apply attention
        attended_output = torch.sum(lstm_out * attention_weights, dim=1)  # (batch_size, hidden_size)
        
        return attended_output


class MultiScaleCNN(nn.Module):
    """Multi-scale CNN for capturing features at different temporal scales"""
    
    def __init__(self, input_channels: int = 1, num_classes: int = 2,
                 dropout_rate: float = 0.5):
        super(MultiScaleCNN, self).__init__()
        
        # Different kernel sizes for multi-scale analysis
        self.branch1 = self._make_branch(input_channels, 64, kernel_size=3)  # Fine details
        self.branch2 = self._make_branch(input_channels, 64, kernel_size=5)  # Medium scale
        self.branch3 = self._make_branch(input_channels, 64, kernel_size=7)  # Coarse scale
        
        # Feature fusion
        self.fusion = nn.Conv2d(192, 256, kernel_size=1)  # 64*3 = 192
        self.bn_fusion = nn.BatchNorm2d(256)
        
        # Global pooling and classifier
        self.global_avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout = nn.Dropout(dropout_rate)
        self.fc = nn.Linear(256, num_classes)
        
    def _make_branch(self, in_channels: int, out_channels: int, 
                    kernel_size: int) -> nn.Module:
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, padding=kernel_size//2),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Multi-scale feature extraction
        branch1_out = self.branch1(x)
        branch2_out = self.branch2(x)
        branch3_out = self.branch3(x)
        
        # Concatenate features
        combined = torch.cat([branch1_out, branch2_out, branch3_out], dim=1)
        
        # Feature fusion
        fused = F.relu(self.bn_fusion(self.fusion(combined)))
        
        # Global pooling
        pooled = self.global_avg_pool(fused)
        pooled = pooled.view(pooled.size(0), -1)
        
        # Classification
        output = self.dropout(pooled)
        output = self.fc(output)
        
        return output


def get_model(model_name: str, **kwargs) -> nn.Module:
    """Factory function to get model by name"""
    
    models = {
        'simple_cnn': SimpleCNN,
        'resnet_audio': ResNetAudio,
        'attention_cnn': AttentionCNN,
        'lstm_classifier': LSTMClassifier,
        'multiscale_cnn': MultiScaleCNN
    }
    
    if model_name not in models:
        raise ValueError(f"Unknown model: {model_name}. Available models: {list(models.keys())}")
    
    return models[model_name](**kwargs)


def count_parameters(model: nn.Module) -> int:
    """Count the number of trainable parameters in a model"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def initialize_weights(model: nn.Module) -> None:
    """Initialize model weights"""
    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.BatchNorm2d):
            nn.init.constant_(m.weight, 1)
            nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, 0, 0.01)
            nn.init.constant_(m.bias, 0)
