#!/usr/bin/env python3
"""
Advanced models for high-accuracy audio deepfake detection
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class AttentionBlock(nn.Module):
    """Self-attention block for audio features"""
    
    def __init__(self, dim, num_heads=8, dropout=0.1):
        super().__init__()
        self.num_heads = num_heads
        self.dim = dim
        self.head_dim = dim // num_heads
        
        self.q_linear = nn.Linear(dim, dim)
        self.k_linear = nn.Linear(dim, dim)
        self.v_linear = nn.Linear(dim, dim)
        self.out_linear = nn.Linear(dim, dim)
        
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(dim)
        
    def forward(self, x):
        batch_size, seq_len, dim = x.size()
        
        # Multi-head attention
        q = self.q_linear(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_linear(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_linear(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        
        # Scaled dot-product attention
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        attention_weights = F.softmax(scores, dim=-1)
        attention_weights = self.dropout(attention_weights)
        
        attended = torch.matmul(attention_weights, v)
        attended = attended.transpose(1, 2).contiguous().view(batch_size, seq_len, dim)
        
        # Output projection and residual connection
        output = self.out_linear(attended)
        output = self.layer_norm(output + x)
        
        return output

class HighAccuracyCNN(nn.Module):
    """High-accuracy CNN with attention mechanisms"""
    
    def __init__(self, input_channels=1, num_classes=2, dropout_rate=0.3):
        super().__init__()
        
        # Feature extraction layers
        self.conv1 = nn.Conv2d(input_channels, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.conv4 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm2d(256)
        
        # Attention mechanism
        self.attention = AttentionBlock(256, num_heads=8, dropout=dropout_rate)
        
        # Global average pooling
        self.global_avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.Linear(256, 512),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(256, num_classes)
        )
        
        # Initialize weights
        self._initialize_weights()
    
    def _initialize_weights(self):
        for m in self.modules():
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
    
    def forward(self, x):
        # Feature extraction
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.max_pool2d(x, 2)
        
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.max_pool2d(x, 2)
        
        x = F.relu(self.bn3(self.conv3(x)))
        x = F.max_pool2d(x, 2)
        
        x = F.relu(self.bn4(self.conv4(x)))
        x = F.max_pool2d(x, 2)
        
        # Reshape for attention (batch_size, channels, height*width)
        batch_size, channels, height, width = x.size()
        x = x.view(batch_size, channels, height * width).transpose(1, 2)  # (batch, seq, channels)
        
        # Apply attention
        x = self.attention(x)
        
        # Global average pooling
        x = x.transpose(1, 2).view(batch_size, channels, height, width)
        x = self.global_avg_pool(x)
        x = x.view(batch_size, -1)
        
        # Classification
        x = self.classifier(x)
        
        return x

class EnsembleModel(nn.Module):
    """Ensemble model combining multiple architectures"""
    
    def __init__(self, input_channels=1, num_classes=2, dropout_rate=0.3):
        super().__init__()
        
        # Multiple model architectures
        self.cnn_model = HighAccuracyCNN(input_channels, num_classes, dropout_rate)
        self.resnet_model = ResNetAudio(input_channels, num_classes, dropout_rate)
        self.attention_model = AttentionCNN(input_channels, num_classes, dropout_rate)
        
        # Ensemble fusion
        self.fusion = nn.Sequential(
            nn.Linear(num_classes * 3, 128),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(64, num_classes)
        )
        
        # Weighted ensemble
        self.weights = nn.Parameter(torch.ones(3) / 3)
    
    def forward(self, x):
        # Get predictions from each model
        cnn_out = self.cnn_model(x)
        resnet_out = self.resnet_model(x)
        attention_out = self.attention_model(x)
        
        # Weighted ensemble
        weights = F.softmax(self.weights, dim=0)
        ensemble_out = (weights[0] * cnn_out + 
                       weights[1] * resnet_out + 
                       weights[2] * attention_out)
        
        # Fusion network
        combined = torch.cat([cnn_out, resnet_out, attention_out], dim=1)
        fusion_out = self.fusion(combined)
        
        # Final prediction (ensemble + fusion)
        final_out = 0.7 * ensemble_out + 0.3 * fusion_out
        
        return final_out

class TransformerAudioModel(nn.Module):
    """Transformer-based model for audio deepfake detection"""
    
    def __init__(self, input_channels=1, num_classes=2, d_model=256, nhead=8, num_layers=6, dropout=0.1):
        super().__init__()
        
        # Input projection
        self.input_projection = nn.Linear(input_channels, d_model)
        
        # Positional encoding
        self.pos_encoding = PositionalEncoding(d_model, dropout)
        
        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            activation='relu'
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.Linear(d_model, 512),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes)
        )
    
    def forward(self, x):
        # Reshape input: (batch, channels, height, width) -> (batch, height*width, channels)
        batch_size, channels, height, width = x.size()
        x = x.view(batch_size, channels, height * width).transpose(1, 2)
        
        # Project to d_model
        x = self.input_projection(x)
        
        # Add positional encoding
        x = self.pos_encoding(x)
        
        # Transformer encoding
        x = x.transpose(0, 1)  # (seq_len, batch, d_model)
        x = self.transformer(x)
        x = x.transpose(0, 1)  # (batch, seq_len, d_model)
        
        # Global average pooling
        x = x.mean(dim=1)  # (batch, d_model)
        
        # Classification
        x = self.classifier(x)
        
        return x

class PositionalEncoding(nn.Module):
    """Positional encoding for transformer"""
    
    def __init__(self, d_model, dropout=0.1, max_len=5000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        self.register_buffer('pe', pe)
    
    def forward(self, x):
        x = x + self.pe[:x.size(0), :]
        return self.dropout(x)

# Import ResNetAudio and AttentionCNN from baseline_models
try:
    from .baseline_models import ResNetAudio, AttentionCNN
except ImportError:
    # Fallback for when baseline_models is not available
    class ResNetAudio(nn.Module):
        def __init__(self, *args, **kwargs):
            super().__init__()
            self.fc = nn.Linear(1, 2)
        def forward(self, x):
            return self.fc(x.mean())
    
    class AttentionCNN(nn.Module):
        def __init__(self, *args, **kwargs):
            super().__init__()
            self.fc = nn.Linear(1, 2)
        def forward(self, x):
            return self.fc(x.mean())
