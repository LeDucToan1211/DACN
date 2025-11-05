# Báo Cáo Tuần 2: Thiết Kế Mô Hình và Feature Extraction

## 📅 Thời gian: Tuần 2 (Ngày 8-14)

## 🎯 Mục tiêu tuần
- Thiết kế kiến trúc mô hình CNN cho audio deepfake detection
- Implement feature extraction pipeline
- Thiết lập data preprocessing framework
- Tạo baseline model để đánh giá

## 🏗️ Thiết kế kiến trúc mô hình

### 2.1 Phân tích yêu cầu

**2.1.1 Yêu cầu chức năng**
- **Binary Classification**: Phân loại authentic vs manipulated
- **Segment-level Analysis**: Xác định đoạn nào bị thao túng
- **Temporal Localization**: Định vị chính xác thời gian manipulation
- **Real-time Processing**: Xử lý nhanh cho ứng dụng thực tế

**2.1.2 Yêu cầu kỹ thuật**
- **Input**: Audio files (WAV, MP3, FLAC, M4A, OGG)
- **Output**: Prediction + confidence + segment analysis
- **Performance**: Accuracy > 90%, Processing time < 1s
- **Scalability**: Xử lý được files lớn và batch processing

### 2.2 Kiến trúc mô hình chính

**2.2.1 HighAccuracyCNN Architecture**

**Lý do chọn CNN:**
- **Spatial patterns**: Spectrogram có cấu trúc 2D như hình ảnh
- **Local features**: CNN hiệu quả trong việc phát hiện local patterns
- **Translation invariance**: Không bị ảnh hưởng bởi vị trí của features
- **Computational efficiency**: Nhanh hơn RNN/Transformer

**Thiết kế chi tiết:**
- **Input layer**: Mel Spectrogram với kích thước 80 x T
- **Conv2D layers**: 4 convolutional layers với increasing channels (32→64→128→256)
- **Batch normalization**: Stabilize training và improve convergence
- **ReLU activation**: Non-linearity cho feature learning
- **Max pooling**: Downsampling để reduce parameters
- **Self-attention block**: 8 attention heads với 256 dimensions
- **Global average pooling**: Reduce spatial dimensions
- **Classifier**: 3-layer MLP (256→512→256→2)
- **Total parameters**: 915,906 parameters

**2.2.2 Self-Attention Mechanism**

**Lý do sử dụng Attention:**
- **Long-range dependencies**: Nắm bắt mối quan hệ xa trong spectrogram
- **Feature importance**: Tự động học features quan trọng
- **Interpretability**: Có thể visualize attention weights
- **Performance boost**: Cải thiện accuracy đáng kể

**Implementation:**
- **Multi-Head Attention**: 8 parallel attention heads
- **Scaled dot-product attention**: Standard attention mechanism
- **Residual connection**: x + Attention(x)
- **Layer normalization**: Normalize after residual

### 2.3 Feature Extraction Pipeline

**2.3.1 Mel Spectrogram Extraction**

**Parameters được chọn:**
- **Sample Rate**: 16,000 Hz (đủ cho speech processing)
- **N_FFT**: 1024 samples (balance giữa resolution và efficiency)
- **Hop Length**: 256 samples (50% overlap)
- **N_Mels**: 80 mel bins (optimal cho speech)
- **Window**: Hann window (giảm spectral leakage)

**2.3.2 Additional Features**

**MFCC (Mel-Frequency Cepstral Coefficients):**
- **13 coefficients**: Đủ để capture spectral envelope
- **Delta features**: 1st và 2nd derivatives
- **Energy**: Log energy của frame

**Spectral Features:**
- **Spectral Centroid**: Trung tâm phổ tần số
- **Spectral Rolloff**: Tần số chứa 85% energy
- **Zero Crossing Rate**: Tần suất đổi dấu
- **RMS Energy**: Root mean square energy

**Chroma Features:**
- **12-dimensional**: Tương ứng với 12 nốt nhạc
- **Harmonic analysis**: Phân tích hài hòa
- **Pitch class profile**: Biểu diễn pitch

**Tonnetz Features:**
- **6-dimensional**: Harmonic network representation
- **Tonal space**: Biểu diễn không gian âm điệu

### 2.4 Data Preprocessing Framework

**2.4.1 Audio Loading và Preprocessing**

**Multi-format support:**
- **Supported formats**: WAV, MP3, FLAC, M4A, OGG
- **Loading strategy**: Try librosa first, fallback to soundfile
- **Error handling**: Handle corrupted files gracefully

**Audio normalization:**
- **Peak normalization**: Scale to [-1, 1]
- **RMS normalization**: Consistent loudness
- **Silence detection**: Remove leading/trailing silence

**2.4.2 Feature Extraction Pipeline**

**Batch processing:**
- **Parallel processing**: Multi-threading cho feature extraction
- **Memory management**: Efficient loading và caching
- **Error handling**: Robust processing pipeline

**Quality control:**
- **Feature validation**: Kiểm tra shape và range
- **Outlier detection**: Phát hiện features bất thường
- **Data augmentation**: Noise, time shift, pitch shift

## 🔧 Implementation Details

### 2.5 Model Architecture Implementation

**2.5.1 CNN Backbone**

**Conv2D Layers:**
- **Layer 1**: 1→32 channels, 3x3 kernel, stride=1, padding=1
- **Layer 2**: 32→64 channels, 3x3 kernel, stride=1, padding=1  
- **Layer 3**: 64→128 channels, 3x3 kernel, stride=1, padding=1
- **Layer 4**: 128→256 channels, 3x3 kernel, stride=1, padding=1

**Activation và Regularization:**
- **ReLU activation**: Non-linearity và computational efficiency
- **Batch Normalization**: Stabilize training, faster convergence
- **MaxPooling**: Downsampling, reduce parameters
- **Dropout**: Prevent overfitting (rate=0.3)

**2.5.2 Self-Attention Implementation**

**Multi-Head Attention:**
- **Attention mechanism**: Scaled dot-product attention
- **8 parallel heads**: Each head processes 32 dimensions
- **Residual connection**: x + Attention(x)
- **Layer normalization**: Normalize after residual

### 2.6 Training Configuration

**2.6.1 Hyperparameters**

**Optimizer: AdamW**
- **Learning rate**: 0.001 (balanced cho CNN + Attention)
- **Weight decay**: 0.01 (L2 regularization)
- **Beta1**: 0.9, Beta2: 0.999 (standard values)

**Scheduler: CosineAnnealingWarmRestarts**
- **T_0**: 10 epochs (restart period)
- **T_mult**: 2 (exponential restart)
- **Eta_min**: 0.0001 (minimum learning rate)

**2.6.2 Training Strategy**

**Loss Function: CrossEntropyLoss**
- **Class weights**: Balance authentic vs manipulated
- **Label smoothing**: Prevent overconfidence
- **Focal loss**: Handle class imbalance

**Regularization:**
- **Early stopping**: Patience=5 epochs
- **Gradient clipping**: Max norm=1.0
- **Data augmentation**: SpecAugment, Mixup, CutMix

## 📊 Kết quả đạt được tuần 2

### 2.7 Thành tựu kỹ thuật

**2.7.1 Model Architecture**
✅ **Thiết kế hoàn chỉnh** HighAccuracyCNN với Self-Attention  
✅ **Feature extraction pipeline** đa dạng và hiệu quả  
✅ **Data preprocessing framework** robust và scalable  
✅ **Training configuration** tối ưu cho convergence  

**2.7.2 Code Implementation**
✅ **Model classes**: HighAccuracyCNN, EnsembleModel, TransformerAudioModel  
✅ **Feature extractors**: Mel, MFCC, Spectral, Chroma, Tonnetz  
✅ **Data loaders**: HADDataset với segment-level processing  
✅ **Training pipeline**: Complete training loop với validation  

### 2.8 Thử nghiệm ban đầu

**2.8.1 Baseline Performance**
- **Simple CNN**: Accuracy ~75% (baseline)
- **HighAccuracyCNN**: Expected accuracy ~85%+
- **Feature comparison**: Mel spectrogram tốt nhất
- **Processing speed**: <1s per file

**2.8.2 Challenges identified**
- **Memory usage**: Cần optimization cho large datasets
- **Training time**: Cần GPU mạnh cho convergence
- **Data imbalance**: Cần class weighting
- **Overfitting**: Cần regularization techniques

## 🎯 Kế hoạch tuần 3

### 2.9 Mục tiêu tuần 3
- Implement segment-level analysis framework
- Thiết kế web application architecture
- Bắt đầu training trên small dataset
- Optimize data loading pipeline

### 2.10 Rủi ro và giải pháp

**2.10.1 Rủi ro kỹ thuật**
- **Model complexity**: Có thể quá phức tạp cho dataset size
- **Training instability**: Attention mechanism khó train
- **Memory constraints**: Large models cần nhiều RAM

**2.10.2 Giải pháp**
- **Progressive training**: Train từ simple đến complex
- **Gradient monitoring**: Track gradients để detect instability
- **Memory optimization**: Batch size và model pruning

## 📈 Metrics và Evaluation

### 2.11 Evaluation Framework

**2.11.1 Classification Metrics**
- **Accuracy**: Overall correctness
- **Precision**: True positive rate
- **Recall**: Sensitivity
- **F1-Score**: Harmonic mean of precision và recall
- **AUC-ROC**: Area under ROC curve

**2.11.2 Segment Analysis Metrics**
- **IoU**: Intersection over Union
- **Temporal Error**: Time boundary accuracy
- **Localization Accuracy**: Segment detection rate
- **False Positive Rate**: Incorrect detections

## 🔮 Dự đoán tuần tiếp theo

Tuần 3 sẽ tập trung vào việc implement segment-level analysis và thiết kế web application. Đây là bước quan trọng để tạo ra một hệ thống hoàn chỉnh có thể sử dụng trong thực tế.

---

**Tổng kết tuần 2**: Thành công trong việc thiết kế và implement kiến trúc mô hình chính với các tính năng tiên tiến. Tất cả các components cơ bản đã được hoàn thành và sẵn sàng cho giai đoạn training và testing.