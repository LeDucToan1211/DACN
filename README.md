# Half-Truth: Bộ dữ liệu phát hiện âm thanh giả một phần (HAD)

## Tổng quan

**Half-Truth** là một bộ dữ liệu tiên phong được thiết kế để giải quyết thách thức mới trong lĩnh vực phát hiện âm thanh giả mạo. Khác với các bộ dữ liệu truyền thống tập trung vào việc phát hiện âm thanh giả hoàn toàn, HAD tập trung vào các tình huống tấn công phức tạp hơn, nơi kẻ xấu chỉ thay đổi một số từ cụ thể trong bản ghi âm thật.

## Vấn đề nghiên cứu

### Thách thức hiện tại
- Các bộ dữ liệu hiện tại như ASVspoof chỉ tập trung vào việc phát hiện âm thanh giả hoàn toàn
- Thiếu dữ liệu cho việc phát hiện âm thanh giả một phần (partial audio manipulation)
- Việc phát hiện các đoạn giả mạo nhỏ trong bản ghi âm dài là rất khó khăn

### Mục tiêu của HAD
1. **Phát hiện âm thanh giả một phần**: Xác định các đoạn âm thanh có chứa nội dung giả mạo
2. **Định vị chính xác**: Xác định vị trí cụ thể của các từ/phần bị thao túng
3. **Đánh giá hiệu suất**: So sánh độ khó của việc phát hiện âm thanh giả một phần vs hoàn toàn

## Đặc điểm bộ dữ liệu

### Cấu trúc dữ liệu
- **Âm thanh gốc**: Các bản ghi âm thật với giọng nói tự nhiên
- **Âm thanh giả một phần**: Chỉ một số từ trong câu được thay thế bằng âm thanh tổng hợp
- **Công nghệ tổng hợp**: Sử dụng các công nghệ tổng hợp giọng nói tiên tiến nhất
- **Annotation**: Ghi nhãn chính xác vị trí và nội dung các phần bị thao túng

### Thông số kỹ thuật
- **Định dạng âm thanh**: WAV, 16kHz, mono
- **Ngôn ngữ**: Tiếng Anh
- **Độ dài**: Các đoạn âm thanh có độ dài khác nhau
- **Tỷ lệ giả mạo**: Từ 10-50% nội dung trong mỗi đoạn

## Ứng dụng

### Nghiên cứu học thuật
- Phát triển thuật toán phát hiện âm thanh giả một phần
- So sánh hiệu suất các phương pháp khác nhau
- Nghiên cứu về tính bảo mật của hệ thống nhận dạng giọng nói

### Ứng dụng thực tế
- **Bảo mật**: Phát hiện các cuộc tấn công social engineering
- **Báo chí**: Xác minh tính xác thực của các bản ghi âm
- **Pháp lý**: Hỗ trợ điều tra các vụ án liên quan đến âm thanh giả mạo
- **Truyền thông**: Đảm bảo tính toàn vẹn của nội dung âm thanh

## Kết quả nghiên cứu

### Phát hiện quan trọng
1. **Độ khó cao hơn**: Phát hiện âm thanh giả một phần khó khăn hơn đáng kể so với âm thanh giả hoàn toàn
2. **Thách thức định vị**: Việc xác định chính xác vị trí các phần bị thao túng là thách thức lớn
3. **Hiệu suất mô hình**: Các mô hình hiện tại có hiệu suất thấp hơn trên tác vụ này

### Metrics đánh giá
- **Accuracy**: Độ chính xác phát hiện âm thanh giả
- **Precision/Recall**: Độ chính xác và độ nhạy
- **Localization Error**: Sai số trong việc định vị vị trí giả mạo
- **F1-Score**: Điểm số tổng hợp

## Cài đặt và sử dụng

### Yêu cầu hệ thống
```bash
Python >= 3.7
torch >= 1.8.0
librosa >= 0.8.0
numpy >= 1.19.0
scipy >= 1.6.0
```

### Cài đặt
```bash
git clone https://github.com/your-repo/half-truth-had.git
cd half-truth-had

# Cài đặt dependencies cơ bản (khuyến nghị)
pip install -r requirements_simple.txt

# Hoặc cài đặt đầy đủ (có thể gặp lỗi trên Windows)
pip install -r requirements.txt
```

### Sử dụng cơ bản
```python
from had_dataset import HADDataset

# Load dataset
dataset = HADDataset(data_path="path/to/had/data")

# Get sample
audio, label, manipulation_info = dataset[0]

# Train model
model = YourDetectionModel()
model.train(dataset)
```

## Cấu trúc dự án

```
half-truth-had/
├── data/                   # Bộ dữ liệu HAD
│   ├── train/             # Dữ liệu huấn luyện
│   ├── validation/        # Dữ liệu validation
│   └── test/              # Dữ liệu kiểm tra
├── models/                # Các mô hình phát hiện
│   ├── baseline/          # Mô hình baseline
│   ├── advanced/          # Mô hình nâng cao
│   └── ensemble/          # Mô hình ensemble
├── utils/                 # Các tiện ích
│   ├── audio_processing.py
│   ├── feature_extraction.py
│   └── evaluation.py
├── experiments/           # Các thí nghiệm
├── docs/                  # Tài liệu
└── requirements.txt       # Dependencies
```

## Đóng góp

Chúng tôi hoan nghênh mọi đóng góp cho dự án HAD:

1. **Báo cáo lỗi**: Tạo issue trên GitHub
2. **Đề xuất tính năng**: Thảo luận trong Discussions
3. **Đóng góp code**: Tạo Pull Request
4. **Cải thiện tài liệu**: Cập nhật README và docs

## Trích dẫn

Nếu bạn sử dụng bộ dữ liệu HAD trong nghiên cứu, vui lòng trích dẫn:

```bibtex
@article{half-truth-had2021,
  title={Half-Truth: A Dataset for Partial Audio Deepfake Detection},
  author={[Authors]},
  journal={arXiv preprint arXiv:2104.03617},
  year={2021}
}
```

## Liên hệ

- **Email**: contact@half-truth-had.org
- **GitHub**: https://github.com/your-repo/half-truth-had
- **Paper**: https://arxiv.org/abs/2104.03617

## Giấy phép

Dự án này được phân phối dưới giấy phép MIT. Xem file [LICENSE](LICENSE) để biết thêm chi tiết.

## Lịch sử phiên bản

- **v1.0.0** (2021-04): Phiên bản đầu tiên với bộ dữ liệu cơ bản
- **v1.1.0** (2021-06): Thêm các mô hình baseline
- **v1.2.0** (2021-08): Cải thiện annotation và evaluation metrics

---

*Dự án Half-Truth HAD được phát triển với mục tiêu nâng cao khả năng phát hiện âm thanh giả mạo một phần, góp phần bảo vệ tính toàn vẹn của thông tin âm thanh trong kỷ nguyên số.*
