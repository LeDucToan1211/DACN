# Audio Deepfake Detection Web App

Web application để phát hiện âm thanh giả mạo sử dụng AI.

## Tính năng

- ✅ Upload file âm thanh (WAV, MP3, FLAC, M4A, OGG)
- ✅ Phân tích âm thanh bằng AI model
- ✅ Hiển thị kết quả với độ tin cậy
- ✅ Giao diện thân thiện, responsive
- ✅ Drag & drop file upload
- ✅ API endpoint cho integration

## Cài đặt

### 1. Cài đặt dependencies
```bash
cd web_app
pip install -r requirements.txt
```

### 2. Đảm bảo model đã được train
Model cần được train trước và lưu trong `../experiments/default/`:
- `best_model.pth` hoặc `final_model.pth`

### 3. Chạy web app
```bash
python run.py
```

Web app sẽ chạy tại: http://localhost:5000

## Sử dụng

### Web Interface
1. Mở trình duyệt và truy cập http://localhost:5000
2. Upload file âm thanh bằng cách:
   - Click vào vùng upload
   - Hoặc drag & drop file vào vùng upload
3. Click "Phân tích âm thanh"
4. Xem kết quả với độ tin cậy

### API Endpoint
```bash
# Health check
curl http://localhost:5000/health

# Predict audio file
curl -X POST -F "file=@audio.wav" http://localhost:5000/api/predict
```

## Cấu trúc thư mục

```
web_app/
├── app.py              # Flask application
├── run.py              # Run script
├── requirements.txt    # Dependencies
├── templates/          # HTML templates
│   ├── index.html     # Main page
│   └── result.html    # Result page
├── static/            # Static files
│   ├── css/
│   │   └── style.css  # Styling
│   └── js/
│       └── script.js  # JavaScript
└── uploads/           # Temporary upload directory
```

## API Reference

### POST /upload
Upload file và hiển thị kết quả trên web page.

**Parameters:**
- `file`: Audio file (multipart/form-data)

**Response:** HTML page với kết quả

### POST /api/predict
API endpoint để predict audio file.

**Parameters:**
- `file`: Audio file (multipart/form-data)

**Response:**
```json
{
    "prediction": "Authentic (Thật)",
    "confidence": 85.2,
    "class_id": 1,
    "probabilities": {
        "manipulated": 14.8,
        "authentic": 85.2
    }
}
```

### GET /health
Health check endpoint.

**Response:**
```json
{
    "status": "healthy",
    "model": "loaded",
    "device": "cpu"
}
```

## Định dạng file hỗ trợ

- **WAV**: Uncompressed audio
- **MP3**: Compressed audio
- **FLAC**: Lossless compressed audio
- **M4A**: AAC audio
- **OGG**: Open source audio

## Giới hạn

- Kích thước file tối đa: 50MB
- Độ dài audio khuyến nghị: 3-30 giây
- Chất lượng âm thanh: 16kHz, mono

## Troubleshooting

### Model không load được
- Kiểm tra file model trong `../experiments/default/`
- Đảm bảo model đã được train thành công

### Lỗi upload file
- Kiểm tra định dạng file có được hỗ trợ không
- Kiểm tra kích thước file (< 50MB)

### Lỗi prediction
- Kiểm tra chất lượng âm thanh
- Thử với file audio khác

## Development

### Chạy với debug mode
```bash
export FLASK_DEBUG=1
python run.py
```

### Chạy với custom port
```bash
python -c "from app import app; app.run(port=8080)"
```

## License

MIT License - Xem file LICENSE trong thư mục gốc.

