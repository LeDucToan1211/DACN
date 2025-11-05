// File upload and preview functionality
document.addEventListener('DOMContentLoaded', function() {
    const fileInput = document.getElementById('fileInput');
    const filePreview = document.getElementById('filePreview');
    const fileName = document.getElementById('fileName');
    const fileSize = document.getElementById('fileSize');
    const removeFile = document.getElementById('removeFile');
    const submitBtn = document.getElementById('submitBtn');
    const uploadForm = document.getElementById('uploadForm');
    const loading = document.getElementById('loading');

    // File input change handler
    fileInput.addEventListener('change', function(e) {
        const file = e.target.files[0];
        if (file) {
            showFilePreview(file);
        }
    });

    // Remove file handler
    removeFile.addEventListener('click', function() {
        hideFilePreview();
        fileInput.value = '';
    });

    // Form submit handler
    uploadForm.addEventListener('submit', function(e) {
        e.preventDefault();
        
        if (!fileInput.files[0]) {
            showFlashMessage('Vui lòng chọn file trước khi upload', 'error');
            return;
        }

        // Show loading
        showLoading();
        
        // Submit form
        const formData = new FormData(uploadForm);
        
        fetch('/upload', {
            method: 'POST',
            body: formData
        })
        .then(response => {
            if (response.ok) {
                return response.text();
            } else {
                throw new Error('Upload failed');
            }
        })
        .then(html => {
            // Replace current page with result page
            document.open();
            document.write(html);
            document.close();
        })
        .catch(error => {
            hideLoading();
            showFlashMessage('Có lỗi xảy ra khi upload file. Vui lòng thử lại.', 'error');
            console.error('Upload error:', error);
        });
    });

    // Drag and drop functionality
    const fileInputLabel = document.querySelector('.file-input-label');
    
    fileInputLabel.addEventListener('dragover', function(e) {
        e.preventDefault();
        e.stopPropagation();
        fileInputLabel.classList.add('drag-over');
    });

    fileInputLabel.addEventListener('dragleave', function(e) {
        e.preventDefault();
        e.stopPropagation();
        fileInputLabel.classList.remove('drag-over');
    });

    fileInputLabel.addEventListener('drop', function(e) {
        e.preventDefault();
        e.stopPropagation();
        fileInputLabel.classList.remove('drag-over');
        
        const files = e.dataTransfer.files;
        if (files.length > 0) {
            const file = files[0];
            if (isValidFile(file)) {
                fileInput.files = files;
                showFilePreview(file);
            } else {
                showFlashMessage('Định dạng file không được hỗ trợ', 'error');
            }
        }
    });

    function showFilePreview(file) {
        fileName.textContent = file.name;
        fileSize.textContent = formatFileSize(file.size);
        filePreview.style.display = 'block';
        submitBtn.disabled = false;
        
        // Add animation
        filePreview.style.animation = 'slideIn 0.3s ease';
    }

    function hideFilePreview() {
        filePreview.style.display = 'none';
        submitBtn.disabled = true;
    }

    function showLoading() {
        loading.style.display = 'block';
        submitBtn.disabled = true;
        submitBtn.innerHTML = '<i class="fas fa-spinner fa-spin"></i><span>Đang xử lý...</span>';
    }

    function hideLoading() {
        loading.style.display = 'none';
        submitBtn.disabled = false;
        submitBtn.innerHTML = '<i class="fas fa-search"></i><span>Phân tích âm thanh</span>';
    }

    function isValidFile(file) {
        const allowedTypes = ['audio/wav', 'audio/mpeg', 'audio/flac', 'audio/mp4', 'audio/ogg'];
        const allowedExtensions = ['.wav', '.mp3', '.flac', '.m4a', '.ogg'];
        
        const fileExtension = '.' + file.name.split('.').pop().toLowerCase();
        return allowedTypes.includes(file.type) || allowedExtensions.includes(fileExtension);
    }

    function formatFileSize(bytes) {
        if (bytes === 0) return '0 Bytes';
        
        const k = 1024;
        const sizes = ['Bytes', 'KB', 'MB', 'GB'];
        const i = Math.floor(Math.log(bytes) / Math.log(k));
        
        return parseFloat((bytes / Math.pow(k, i)).toFixed(2)) + ' ' + sizes[i];
    }

    function showFlashMessage(message, type = 'info') {
        // Remove existing flash messages
        const existingMessages = document.querySelectorAll('.flash-message');
        existingMessages.forEach(msg => msg.remove());

        // Create new flash message
        const flashMessage = document.createElement('div');
        flashMessage.className = `flash-message ${type}`;
        flashMessage.innerHTML = `
            <i class="fas fa-${type === 'error' ? 'exclamation-circle' : 'info-circle'}"></i>
            ${message}
        `;

        // Add to flash messages container
        let flashContainer = document.querySelector('.flash-messages');
        if (!flashContainer) {
            flashContainer = document.createElement('div');
            flashContainer.className = 'flash-messages';
            document.body.appendChild(flashContainer);
        }

        flashContainer.appendChild(flashMessage);

        // Auto remove after 5 seconds
        setTimeout(() => {
            flashMessage.remove();
        }, 5000);
    }

    // Add CSS for drag over state
    const style = document.createElement('style');
    style.textContent = `
        .file-input-label.drag-over {
            border-color: #5a6fd8 !important;
            background: #f0f2ff !important;
            transform: scale(1.02);
        }
    `;
    document.head.appendChild(style);
});

// Audio preview functionality (if needed)
function createAudioPreview(file) {
    const audio = document.createElement('audio');
    audio.controls = true;
    audio.src = URL.createObjectURL(file);
    audio.style.width = '100%';
    audio.style.marginTop = '10px';
    
    return audio;
}

// Utility functions
function debounce(func, wait) {
    let timeout;
    return function executedFunction(...args) {
        const later = () => {
            clearTimeout(timeout);
            func(...args);
        };
        clearTimeout(timeout);
        timeout = setTimeout(later, wait);
    };
}

// API functions for future use
const API = {
    async predict(file) {
        const formData = new FormData();
        formData.append('file', file);
        
        try {
            const response = await fetch('/api/predict', {
                method: 'POST',
                body: formData
            });
            
            if (!response.ok) {
                throw new Error('Prediction failed');
            }
            
            return await response.json();
        } catch (error) {
            console.error('API Error:', error);
            throw error;
        }
    },
    
    async healthCheck() {
        try {
            const response = await fetch('/health');
            return await response.json();
        } catch (error) {
            console.error('Health check failed:', error);
            return { status: 'unhealthy' };
        }
    }
};

// Initialize health check on page load
document.addEventListener('DOMContentLoaded', function() {
    API.healthCheck().then(health => {
        if (health.status === 'healthy') {
            console.log('Server is healthy, model status:', health.model);
        } else {
            console.warn('Server health check failed');
        }
    });
});

