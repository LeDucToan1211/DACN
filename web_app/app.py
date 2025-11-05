#!/usr/bin/env python3
"""
Flask Web App for Audio Deepfake Detection
"""

import os
import sys
import torch
import json
import librosa
import numpy as np
from pathlib import Path
from flask import Flask, render_template, request, jsonify, redirect, url_for, flash
from werkzeug.utils import secure_filename
import soundfile as sf

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

from models.baseline_models import SimpleCNN, ResNetAudio, AttentionCNN, LSTMClassifier
from models.advanced_models import HighAccuracyCNN, EnsembleModel, TransformerAudioModel
from models.segment_analyzer import SegmentAnalyzer
from utils.audio_processing import FeatureExtractor

app = Flask(__name__)
app.config['SECRET_KEY'] = 'your-secret-key-here'
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 50 * 1024 * 1024  # 50MB max file size

# Allowed file extensions
ALLOWED_EXTENSIONS = {'wav', 'mp3', 'flac', 'm4a', 'ogg'}

# Global variables for model
model = None
feature_extractor = None
segment_analyzer = None
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def allowed_file(filename):
    """Check if file extension is allowed"""
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def load_model():
    """Load the trained model"""
    global model, feature_extractor, segment_analyzer
    
    try:
        print("Starting model loading...")  # Debug log
        
        # Load config
        config_path = project_root / 'configs' / 'large_dataset_config.json'
        if not config_path.exists():
            config_path = project_root / 'configs' / 'default_config.json'
        print(f"Config path: {config_path}")  # Debug log
        print(f"Config exists: {config_path.exists()}")  # Debug log
        
        with open(config_path, 'r') as f:
            config = json.load(f)
        
        print(f"Config loaded successfully")  # Debug log
        
        # Create model
        model_config = config['model']
        model_name = model_config['name']
        params = model_config.get('params', {})
        
        print(f"Model name: {model_name}, params: {params}")  # Debug log
        
        if model_name == "simple_cnn":
            model = SimpleCNN(**params)
        elif model_name == "resnet_audio":
            model = ResNetAudio(**params)
        elif model_name == "attention_cnn":
            model = AttentionCNN(**params)
        elif model_name == "lstm_classifier":
            model = LSTMClassifier(**params)
        elif model_name == "high_accuracy_cnn":
            model = HighAccuracyCNN(**params)
        elif model_name == "ensemble_model":
            model = EnsembleModel(**params)
        elif model_name == "transformer_audio":
            model = TransformerAudioModel(**params)
        else:
            raise ValueError(f"Unknown model: {model_name}")
        
        print("Model initialized")  # Debug log
        
        # Load weights - try large_dataset first, then default
        model_path = project_root / 'experiments' / 'large_dataset' / 'best_model.pth'
        if not model_path.exists():
            model_path = project_root / 'experiments' / 'large_dataset' / 'final_model.pth'
        if not model_path.exists():
            model_path = project_root / 'experiments' / 'default' / 'best_model.pth'
        if not model_path.exists():
            model_path = project_root / 'experiments' / 'default' / 'final_model.pth'
        
        print(f"Looking for model at: {model_path}")
        print(f"Model exists: {model_path.exists()}")
        
        if model_path.exists():
            print("Loading model weights...")  # Debug log
            checkpoint = torch.load(model_path, map_location=device)
            model.load_state_dict(checkpoint['model_state_dict'])
            model.to(device)
            model.eval()
            
            # Initialize feature extractor
            feature_extractor = FeatureExtractor(
                sample_rate=16000,
                n_fft=1024,
                hop_length=256,
                n_mels=80
            )
            
            # Initialize segment analyzer
            segment_analyzer = SegmentAnalyzer(
                model=model,
                feature_extractor=feature_extractor,
                device=device,
                segment_length=1.0,  # 1 second segments
                overlap=0.5  # 50% overlap
            )
            
            print(f"Model loaded successfully: {model_name}")
            print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
            print("Segment analyzer initialized")
            return True
        else:
            print(f"Model file not found: {model_path}")
            return False
            
    except Exception as e:
        print(f"Error loading model: {e}")
        import traceback
        traceback.print_exc()
        return False

def preprocess_audio(audio_path, max_length=10.0):
    """Preprocess audio file for prediction"""
    try:
        print(f"Preprocessing audio: {audio_path}")  # Debug log
        
        # Load audio
        audio, sr = librosa.load(audio_path, sr=16000, mono=True)
        print(f"Audio loaded: shape={audio.shape}, sr={sr}")  # Debug log
        
        # Truncate or pad to max_length
        max_samples = int(max_length * 16000)
        if len(audio) > max_samples:
            audio = audio[:max_samples]
        else:
            audio = np.pad(audio, (0, max_samples - len(audio)), mode='constant')
        
        print(f"Audio after padding: shape={audio.shape}")  # Debug log
        
        # Extract mel spectrogram
        mel_spec = feature_extractor.extract_mel_spectrogram(audio)
        print(f"Mel spectrogram shape: {mel_spec.shape}")  # Debug log
        
        # Convert to tensor and add channel dimension
        features = torch.from_numpy(mel_spec).float()
        if len(features.shape) == 2:  # (height, width)
            features = features.unsqueeze(0)  # (1, height, width)
        
        # Add batch dimension
        features = features.unsqueeze(0)  # (1, 1, height, width)
        
        print(f"Final features shape: {features.shape}")  # Debug log
        
        return features.to(device)
        
    except Exception as e:
        print(f"Error preprocessing audio: {e}")
        import traceback
        traceback.print_exc()
        return None

def predict_audio(audio_path):
    """Predict if audio is authentic or manipulated"""
    try:
        print(f"Starting prediction for: {audio_path}")  # Debug log
        
        if model is None:
            print("Model is None")  # Debug log
            return None, "Model not loaded"
        
        print("Model is loaded, preprocessing audio...")  # Debug log
        
        # Preprocess audio
        features = preprocess_audio(audio_path)
        if features is None:
            print("Preprocessing failed")  # Debug log
            return None, "Error preprocessing audio"
        
        print(f"Features ready, shape: {features.shape}")  # Debug log
        
        # Make prediction
        with torch.no_grad():
            print("Making model prediction...")  # Debug log
            outputs = model(features)
            print(f"Model outputs: {outputs}")  # Debug log
            
            probabilities = torch.softmax(outputs, dim=1)
            predicted_class = torch.argmax(outputs, dim=1).item()
            confidence = probabilities.max().item()
            
            print(f"Predicted class: {predicted_class}, confidence: {confidence}")  # Debug log
        
        # Interpret results
        if predicted_class == 0:
            result = "Manipulated (Giả)"
            confidence_percent = confidence * 100
        else:
            result = "Authentic (Thật)"
            confidence_percent = confidence * 100
        
        print(f"Final result: {result}, confidence: {confidence_percent}%")  # Debug log
        
        return {
            'prediction': result,
            'confidence': confidence_percent,
            'class_id': predicted_class,
            'probabilities': {
                'manipulated': probabilities[0][0].item() * 100,
                'authentic': probabilities[0][1].item() * 100
            }
        }, None
        
    except Exception as e:
        print(f"Error during prediction: {e}")
        import traceback
        traceback.print_exc()
        return None, str(e)

def analyze_audio_segments(audio_path):
    """Analyze audio with segment-level detection"""
    try:
        print(f"Starting segment analysis for: {audio_path}")  # Debug log
        
        if segment_analyzer is None:
            print("Segment analyzer is None")  # Debug log
            return None, "Segment analyzer not loaded"
        
        print("Segment analyzer is loaded, analyzing segments...")  # Debug log
        
        # Analyze segments
        analysis_result = segment_analyzer.analyze_audio_segments(audio_path)
        
        if analysis_result is None:
            print("Segment analysis failed")  # Debug log
            return None, "Error in segment analysis"
        
        print(f"Segment analysis completed: {analysis_result['total_segments']} segments analyzed")  # Debug log
        
        return analysis_result, None
        
    except Exception as e:
        print(f"Error during segment analysis: {e}")
        import traceback
        traceback.print_exc()
        return None, str(e)

@app.route('/')
def index():
    """Main page"""
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload_file():
    """Handle file upload and prediction"""
    print("Upload route called")  # Debug log
    
    if 'file' not in request.files:
        print("No file in request")  # Debug log
        flash('No file selected')
        return redirect(request.url)
    
    file = request.files['file']
    if file.filename == '':
        print("Empty filename")  # Debug log
        flash('No file selected')
        return redirect(request.url)
    
    print(f"File received: {file.filename}")  # Debug log
    
    if file and allowed_file(file.filename):
        try:
            # Secure filename
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            
            print(f"Saving file to: {filepath}")  # Debug log
            
            # Create uploads directory if it doesn't exist
            os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
            
            # Save file
            file.save(filepath)
            print(f"File saved successfully")  # Debug log
            
            # Check if model is loaded
            if model is None:
                print("Model not loaded, attempting to load...")  # Debug log
                load_model()
            
            # Make prediction (with segment analysis)
            print("Making prediction...")  # Debug log
            result, error = analyze_audio_segments(filepath)
            
            if error:
                print(f"Prediction error: {error}")  # Debug log
                flash(f'Error: {error}')
                return redirect(url_for('index'))
            
            print(f"Prediction successful: {result}")  # Debug log
            
            # Clean up uploaded file
            try:
                os.remove(filepath)
            except:
                pass
            
            # Calculate correct probabilities based on overall prediction
            if result['overall_class_id'] == 0:  # Manipulated
                manipulated_prob = result['overall_confidence']
                authentic_prob = 100 - result['overall_confidence']
            else:  # Authentic
                authentic_prob = result['overall_confidence']
                manipulated_prob = 100 - result['overall_confidence']
            
            return render_template('result.html', 
                                 filename=filename,
                                 result=result,
                                 confidence=result['overall_confidence'],
                                 prediction=result['overall_prediction'],
                                 probabilities={
                                     'manipulated': manipulated_prob,
                                     'authentic': authentic_prob
                                 },
                                 segments=result['segments'],
                                 timeline=result['timeline'],
                                 duration=result['duration'],
                                 total_segments=result['total_segments'])
            
        except Exception as e:
            print(f"Exception in upload: {str(e)}")  # Debug log
            import traceback
            traceback.print_exc()
            flash(f'Error processing file: {str(e)}')
            return redirect(url_for('index'))
    else:
        print(f"Invalid file type: {file.filename}")  # Debug log
        flash('Invalid file type. Please upload WAV, MP3, FLAC, M4A, or OGG files.')
        return redirect(url_for('index'))

@app.route('/api/predict', methods=['POST'])
def api_predict():
    """API endpoint for prediction"""
    if 'file' not in request.files:
        return jsonify({'error': 'No file provided'}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    
    if file and allowed_file(file.filename):
        try:
            # Save file temporarily
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)
            
            # Make prediction
            result, error = predict_audio(filepath)
            
            # Clean up
            try:
                os.remove(filepath)
            except:
                pass
            
            if error:
                return jsonify({'error': error}), 500
            
            return jsonify(result)
            
        except Exception as e:
            return jsonify({'error': str(e)}), 500
    else:
        return jsonify({'error': 'Invalid file type'}), 400

@app.route('/health')
def health_check():
    """Health check endpoint"""
    model_status = "loaded" if model is not None else "not loaded"
    return jsonify({
        'status': 'healthy',
        'model': model_status,
        'device': str(device)
    })

if __name__ == '__main__':
    # Load model on startup
    print("Loading model...")
    if load_model():
        print("Model loaded successfully!")
        print(f"Device: {device}")
        print("Starting web server...")
        app.run(debug=True, host='0.0.0.0', port=5000)
    else:
        print("Failed to load model. Please check model files.")
        print("Starting web server without model...")
        app.run(debug=True, host='0.0.0.0', port=5000)

