#!/usr/bin/env python3
"""
Training script for large dataset (53K+ videos)
"""

import os
import sys
import json
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from pathlib import Path
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
import time
import shutil

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

from models.advanced_models import HighAccuracyCNN, EnsembleModel
from utils.had_dataset import HADRealDataset
from utils.evaluation import Evaluator, MetricsCalculator
from utils.audio_processing import FeatureExtractor

def train_large_dataset():
    """Train model with large dataset (53K+ videos)"""
    
    print("Training with Large Dataset (53K+ videos)")
    print("=" * 60)
    
    # Load config
    config_path = project_root / 'configs' / 'large_dataset_config.json'
    with open(config_path, 'r') as f:
        config = json.load(f)
    
    print("Training Configuration:")
    print(f"   Model: {config['model']['name']}")
    print(f"   Epochs: {config['training']['num_epochs']}")
    print(f"   Batch size: {config['data']['batch_size']}")
    print(f"   Learning rate: {config['optimizer']['params']['lr']}")
    print(f"   Workers: {config['data']['num_workers']}")
    
    # Setup device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"   Device: {device}")
    
    if device.type == 'cuda':
        print(f"   GPU: {torch.cuda.get_device_name(0)}")
        print(f"   GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    
    # Create output directory
    output_dir = Path(config['output_dir'])
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Combine and load dataset
    print("\nCombining Half-Truth dataset (HAD_train + HAD_val + HAD_dev)...")
    start_time = time.time()
    
    # Combine datasets
    datasets_to_combine = [
        "data/HAD_train",
        "data/HAD_val", 
        "data/HAD_dev"
    ]
    
    combined_data_path = "data/HAD_combined"
    combined_label_file = "HAD_combined_label.txt"
    
    # Create combined directory
    combined_dir = Path(combined_data_path)
    combined_dir.mkdir(parents=True, exist_ok=True)
    
    total_files = 0
    label_lines = []
    
    for dataset_dir in datasets_to_combine:
        dataset_path = Path(dataset_dir)
        if not dataset_path.exists():
            print(f"WARNING: {dataset_dir} not found, skipping...")
            continue
            
        print(f"   Processing {dataset_dir}...")
        
        # Copy audio files
        audio_files = list(dataset_path.glob("*.wav"))
        for audio_file in audio_files:
            dst_path = combined_dir / audio_file.name
            if not dst_path.exists():  # Avoid duplicates
                shutil.copy2(audio_file, dst_path)
                total_files += 1
        
        # Read label file
        label_file = dataset_path / "HAD_train_label.txt"
        if label_file.exists():
            with open(label_file, 'r') as f:
                lines = f.readlines()
                label_lines.extend(lines)
                print(f"      Added {len(lines)} labels")
        else:
            print(f"      WARNING: No label file found in {dataset_dir}")
    
    # Write combined label file
    combined_label_path = combined_dir / combined_label_file
    with open(combined_label_path, 'w') as f:
        f.writelines(label_lines)
    
    print(f"   Combined dataset: {total_files} files, {len(label_lines)} labels")
    
    # Load combined dataset
    print("Loading combined dataset...")
    dataset = HADRealDataset(
        data_path=combined_data_path,
        label_file=combined_label_file,
        feature_type=config['data']['feature_type'],
        max_length=config['data']['max_length']
    )
    
    load_time = time.time() - start_time
    print(f"Dataset loaded in {load_time:.2f} seconds")
    print(f"   Total samples: {len(dataset):,}")
    
    # Split dataset (80% train, 10% val, 10% test)
    train_size = int(0.8 * len(dataset))
    val_size = int(0.1 * len(dataset))
    test_size = len(dataset) - train_size - val_size
    
    train_dataset, val_dataset, test_dataset = torch.utils.data.random_split(
        dataset, [train_size, val_size, test_size]
    )
    
    print(f"Dataset Split:")
    print(f"   Train: {len(train_dataset):,} samples ({len(train_dataset)/len(dataset)*100:.1f}%)")
    print(f"   Validation: {len(val_dataset):,} samples ({len(val_dataset)/len(dataset)*100:.1f}%)")
    print(f"   Test: {len(test_dataset):,} samples ({len(test_dataset)/len(dataset)*100:.1f}%)")
    
    # Create dataloaders
    print("\nCreating dataloaders...")
    train_loader = DataLoader(
        train_dataset, 
        batch_size=config['data']['batch_size'], 
        shuffle=True,
        num_workers=config['data']['num_workers'],
        pin_memory=True if device.type == 'cuda' else False
    )
    
    val_loader = DataLoader(
        val_dataset, 
        batch_size=config['data']['batch_size'], 
        shuffle=False,
        num_workers=config['data']['num_workers'],
        pin_memory=True if device.type == 'cuda' else False
    )
    
    test_loader = DataLoader(
        test_dataset, 
        batch_size=config['data']['batch_size'], 
        shuffle=False,
        num_workers=config['data']['num_workers'],
        pin_memory=True if device.type == 'cuda' else False
    )
    
    print(f"Dataloaders created")
    print(f"   Train batches: {len(train_loader):,}")
    print(f"   Val batches: {len(val_loader):,}")
    print(f"   Test batches: {len(test_loader):,}")
    
    # Create model
    print("\nCreating model...")
    model_config = config['model']
    model_name = model_config['name']
    params = model_config['params']
    
    if model_name == "high_accuracy_cnn":
        model = HighAccuracyCNN(**params)
    elif model_name == "ensemble_model":
        model = EnsembleModel(**params)
    else:
        raise ValueError(f"Unknown model: {model_name}")
    
    model = model.to(device)
    print(f"Model created: {model_name}")
    print(f"   Parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Setup optimizer and scheduler
    optimizer_config = config['optimizer']
    if optimizer_config['name'] == 'adamw':
        optimizer = optim.AdamW(
            model.parameters(),
            lr=optimizer_config['params']['lr'],
            weight_decay=optimizer_config['params']['weight_decay'],
            betas=optimizer_config['params']['betas']
        )
    else:
        optimizer = optim.Adam(model.parameters(), lr=optimizer_config['params']['lr'])
    
    # Setup scheduler
    scheduler_config = config['scheduler']
    if scheduler_config['name'] == 'cosine_annealing':
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer, 
            T_max=scheduler_config['params']['T_max'],
            eta_min=scheduler_config['params']['eta_min']
        )
    else:
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='max', factor=0.5, patience=5
        )
    
    # Loss function
    criterion = nn.CrossEntropyLoss()
    
    # Training loop
    print(f"\nStarting training for {config['training']['num_epochs']} epochs...")
    print("=" * 60)
    
    best_val_acc = 0.0
    train_losses = []
    val_accuracies = []
    start_epoch_time = time.time()
    
    for epoch in range(config['training']['num_epochs']):
        epoch_start = time.time()
        
        # Training phase
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        
        train_pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{config["training"]["num_epochs"]}')
        
        for batch_idx, (features, labels, metadata) in enumerate(train_pbar):
            features = features.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            
            optimizer.zero_grad()
            outputs = model(features)
            loss = criterion(outputs, labels)
            loss.backward()
            
            # Gradient clipping
            if config['training']['grad_clip'] > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), config['training']['grad_clip'])
            
            optimizer.step()
            
            train_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            train_total += labels.size(0)
            train_correct += (predicted == labels).sum().item()
            
            # Update progress bar
            if batch_idx % config['training']['log_interval'] == 0:
                train_pbar.set_postfix({
                    'Loss': f'{loss.item():.4f}',
                    'Acc': f'{100 * train_correct / train_total:.2f}%',
                    'LR': f'{optimizer.param_groups[0]["lr"]:.6f}'
                })
        
        train_loss /= len(train_loader)
        train_acc = 100 * train_correct / train_total
        
        # Validation phase
        model.eval()
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for features, labels, metadata in tqdm(val_loader, desc='Validation', leave=False):
                features = features.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                
                outputs = model(features)
                _, predicted = torch.max(outputs.data, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()
        
        val_acc = 100 * val_correct / val_total
        
        # Update scheduler
        if scheduler_config['name'] == 'cosine_annealing':
            scheduler.step()
        else:
            scheduler.step(val_acc)
        
        # Store metrics
        train_losses.append(train_loss)
        val_accuracies.append(val_acc)
        
        epoch_time = time.time() - epoch_start
        
        # Print epoch results
        print(f'Epoch {epoch+1:3d}: Train Loss={train_loss:.4f}, Train Acc={train_acc:.2f}%, Val Acc={val_acc:.2f}%, Time={epoch_time:.1f}s')
        
        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': val_acc,
                'config': config
            }, output_dir / 'best_model.pth')
            print(f'   🎉 New best model saved! Validation accuracy: {val_acc:.2f}%')
        
        # Save checkpoint
        if (epoch + 1) % config['training']['save_interval'] == 0:
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'train_loss': train_loss,
                'val_acc': val_acc,
                'config': config
            }, output_dir / f'checkpoint_epoch_{epoch+1}.pth')
        
        # Early stopping
        if epoch > config['training']['early_stopping_patience']:
            if val_acc < max(val_accuracies[-config['training']['early_stopping_patience']:]):
                print(f'   Early stopping at epoch {epoch+1}')
                break
    
    total_time = time.time() - start_epoch_time
    print(f"\nTraining completed in {total_time/3600:.2f} hours")
    
    # Save final model
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'train_loss': train_loss,
        'val_acc': val_acc,
        'config': config
    }, output_dir / 'final_model.pth')
    
    # Test final model
    print("\n🧪 Testing final model...")
    model.eval()
    test_correct = 0
    test_total = 0
    
    with torch.no_grad():
        for features, labels, metadata in tqdm(test_loader, desc='Testing'):
            features = features.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            
            outputs = model(features)
            _, predicted = torch.max(outputs.data, 1)
            test_total += labels.size(0)
            test_correct += (predicted == labels).sum().item()
    
    test_acc = 100 * test_correct / test_total
    print(f'Final Results:')
    print(f'   Best validation accuracy: {best_val_acc:.2f}%')
    print(f'   Final test accuracy: {test_acc:.2f}%')
    
    # Plot training curves
    plt.figure(figsize=(15, 5))
    
    plt.subplot(1, 3, 1)
    plt.plot(train_losses)
    plt.title('Training Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.grid(True)
    
    plt.subplot(1, 3, 2)
    plt.plot(val_accuracies)
    plt.title('Validation Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy (%)')
    plt.grid(True)
    
    plt.subplot(1, 3, 3)
    plt.plot(train_losses, label='Train Loss')
    plt.plot(val_accuracies, label='Val Accuracy')
    plt.title('Training Progress')
    plt.xlabel('Epoch')
    plt.legend()
    plt.grid(True)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'training_curves.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"\nTraining completed successfully!")
    print(f"Results saved to: {output_dir}")
    print(f"Best model: {output_dir}/best_model.pth")
    print(f"Training curves: {output_dir}/training_curves.png")

if __name__ == '__main__':
    train_large_dataset()
