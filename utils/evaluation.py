"""
Evaluation utilities for Half-Truth HAD project
"""

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix, classification_report
)
from typing import Dict, List, Tuple, Optional, Union
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.optimize import brentq
from scipy.interpolate import interp1d


class MetricsCalculator:
    """Calculate various evaluation metrics"""
    
    def __init__(self):
        self.reset()
    
    def reset(self):
        """Reset all accumulated metrics"""
        self.predictions = []
        self.labels = []
        self.probabilities = []
        self.localization_results = []
    
    def update(self, predictions: np.ndarray, labels: np.ndarray, 
               probabilities: Optional[np.ndarray] = None,
               localization_results: Optional[List[Dict]] = None):
        """Update metrics with new batch of results"""
        self.predictions.extend(predictions.tolist())
        self.labels.extend(labels.tolist())
        
        if probabilities is not None:
            self.probabilities.extend(probabilities.tolist())
        
        if localization_results is not None:
            self.localization_results.extend(localization_results)
    
    def calculate_detection_metrics(self) -> Dict[str, float]:
        """Calculate detection metrics"""
        if not self.predictions or not self.labels:
            return {}
        
        predictions = np.array(self.predictions)
        labels = np.array(self.labels)
        
        metrics = {}
        
        # Basic classification metrics
        metrics['accuracy'] = accuracy_score(labels, predictions)
        metrics['precision'] = precision_score(labels, predictions, average='binary')
        metrics['recall'] = recall_score(labels, predictions, average='binary')
        metrics['f1_score'] = f1_score(labels, predictions, average='binary')
        
        # ROC metrics
        if self.probabilities:
            probabilities = np.array(self.probabilities)
            if len(probabilities.shape) > 1:
                probabilities = probabilities[:, 1]  # Get positive class probabilities
            
            metrics['auc_roc'] = roc_auc_score(labels, probabilities)
            
            # EER (Equal Error Rate)
            fpr, tpr, thresholds = roc_curve(labels, probabilities)
            fnr = 1 - tpr
            eer_threshold = thresholds[np.nanargmin(np.absolute((fnr - fpr)))]
            metrics['eer'] = eer_threshold
            
            # EER value
            eer_value = fpr[np.nanargmin(np.absolute((fnr - fpr)))]
            metrics['eer_value'] = eer_value
        
        return metrics
    
    def calculate_localization_metrics(self, tolerance: float = 0.1) -> Dict[str, float]:
        """Calculate localization metrics"""
        if not self.localization_results:
            return {}
        
        metrics = {}
        ious = []
        temporal_errors = []
        detection_rates = []
        
        for result in self.localization_results:
            predicted_regions = result.get('predicted_regions', [])
            ground_truth_regions = result.get('ground_truth_regions', [])
            
            if not predicted_regions or not ground_truth_regions:
                continue
            
            # Calculate IoU for each predicted region
            max_iou = 0
            min_temporal_error = float('inf')
            
            for pred_region in predicted_regions:
                for gt_region in ground_truth_regions:
                    iou = self._calculate_iou(pred_region, gt_region)
                    temporal_error = self._calculate_temporal_error(pred_region, gt_region)
                    
                    max_iou = max(max_iou, iou)
                    min_temporal_error = min(min_temporal_error, temporal_error)
            
            ious.append(max_iou)
            temporal_errors.append(min_temporal_error)
            detection_rates.append(1 if max_iou > 0.5 else 0)
        
        if ious:
            metrics['mean_iou'] = np.mean(ious)
            metrics['median_iou'] = np.median(ious)
            metrics['std_iou'] = np.std(ious)
        
        if temporal_errors:
            metrics['mean_temporal_error'] = np.mean(temporal_errors)
            metrics['median_temporal_error'] = np.median(temporal_errors)
            metrics['std_temporal_error'] = np.std(temporal_errors)
        
        if detection_rates:
            metrics['detection_rate'] = np.mean(detection_rates)
        
        return metrics
    
    def _calculate_iou(self, region1: Tuple[float, float], 
                      region2: Tuple[float, float]) -> float:
        """Calculate Intersection over Union for two regions"""
        start1, end1 = region1
        start2, end2 = region2
        
        # Calculate intersection
        intersection_start = max(start1, start2)
        intersection_end = min(end1, end2)
        intersection = max(0, intersection_end - intersection_start)
        
        # Calculate union
        union = (end1 - start1) + (end2 - start2) - intersection
        
        return intersection / union if union > 0 else 0
    
    def _calculate_temporal_error(self, region1: Tuple[float, float],
                                region2: Tuple[float, float]) -> float:
        """Calculate temporal error between two regions"""
        start1, end1 = region1
        start2, end2 = region2
        
        # Calculate center points
        center1 = (start1 + end1) / 2
        center2 = (start2 + end2) / 2
        
        return abs(center1 - center2)
    
    def get_confusion_matrix(self) -> np.ndarray:
        """Get confusion matrix"""
        if not self.predictions or not self.labels:
            return np.array([])
        
        return confusion_matrix(self.labels, self.predictions)
    
    def get_classification_report(self) -> str:
        """Get detailed classification report"""
        if not self.predictions or not self.labels:
            return ""
        
        return classification_report(
            self.labels, 
            self.predictions,
            target_names=['Authentic', 'Manipulated']
        )


class Evaluator:
    """Main evaluator class for HAD models"""
    
    def __init__(self, device: str = 'cpu'):
        self.device = device
        self.metrics_calculator = MetricsCalculator()
    
    def evaluate_model(self, model: torch.nn.Module, 
                      dataloader: torch.utils.data.DataLoader,
                      criterion: torch.nn.Module,
                      return_predictions: bool = False) -> Dict:
        """Evaluate model on dataset"""
        
        model.eval()
        self.metrics_calculator.reset()
        
        total_loss = 0.0
        all_predictions = []
        all_labels = []
        all_probabilities = []
        
        with torch.no_grad():
            for batch_idx, (features, labels, metadata) in enumerate(dataloader):
                features = features.to(self.device)
                labels = labels.to(self.device)
                
                # Forward pass
                outputs = model(features)
                loss = criterion(outputs, labels)
                
                # Get predictions
                probabilities = torch.softmax(outputs, dim=1)
                predictions = torch.argmax(outputs, dim=1)
                
                # Update metrics
                self.metrics_calculator.update(
                    predictions.cpu().numpy(),
                    labels.cpu().numpy(),
                    probabilities.cpu().numpy()
                )
                
                total_loss += loss.item()
                
                if return_predictions:
                    all_predictions.extend(predictions.cpu().numpy())
                    all_labels.extend(labels.cpu().numpy())
                    all_probabilities.extend(probabilities.cpu().numpy())
        
        # Calculate metrics
        detection_metrics = self.metrics_calculator.calculate_detection_metrics()
        localization_metrics = self.metrics_calculator.calculate_localization_metrics()
        
        results = {
            'loss': total_loss / len(dataloader),
            'detection_metrics': detection_metrics,
            'localization_metrics': localization_metrics,
            'confusion_matrix': self.metrics_calculator.get_confusion_matrix(),
            'classification_report': self.metrics_calculator.get_classification_report()
        }
        
        if return_predictions:
            results['predictions'] = all_predictions
            results['labels'] = all_labels
            results['probabilities'] = all_probabilities
        
        return results
    
    def evaluate_localization(self, model: torch.nn.Module,
                            dataloader: torch.utils.data.DataLoader,
                            localization_threshold: float = 0.5) -> Dict:
        """Evaluate model's localization capabilities"""
        
        model.eval()
        localization_results = []
        
        with torch.no_grad():
            for features, labels, metadata in dataloader:
                features = features.to(self.device)
                
                # Get model predictions with attention/activation maps
                if hasattr(model, 'get_attention_maps'):
                    attention_maps = model.get_attention_maps(features)
                    
                    for i, (attention_map, meta) in enumerate(zip(attention_maps, metadata)):
                        if meta.get('manipulation_details'):
                            # Extract predicted regions from attention map
                            predicted_regions = self._extract_regions_from_attention(
                                attention_map, localization_threshold
                            )
                            
                            # Get ground truth regions
                            gt_regions = self._extract_ground_truth_regions(meta)
                            
                            localization_results.append({
                                'predicted_regions': predicted_regions,
                                'ground_truth_regions': gt_regions,
                                'sample_id': meta.get('sample_id', 'unknown')
                            })
        
        # Calculate localization metrics
        metrics_calc = MetricsCalculator()
        metrics_calc.localization_results = localization_results
        localization_metrics = metrics_calc.calculate_localization_metrics()
        
        return {
            'localization_metrics': localization_metrics,
            'localization_results': localization_results
        }
    
    def _extract_regions_from_attention(self, attention_map: torch.Tensor,
                                      threshold: float) -> List[Tuple[float, float]]:
        """Extract regions from attention map"""
        # Convert attention map to numpy
        if isinstance(attention_map, torch.Tensor):
            attention_map = attention_map.cpu().numpy()
        
        # Find regions above threshold
        regions = []
        above_threshold = attention_map > threshold
        
        # Simple region extraction (can be improved)
        if np.any(above_threshold):
            # Find start and end points
            indices = np.where(above_threshold)[0]
            if len(indices) > 0:
                start_idx = indices[0]
                end_idx = indices[-1]
                
                # Convert to time (assuming 16kHz sample rate)
                start_time = start_idx / 16000.0
                end_time = end_idx / 16000.0
                
                regions.append((start_time, end_time))
        
        return regions
    
    def _extract_ground_truth_regions(self, metadata: Dict) -> List[Tuple[float, float]]:
        """Extract ground truth regions from metadata"""
        regions = []
        
        manipulation_details = metadata.get('manipulation_details')
        if manipulation_details:
            start_time = manipulation_details.get('start_time', 0)
            end_time = manipulation_details.get('end_time', 0)
            if start_time < end_time:
                regions.append((start_time, end_time))
        
        return regions
    
    def plot_confusion_matrix(self, confusion_matrix: np.ndarray,
                            save_path: Optional[str] = None) -> None:
        """Plot confusion matrix"""
        plt.figure(figsize=(8, 6))
        sns.heatmap(confusion_matrix, annot=True, fmt='d', cmap='Blues',
                   xticklabels=['Authentic', 'Manipulated'],
                   yticklabels=['Authentic', 'Manipulated'])
        plt.title('Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_roc_curve(self, labels: np.ndarray, probabilities: np.ndarray,
                      save_path: Optional[str] = None) -> None:
        """Plot ROC curve"""
        fpr, tpr, _ = roc_curve(labels, probabilities)
        auc_score = roc_auc_score(labels, probabilities)
        
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, color='darkorange', lw=2, 
                label=f'ROC curve (AUC = {auc_score:.2f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('Receiver Operating Characteristic (ROC) Curve')
        plt.legend(loc="lower right")
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def generate_report(self, results: Dict, save_path: Optional[str] = None) -> str:
        """Generate evaluation report"""
        report = []
        report.append("=" * 50)
        report.append("HALF-TRUTH HAD EVALUATION REPORT")
        report.append("=" * 50)
        report.append("")
        
        # Detection metrics
        detection_metrics = results.get('detection_metrics', {})
        if detection_metrics:
            report.append("DETECTION METRICS:")
            report.append("-" * 20)
            for metric, value in detection_metrics.items():
                report.append(f"{metric.upper()}: {value:.4f}")
            report.append("")
        
        # Localization metrics
        localization_metrics = results.get('localization_metrics', {})
        if localization_metrics:
            report.append("LOCALIZATION METRICS:")
            report.append("-" * 20)
            for metric, value in localization_metrics.items():
                report.append(f"{metric.upper()}: {value:.4f}")
            report.append("")
        
        # Classification report
        classification_report = results.get('classification_report', '')
        if classification_report:
            report.append("CLASSIFICATION REPORT:")
            report.append("-" * 20)
            report.append(classification_report)
            report.append("")
        
        # Confusion matrix
        confusion_matrix = results.get('confusion_matrix')
        if confusion_matrix is not None and confusion_matrix.size > 0:
            report.append("CONFUSION MATRIX:")
            report.append("-" * 20)
            report.append(f"True Negatives: {confusion_matrix[0, 0]}")
            report.append(f"False Positives: {confusion_matrix[0, 1]}")
            report.append(f"False Negatives: {confusion_matrix[1, 0]}")
            report.append(f"True Positives: {confusion_matrix[1, 1]}")
            report.append("")
        
        report_text = "\n".join(report)
        
        if save_path:
            with open(save_path, 'w', encoding='utf-8') as f:
                f.write(report_text)
        
        return report_text


def compare_models(results_dict: Dict[str, Dict]) -> str:
    """Compare multiple models' results"""
    report = []
    report.append("=" * 60)
    report.append("MODEL COMPARISON REPORT")
    report.append("=" * 60)
    report.append("")
    
    # Create comparison table
    report.append(f"{'Model':<20} {'Accuracy':<10} {'F1-Score':<10} {'AUC':<10} {'EER':<10}")
    report.append("-" * 60)
    
    for model_name, results in results_dict.items():
        detection_metrics = results.get('detection_metrics', {})
        accuracy = detection_metrics.get('accuracy', 0)
        f1_score = detection_metrics.get('f1_score', 0)
        auc_roc = detection_metrics.get('auc_roc', 0)
        eer_value = detection_metrics.get('eer_value', 0)
        
        report.append(f"{model_name:<20} {accuracy:<10.4f} {f1_score:<10.4f} {auc_roc:<10.4f} {eer_value:<10.4f}")
    
    report.append("")
    
    # Find best model for each metric
    best_accuracy = max(results_dict.items(), 
                       key=lambda x: x[1].get('detection_metrics', {}).get('accuracy', 0))
    best_f1 = max(results_dict.items(), 
                 key=lambda x: x[1].get('detection_metrics', {}).get('f1_score', 0))
    best_auc = max(results_dict.items(), 
                  key=lambda x: x[1].get('detection_metrics', {}).get('auc_roc', 0))
    
    report.append("BEST PERFORMING MODELS:")
    report.append("-" * 20)
    report.append(f"Best Accuracy: {best_accuracy[0]} ({best_accuracy[1]['detection_metrics'].get('accuracy', 0):.4f})")
    report.append(f"Best F1-Score: {best_f1[0]} ({best_f1[1]['detection_metrics'].get('f1_score', 0):.4f})")
    report.append(f"Best AUC: {best_auc[0]} ({best_auc[1]['detection_metrics'].get('auc_roc', 0):.4f})")
    
    return "\n".join(report)
