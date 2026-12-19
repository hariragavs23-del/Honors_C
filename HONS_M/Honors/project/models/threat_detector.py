"""
Threat detection module combining Random Forest and Autoencoder.
Provides hybrid classification and anomaly detection for IIoT threats.
"""

import logging
import numpy as np
import pickle
from typing import Dict, Tuple, Optional, List
from pathlib import Path

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Set random seed for reproducibility
np.random.seed(42)


class ThreatDetector:
    """
    Hybrid threat detector combining classification and anomaly detection.
    Uses Random Forest for known threats and Autoencoder for unknown threats.
    """
    
    def __init__(
        self,
        classifier=None,
        autoencoder=None,
        classifier_weight: float = 0.6,
        anomaly_weight: float = 0.4,
        confidence_threshold: float = 0.7
    ):
        """
        Initialize threat detector.
        
        Args:
            classifier: Trained classifier model (e.g., Random Forest)
            autoencoder: Trained autoencoder model
            classifier_weight: Weight for classifier predictions
            anomaly_weight: Weight for anomaly detection
            confidence_threshold: Minimum confidence for threat alerts
        """
        self.classifier = classifier
        self.autoencoder = autoencoder
        self.classifier_weight = classifier_weight
        self.anomaly_weight = anomaly_weight
        self.confidence_threshold = confidence_threshold
        
        # Threat severity mapping
        self.severity_map = {
            'Normal': 0,
            'Reconnaissance': 1,
            'Malware': 3,
            'MITM': 4,
            'DDoS': 5
        }
        
        # Label mapping (will be set during initialization)
        self.label_names = None
    
    def set_label_names(self, label_names: List[str]) -> None:
        """
        Set label names for threat types.
        
        Args:
            label_names: List of label names
        """
        self.label_names = label_names
        logger.info(f"Set label names: {label_names}")
    
    def predict(
        self,
        X: np.ndarray,
        return_details: bool = False,
        epsilon: Optional[float] = None
    ) -> Tuple[np.ndarray, Optional[Dict]]:
        """
        Make threat predictions using hybrid approach.
        
        Args:
            X: Input features
            return_details: Whether to return detailed predictions
            
        Returns:
            Tuple of (predictions, details_dict)
        """
        n_samples = len(X)
        
        # Initialize predictions
        predictions = np.zeros(n_samples, dtype=int)
        confidences = np.zeros(n_samples)
        anomaly_scores = np.zeros(n_samples)
        
        # Get classifier predictions
        if self.classifier is not None:
            try:
                class_probabilities = self.classifier.predict_proba(X)

                # Optionally add DP Gaussian noise to predicted probabilities
                if epsilon is not None:
                    # noise scale inversely proportional to epsilon, clipped to 0.5
                    noise_scale = min(1.0 / (epsilon + 1e-8), 0.5)
                    noise = np.random.normal(0.0, noise_scale, class_probabilities.shape)
                    noisy_proba = class_probabilities + noise
                    # Clip and renormalize rows to valid probability distributions
                    noisy_proba = np.clip(noisy_proba, 0.0, 1.0)
                    row_sums = noisy_proba.sum(axis=1, keepdims=True) + 1e-12
                    class_probabilities = noisy_proba / row_sums

                # Derive class predictions and confidences from (possibly noisy) probabilities
                class_predictions = np.argmax(class_probabilities, axis=1)
                class_confidences = np.max(class_probabilities, axis=1)
                
            except Exception as e:
                logger.warning(f"Classifier prediction failed: {e}")
                class_predictions = np.zeros(n_samples, dtype=int)
                class_confidences = np.zeros(n_samples)
        else:
            class_predictions = np.zeros(n_samples, dtype=int)
            class_confidences = np.zeros(n_samples)
        
        # Get anomaly scores
        if self.autoencoder is not None:
            try:
                reconstruction_errors = self.autoencoder.reconstruction_error(X)
                
                # Normalize errors to [0, 1] range for scoring
                if self.autoencoder.threshold is not None:
                    anomaly_scores = np.clip(
                        reconstruction_errors / self.autoencoder.threshold,
                        0, 1
                    )
                else:
                    # Use z-score normalization if no threshold
                    mean_error = np.mean(reconstruction_errors)
                    std_error = np.std(reconstruction_errors)
                    anomaly_scores = np.clip(
                        (reconstruction_errors - mean_error) / (std_error + 1e-10),
                        0, 1
                    )
                
            except Exception as e:
                logger.warning(f"Autoencoder prediction failed: {e}")
                anomaly_scores = np.zeros(n_samples)
        
        # Combine predictions
        # High classifier confidence + low anomaly -> trust classifier
        # Low classifier confidence + high anomaly -> flag as anomaly
        
        for i in range(n_samples):
            classifier_score = class_confidences[i] * self.classifier_weight
            anomaly_score = anomaly_scores[i] * self.anomaly_weight
            
            # Combined confidence
            if anomaly_score > 0.7:  # High anomaly score
                # Override classifier prediction - mark as unknown threat
                predictions[i] = class_predictions[i]  # Keep class but low confidence
                confidences[i] = anomaly_score
            else:
                # Trust classifier
                predictions[i] = class_predictions[i]
                confidences[i] = classifier_score
        
        if not return_details:
            return predictions, None
        
        # Prepare detailed results
        details = {
            'predictions': predictions,
            'confidences': confidences,
            'class_probabilities': class_probabilities if self.classifier else None,
            'anomaly_scores': anomaly_scores,
            'high_confidence_mask': confidences >= self.confidence_threshold
        }
        
        return predictions, details
    
    def detect_threats(
        self,
        X: np.ndarray,
        return_scores: bool = True
    ) -> Dict[str, np.ndarray]:
        """
        Detect threats with severity and confidence scoring.
        
        Args:
            X: Input features
            return_scores: Whether to return confidence scores
            
        Returns:
            Dictionary with threat detection results
        """
        predictions, details = self.predict(X, return_details=True)
        
        # Get threat types
        threat_types = predictions
        confidences = details['confidences']
        anomaly_scores = details['anomaly_scores']
        
        # Calculate severity
        severities = np.zeros(len(X))
        if self.label_names is not None:
            for i, pred in enumerate(predictions):
                if pred < len(self.label_names):
                    label = self.label_names[pred]
                    severities[i] = self.severity_map.get(label, 2)
        
        # Adjust severity based on anomaly scores
        severities += anomaly_scores * 2  # Boost severity for anomalous behavior
        
        # Generate alerts for high-severity threats
        alert_threshold = 3.0
        alerts = severities >= alert_threshold
        
        results = {
            'threat_types': threat_types,
            'confidences': confidences,
            'severities': severities,
            'anomaly_scores': anomaly_scores,
            'alerts': alerts,
            'num_threats': np.sum(predictions > 0),
            'num_alerts': np.sum(alerts)
        }
        
        if return_scores:
            results['detailed_predictions'] = details
        
        logger.info(f"Detected {results['num_threats']} threats, "
                   f"{results['num_alerts']} high-severity alerts")
        
        return results
    
    def evaluate(
        self,
        X_test: np.ndarray,
        y_test: np.ndarray
    ) -> Dict[str, float]:
        """
        Evaluate threat detector on test data.
        
        Args:
            X_test: Test features
            y_test: Test labels
            
        Returns:
            Evaluation metrics
        """
        logger.info(f"Evaluating threat detector on {len(X_test)} samples...")
        
        predictions, details = self.predict(X_test, return_details=True)
        
        # Calculate accuracy
        accuracy = np.mean(predictions == y_test)
        
        # Calculate per-class accuracy
        class_accuracies = {}
        if self.label_names is not None:
            for i, label in enumerate(self.label_names):
                mask = y_test == i
                if np.sum(mask) > 0:
                    class_acc = np.mean(predictions[mask] == y_test[mask])
                    class_accuracies[label] = class_acc
        
        # Calculate confidence statistics
        confidences = details['confidences']
        high_conf_mask = confidences >= self.confidence_threshold
        high_conf_accuracy = np.mean(
            predictions[high_conf_mask] == y_test[high_conf_mask]
        ) if np.sum(high_conf_mask) > 0 else 0.0
        
        metrics = {
            'accuracy': accuracy,
            'high_confidence_accuracy': high_conf_accuracy,
            'high_confidence_ratio': np.mean(high_conf_mask),
            'mean_confidence': np.mean(confidences),
            'mean_anomaly_score': np.mean(details['anomaly_scores'])
        }
        
        # Add per-class accuracies
        metrics.update(class_accuracies)
        
        logger.info(f"Evaluation metrics:")
        for key, value in metrics.items():
            if isinstance(value, float):
                logger.info(f"  {key}: {value:.4f}")
        
        return metrics
    
    def generate_report(
        self,
        X: np.ndarray,
        y_true: Optional[np.ndarray] = None
    ) -> str:
        """
        Generate threat detection report.
        
        Args:
            X: Input features
            y_true: True labels (optional)
            
        Returns:
            Report string
        """
        results = self.detect_threats(X, return_scores=True)
        
        report = []
        report.append("="*60)
        report.append("THREAT DETECTION REPORT")
        report.append("="*60)
        report.append(f"Total samples analyzed: {len(X)}")
        report.append(f"Threats detected: {results['num_threats']}")
        report.append(f"High-severity alerts: {results['num_alerts']}")
        report.append(f"Alert rate: {100*results['num_alerts']/len(X):.2f}%")
        report.append("")
        
        # Threat type distribution
        if self.label_names is not None:
            report.append("Threat Type Distribution:")
            predictions = results['threat_types']
            for i, label in enumerate(self.label_names):
                count = np.sum(predictions == i)
                report.append(f"  {label}: {count} ({100*count/len(X):.2f}%)")
            report.append("")
        
        # Severity statistics
        severities = results['severities']
        report.append("Severity Statistics:")
        report.append(f"  Mean: {np.mean(severities):.2f}")
        report.append(f"  Std: {np.std(severities):.2f}")
        report.append(f"  Max: {np.max(severities):.2f}")
        report.append("")
        
        # Confidence statistics
        confidences = results['confidences']
        report.append("Confidence Statistics:")
        report.append(f"  Mean: {np.mean(confidences):.2f}")
        report.append(f"  High confidence (>{self.confidence_threshold}): "
                     f"{100*np.mean(confidences >= self.confidence_threshold):.2f}%")
        report.append("")
        
        # Anomaly statistics
        anomaly_scores = results['anomaly_scores']
        report.append("Anomaly Statistics:")
        report.append(f"  Mean anomaly score: {np.mean(anomaly_scores):.2f}")
        report.append(f"  High anomaly (>0.7): {100*np.mean(anomaly_scores > 0.7):.2f}%")
        report.append("")
        
        # Accuracy if ground truth provided
        if y_true is not None:
            accuracy = np.mean(results['threat_types'] == y_true)
            report.append(f"Detection Accuracy: {100*accuracy:.2f}%")
        
        report.append("="*60)
        
        return "\n".join(report)
    
    def save(self, filepath: str) -> None:
        """
        Save threat detector to disk.
        
        Args:
            filepath: Path to save file
        """
        # Save only the configuration, not the models themselves
        config = {
            'classifier_weight': self.classifier_weight,
            'anomaly_weight': self.anomaly_weight,
            'confidence_threshold': self.confidence_threshold,
            'severity_map': self.severity_map,
            'label_names': self.label_names
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(config, f)
        
        logger.info(f"Threat detector config saved to {filepath}")
    
    @staticmethod
    def load(filepath: str, classifier=None, autoencoder=None) -> 'ThreatDetector':
        """
        Load threat detector from disk.
        
        Args:
            filepath: Path to saved config
            classifier: Trained classifier model
            autoencoder: Trained autoencoder model
            
        Returns:
            Loaded threat detector
        """
        with open(filepath, 'rb') as f:
            config = pickle.load(f)
        
        detector = ThreatDetector(
            classifier=classifier,
            autoencoder=autoencoder,
            classifier_weight=config['classifier_weight'],
            anomaly_weight=config['anomaly_weight'],
            confidence_threshold=config['confidence_threshold']
        )
        
        detector.severity_map = config['severity_map']
        detector.label_names = config['label_names']
        
        logger.info(f"Threat detector loaded from {filepath}")
        
        return detector


def main():
    """Test threat detector implementation."""
    logger.info("="*60)
    logger.info("Testing Threat Detector Implementation")
    logger.info("="*60)
    
    # Generate synthetic data
    np.random.seed(42)
    n_samples = 500
    n_features = 20
    n_classes = 5
    
    X_test = np.random.randn(n_samples, n_features)
    y_test = np.random.randint(0, n_classes, n_samples)
    
    # Create mock classifier
    from models.local_model import LocalModel
    classifier = LocalModel(n_estimators=50)
    X_train = np.random.randn(1000, n_features)
    y_train = np.random.randint(0, n_classes, 1000)
    classifier.train(X_train, y_train)
    
    # Create mock autoencoder (skip if TensorFlow not available)
    autoencoder = None
    try:
        from models.autoencoder import Autoencoder
        autoencoder = Autoencoder(input_dim=n_features)
        autoencoder.train(X_train, epochs=10, verbose=0)
    except ImportError:
        logger.warning("TensorFlow not available, skipping autoencoder")
    
    # Initialize threat detector
    logger.info("\n1. Initializing threat detector...")
    detector = ThreatDetector(
        classifier=classifier,
        autoencoder=autoencoder,
        confidence_threshold=0.7
    )
    
    label_names = ['Normal', 'Reconnaissance', 'Malware', 'MITM', 'DDoS']
    detector.set_label_names(label_names)
    
    # Make predictions
    logger.info("\n2. Making predictions...")
    predictions, details = detector.predict(X_test[:10], return_details=True)
    logger.info(f"Predictions: {predictions}")
    logger.info(f"Confidences: {details['confidences']}")
    
    # Detect threats
    logger.info("\n3. Detecting threats...")
    results = detector.detect_threats(X_test)
    logger.info(f"Threats: {results['num_threats']}, Alerts: {results['num_alerts']}")
    
    # Evaluate
    logger.info("\n4. Evaluating detector...")
    metrics = detector.evaluate(X_test, y_test)
    
    # Generate report
    logger.info("\n5. Generating report...")
    report = detector.generate_report(X_test, y_test)
    print("\n" + report)
    
    # Save and load
    logger.info("\n6. Testing save/load...")
    detector.save("test_detector_config.pkl")
    loaded_detector = ThreatDetector.load(
        "test_detector_config.pkl",
        classifier=classifier,
        autoencoder=autoencoder
    )
    
    logger.info("="*60)
    logger.info("Threat Detector Testing Complete!")
    logger.info("="*60)


if __name__ == "__main__":
    main()
