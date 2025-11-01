"""
Adaptive Learning Engine (ALE)
Meta-model that learns to calibrate trading model confidence

Learns from:
- Past signal outcomes
- Market context alignment
- Model prediction quality

Output: Trust score (0-1) for each signal
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Tuple
import json
import pickle
import sys
sys.path.append(str(Path(__file__).parent.parent))
from utils.logger import Logger

try:
    from sklearn.ensemble import GradientBoostingClassifier
    from sklearn.preprocessing import StandardScaler
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False


class AdaptiveLearningEngine:
    """
    Meta-model for signal confidence calibration
    """
    
    def __init__(self, window_size: int = 50):
        self.logger = Logger("adaptive_learning")
        
        self.window_size = window_size
        self.signal_history = []
        self.outcome_history = []
        
        # Meta-model (LightGBM proxy using GradientBoosting)
        if SKLEARN_AVAILABLE:
            self.meta_model = GradientBoostingClassifier(
                n_estimators=100,
                max_depth=3,
                learning_rate=0.1,
                random_state=42
            )
            self.scaler = StandardScaler()
        else:
            self.meta_model = None
            self.scaler = None
        
        self.is_trained = False
        
        self.logger.info("🧠 Adaptive Learning Engine initialized")
    
    def record_signal(self, signal: Dict, market_context: Dict, outcome: float):
        """
        Record signal and its outcome for learning
        
        Args:
            signal: Trading signal dict
            market_context: Market context at time of signal
            outcome: PnL or success metric (1=profitable, 0=loss)
        """
        # Create feature vector
        features = self._extract_meta_features(signal, market_context)
        
        self.signal_history.append(features)
        self.outcome_history.append(1 if outcome > 0 else 0)
        
        # Keep only recent window
        if len(self.signal_history) > self.window_size * 2:
            self.signal_history.pop(0)
            self.outcome_history.pop(0)
        
        self.logger.info(f"📊 Signal recorded | Outcome: {outcome:.2f}")
    
    def _extract_meta_features(self, signal: Dict, context: Dict) -> np.ndarray:
        """
        Extract features for meta-model
        
        Features:
        - Signal probability
        - Signal confidence
        - Market regime alignment
        - Volatility state
        - Trend strength
        - Strategy weight (if available)
        """
        features = [
            signal.get('probability', 0.5),
            signal.get('confidence', 0.5),
            signal.get('lot_size', 0.01) / 0.1,  # Normalized
            context.get('trend_strength', 0.5),
            context.get('confidence', 0.5),
            context.get('macro_alignment', 0.5),
            1.0 if context.get('volatility_state') == 'normal_vol' else 0.5,
            1.0 if context.get('regime') == 'expansion' else 0.5,
        ]
        
        return np.array(features)
    
    def train_meta_model(self):
        """
        Train meta-model on historical signals
        """
        if not SKLEARN_AVAILABLE:
            self.logger.warning("⚠️  scikit-learn not available, skipping training")
            return False
        
        if len(self.signal_history) < 20:
            self.logger.warning(f"⚠️  Not enough data to train ({len(self.signal_history)} samples)")
            return False
        
        self.logger.info("\n" + "="*70)
        self.logger.info("🧠 TRAINING META-MODEL")
        self.logger.info("="*70)
        
        # Prepare data
        X = np.array(self.signal_history)
        y = np.array(self.outcome_history)
        
        self.logger.info(f"   Training samples: {len(X)}")
        self.logger.info(f"   Positive outcomes: {np.sum(y)} ({np.mean(y):.2%})")
        
        # Normalize features
        X_scaled = self.scaler.fit_transform(X)
        
        # Train meta-model
        self.meta_model.fit(X_scaled, y)
        
        # Evaluate
        train_score = self.meta_model.score(X_scaled, y)
        self.logger.info(f"   Training accuracy: {train_score:.2%}")
        
        self.is_trained = True
        
        # Save model
        self.save_model()
        
        self.logger.info("✅ Meta-model training complete!")
        return True
    
    def calculate_trust_score(self, signal: Dict, market_context: Dict) -> float:
        """
        Calculate trust score for a signal
        
        Args:
            signal: Trading signal
            market_context: Current market context
        
        Returns:
            Trust score (0-1)
        """
        if not self.is_trained or not SKLEARN_AVAILABLE:
            # Fallback: use signal confidence
            return signal.get('confidence', 0.5)
        
        # Extract features
        features = self._extract_meta_features(signal, market_context)
        features_scaled = self.scaler.transform(features.reshape(1, -1))
        
        # Predict probability
        trust_score = self.meta_model.predict_proba(features_scaled)[0][1]
        
        self.logger.info(f"🎯 Trust score: {trust_score:.2f}")
        
        return float(trust_score)
    
    def save_model(self):
        """Save meta-model and scaler"""
        model_dir = Path("data")
        model_dir.mkdir(exist_ok=True)
        
        if SKLEARN_AVAILABLE and self.is_trained:
            with open(model_dir / "meta_model.pkl", 'wb') as f:
                pickle.dump(self.meta_model, f)
            
            with open(model_dir / "meta_scaler.pkl", 'wb') as f:
                pickle.dump(self.scaler, f)
            
            self.logger.info(f"💾 Meta-model saved to: {model_dir}")
    
    def load_model(self):
        """Load saved meta-model"""
        model_dir = Path("data")
        
        model_path = model_dir / "meta_model.pkl"
        scaler_path = model_dir / "meta_scaler.pkl"
        
        if model_path.exists() and scaler_path.exists() and SKLEARN_AVAILABLE:
            with open(model_path, 'rb') as f:
                self.meta_model = pickle.load(f)
            
            with open(scaler_path, 'rb') as f:
                self.scaler = pickle.load(f)
            
            self.is_trained = True
            self.logger.info("✅ Meta-model loaded successfully")
            return True
        
        return False


if __name__ == "__main__":
    print("\n🧠 Adaptive Learning Engine - Test")
    print("="*70)
    
    # Create engine
    ale = AdaptiveLearningEngine()
    
    # Simulate signals
    for i in range(30):
        signal = {
            'probability': np.random.uniform(0.4, 0.9),
            'confidence': np.random.uniform(0.3, 0.8),
            'lot_size': 0.1
        }
        
        context = {
            'trend_strength': np.random.uniform(0, 1),
            'confidence': np.random.uniform(0.4, 0.9),
            'macro_alignment': np.random.uniform(0.3, 0.8),
            'volatility_state': 'normal_vol',
            'regime': 'expansion'
        }
        
        outcome = np.random.choice([1, -1], p=[0.6, 0.4])
        
        ale.record_signal(signal, context, outcome)
    
    # Train
    ale.train_meta_model()
    
    # Test prediction
    test_signal = {
        'probability': 0.75,
        'confidence': 0.65,
        'lot_size': 0.1
    }
    
    test_context = {
        'trend_strength': 0.7,
        'confidence': 0.8,
        'macro_alignment': 0.6,
        'volatility_state': 'normal_vol',
        'regime': 'expansion'
    }
    
    trust = ale.calculate_trust_score(test_signal, test_context)
    print(f"\n✅ Test trust score: {trust:.2f}")
