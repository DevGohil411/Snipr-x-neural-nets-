"""
Complete TCN-Based Trading System
End-to-end implementation: Data → Features → TCN Model → Risk Map → Position Sizing

Mathematical Framework:
1. TCN Network: h_t = TCN(X_t) where X_t ∈ R^(64×F)
2. Probability: p̂_t+1 = σ(w^T h_t + b)
3. Base Signal: s_t = 2p̂_t+1 - 1 ∈ [-1,1]
4. Nonlinear Mapping: g(s_t) = tanh(τ·s_t)
5. Volatility Scaling: w̃_t = (σ*/σ̂_t) · g(s_t)
6. Position Weight: w_t = clip(w̃_t, -w_max, w_max)
7. Lot Conversion: lots = |w_t| × equity / (ATR × lot_value_per_unit)

Author: Snipr-X Labs
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.calibration import CalibratedClassifierCV
from sklearn.isotonic import IsotonicRegression
import json
import pickle
from pathlib import Path
from typing import Tuple, Optional, Dict, List
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')


# ============================================================================
# Part 1: TCN Architecture (Causal Temporal Convolutional Network)
# ============================================================================

class Chomp1d(nn.Module):
    """Removes future-looking elements from convolution output (ensures causality)"""
    def __init__(self, chomp_size):
        super(Chomp1d, self).__init__()
        self.chomp_size = chomp_size

    def forward(self, x):
        return x[:, :, :-self.chomp_size].contiguous()


class TemporalBlock(nn.Module):
    """
    Single TCN block with dilated causal convolutions
    
    Architecture: Conv1d → Chomp → ReLU → Dropout → Conv1d → Chomp → ReLU → Dropout → Residual
    Dilation creates exponential receptive field: R = (k-1) Σ(2^i) + 1
    """
    def __init__(self, n_inputs, n_outputs, kernel_size, stride, dilation, padding, dropout=0.2):
        super(TemporalBlock, self).__init__()
        
        # First convolutional layer
        self.conv1 = nn.Conv1d(n_inputs, n_outputs, kernel_size,
                               stride=stride, padding=padding, dilation=dilation)
        self.chomp1 = Chomp1d(padding)
        self.relu1 = nn.ReLU()
        self.dropout1 = nn.Dropout(dropout)

        # Second convolutional layer
        self.conv2 = nn.Conv1d(n_outputs, n_outputs, kernel_size,
                               stride=stride, padding=padding, dilation=dilation)
        self.chomp2 = Chomp1d(padding)
        self.relu2 = nn.ReLU()
        self.dropout2 = nn.Dropout(dropout)

        # Residual connection
        self.net = nn.Sequential(self.conv1, self.chomp1, self.relu1, self.dropout1,
                                 self.conv2, self.chomp2, self.relu2, self.dropout2)
        self.downsample = nn.Conv1d(n_inputs, n_outputs, 1) if n_inputs != n_outputs else None
        self.relu = nn.ReLU()

    def forward(self, x):
        out = self.net(x)
        res = x if self.downsample is None else self.downsample(x)
        return self.relu(out + res)


class TCN(nn.Module):
    """
    Complete Temporal Convolutional Network
    
    Input: (batch, features, sequence_length)
    Output: (batch, 1) probability of next bar being up
    """
    def __init__(self, num_inputs, num_channels, kernel_size=3, dropout=0.2):
        super(TCN, self).__init__()
        layers = []
        num_levels = len(num_channels)
        
        # Create temporal blocks with increasing dilation
        for i in range(num_levels):
            dilation_size = 2 ** i
            in_channels = num_inputs if i == 0 else num_channels[i-1]
            out_channels = num_channels[i]
            padding = (kernel_size - 1) * dilation_size
            
            layers.append(TemporalBlock(in_channels, out_channels, kernel_size,
                                       stride=1, dilation=dilation_size,
                                       padding=padding, dropout=dropout))
        
        self.network = nn.Sequential(*layers)
        
        # Output head: Global pooling → Dense → Sigmoid
        self.global_pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(num_channels[-1], 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # x shape: (batch, features, sequence)
        y = self.network(x)  # (batch, channels[-1], sequence)
        y = self.global_pool(y)  # (batch, channels[-1], 1)
        y = y.squeeze(-1)  # (batch, channels[-1])
        y = self.fc(y)  # (batch, 1)
        y = self.sigmoid(y)  # (batch, 1) - probability
        return y.squeeze(-1)  # (batch,)


# ============================================================================
# Part 2: Risk Mapping & Position Sizing
# ============================================================================

class RiskMapper:
    """
    Advanced Risk Mapping System
    
    Converts model probability → position weight using:
    1. Deadband filtering (neutral zone)
    2. Nonlinear transformation (tanh/sigmoid)
    3. Volatility scaling (inverse vol targeting)
    4. Exposure clipping (max position limits)
    """
    
    def __init__(self, neutral_zone=0.06, tau=4.0, sigma_target=0.01, 
                 max_exposure=0.05, lambda_ewma=0.94):
        """
        Args:
            neutral_zone: Deadband threshold (|signal| < neutral → no trade)
            tau: Nonlinearity strength for tanh (higher = more aggressive)
            sigma_target: Target volatility (e.g., 1% daily)
            max_exposure: Maximum position size (fraction of equity)
            lambda_ewma: EWMA decay for volatility estimation
        """
        self.neutral_zone = neutral_zone
        self.tau = tau
        self.sigma_target = sigma_target
        self.max_exposure = max_exposure
        self.lambda_ewma = lambda_ewma
    
    def compute_ewma_vol(self, returns: np.ndarray) -> np.ndarray:
        """
        Exponentially Weighted Moving Average volatility
        σ̂²_t = λσ̂²_t-1 + (1-λ)r²_t
        
        Args:
            returns: Array of returns
        
        Returns:
            Array of volatility estimates
        """
        var = returns.var()
        vol = []
        for r in returns:
            var = self.lambda_ewma * var + (1 - self.lambda_ewma) * (r ** 2)
            vol.append(np.sqrt(var))
        return np.array(vol)
    
    def atr_to_volatility(self, atr: float, close: float) -> float:
        """
        Convert ATR to normalized volatility
        σ̂ = ATR / close
        """
        return atr / close if close > 0 else 0.01
    
    def risk_map(self, p_hat: float, sigma_hat: float) -> float:
        """
        Core risk mapping function
        
        Steps:
        1. Convert probability to signal: s = 2p̂ - 1 ∈ [-1,1]
        2. Apply deadband: if |s| < neutral_zone → return 0
        3. Nonlinear transformation: g(s) = tanh(τ·s)
        4. Volatility scaling: w̃ = (σ*/σ̂)·g(s)
        5. Clip exposure: w = clip(w̃, -max, max)
        
        Args:
            p_hat: Model probability (0 to 1)
            sigma_hat: Current volatility estimate
        
        Returns:
            Position weight (fraction of equity, -max_exposure to +max_exposure)
        """
        # Step 1: Probability → Signal
        s = 2 * p_hat - 1.0  # Convert [0,1] → [-1,1]
        
        # Step 2: Deadband (neutral zone)
        if abs(s) < self.neutral_zone:
            return 0.0
        
        # Step 3: Nonlinear mapping
        g = np.tanh(self.tau * s)
        
        # Step 4: Volatility scaling (inverse volatility targeting)
        sigma_hat = max(sigma_hat, 1e-9)  # Prevent division by zero
        w_raw = (self.sigma_target / sigma_hat) * g
        
        # Step 5: Clip to maximum exposure
        w = np.clip(w_raw, -self.max_exposure, self.max_exposure)
        
        return w
    
    def weight_to_lots(self, weight: float, equity: float, atr: float, 
                      lot_value_per_unit: float = 100.0,
                      min_lot: float = 0.01, max_lot: float = 100.0) -> float:
        """
        Convert position weight to actual lot size
        
        Formula: lots = |w| × equity / (ATR × lot_value_per_unit)
        
        For XAUUSD: 1 lot ≈ $100 per $1 move
        If ATR=0.5, 1 lot PnL for 1 ATR = $50
        
        Args:
            weight: Position weight (fraction)
            equity: Account equity
            atr: Average True Range (in price units)
            lot_value_per_unit: Contract value per unit move (broker-specific)
            min_lot: Minimum lot size
            max_lot: Maximum lot size
        
        Returns:
            Lot size to trade
        """
        if weight == 0 or atr <= 0:
            return 0.0
        
        target_risk = abs(weight) * equity
        lots = target_risk / (atr * lot_value_per_unit)
        
        # Apply broker constraints
        lots = max(min_lot, min(lots, max_lot))
        
        # Round to broker's lot step (typically 0.01)
        lots = round(lots / min_lot) * min_lot
        
        return lots


# ============================================================================
# Part 3: Feature Engineering
# ============================================================================

class TradingFeatureEngineer:
    """
    Creates ML-ready features from OHLCV data
    
    Feature Set (12 features):
    1. Close return: (C_t - C_t-1) / C_t-1
    2. Log return: ln(C_t / C_t-1)
    3. EMA8 gap: (EMA8 - close) / close
    4. EMA21 gap: (EMA21 - close) / close
    5. RSI(14)
    6. MACD: macd - signal
    7. ATR(14) normalized: ATR / close
    8. Volume zscore
    9. Momentum: (close - close_n) / close_n
    10. Volatility: rolling std of returns
    11. VWAP deviation (if intraday)
    12. Hour of day (normalized)
    """
    
    def __init__(self, window_size=64):
        self.window_size = window_size
        self.scaler = StandardScaler()
        self.feature_names = []
    
    def engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Apply all feature engineering steps
        
        Args:
            df: DataFrame with columns [open, high, low, close, volume]
        
        Returns:
            DataFrame with engineered features
        """
        df = df.copy()
        
        # 1. Returns
        df['return'] = df['close'].pct_change()
        df['log_return'] = np.log(df['close'] / df['close'].shift(1))
        
        # 2. EMAs
        df['ema8'] = df['close'].ewm(span=8, adjust=False).mean()
        df['ema21'] = df['close'].ewm(span=21, adjust=False).mean()
        df['ema8_gap'] = (df['ema8'] - df['close']) / df['close']
        df['ema21_gap'] = (df['ema21'] - df['close']) / df['close']
        
        # 3. RSI
        delta = df['close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / loss
        df['rsi'] = 100 - (100 / (1 + rs))
        
        # 4. MACD
        ema12 = df['close'].ewm(span=12, adjust=False).mean()
        ema26 = df['close'].ewm(span=26, adjust=False).mean()
        df['macd'] = ema12 - ema26
        df['macd_signal'] = df['macd'].ewm(span=9, adjust=False).mean()
        df['macd_diff'] = df['macd'] - df['macd_signal']
        
        # 5. ATR
        high_low = df['high'] - df['low']
        high_close = np.abs(df['high'] - df['close'].shift())
        low_close = np.abs(df['low'] - df['close'].shift())
        tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
        df['atr'] = tr.rolling(window=14).mean()
        df['atr_norm'] = df['atr'] / df['close']
        
        # 6. Volume
        df['volume_ma'] = df['volume'].rolling(window=20).mean()
        df['volume_std'] = df['volume'].rolling(window=20).std()
        df['volume_zscore'] = (df['volume'] - df['volume_ma']) / (df['volume_std'] + 1e-9)
        
        # 7. Momentum
        df['momentum_10'] = (df['close'] - df['close'].shift(10)) / df['close'].shift(10)
        
        # 8. Volatility
        df['volatility'] = df['return'].rolling(window=20).std()
        
        # 9. Time features (if timestamp available)
        if 'hour' not in df.columns and isinstance(df.index, pd.DatetimeIndex):
            df['hour'] = df.index.hour / 24.0  # Normalize to [0,1]
        elif 'hour' not in df.columns:
            df['hour'] = 0.5  # Default if no timestamp
        
        # Select final feature set
        feature_cols = [
            'return', 'log_return', 'ema8_gap', 'ema21_gap', 'rsi',
            'macd_diff', 'atr_norm', 'volume_zscore', 'momentum_10',
            'volatility', 'hour'
        ]
        
        self.feature_names = feature_cols
        
        # Drop NaN rows
        df.dropna(inplace=True)
        
        return df
    
    def create_windows(self, df: pd.DataFrame, feature_cols: List[str]) -> Tuple[np.ndarray, np.ndarray]:
        """
        Create sliding windows for TCN input
        
        Args:
            df: DataFrame with features
            feature_cols: List of feature column names
        
        Returns:
            X: (N, window_size, num_features) array
            y: (N,) array of labels (1 if next bar up, 0 otherwise)
        """
        features = df[feature_cols].values
        close = df['close'].values
        
        X, y = [], []
        
        for i in range(self.window_size, len(features)):
            # Window of past features
            X.append(features[i-self.window_size:i])
            
            # Label: next bar direction (1 if up, 0 if down)
            y.append(1 if close[i] > close[i-1] else 0)
        
        return np.array(X), np.array(y)
    
    def fit_scaler(self, X: np.ndarray):
        """Fit scaler on training data"""
        # Reshape to (samples * timesteps, features)
        X_reshaped = X.reshape(-1, X.shape[-1])
        self.scaler.fit(X_reshaped)
    
    def transform(self, X: np.ndarray) -> np.ndarray:
        """Transform features using fitted scaler"""
        original_shape = X.shape
        X_reshaped = X.reshape(-1, X.shape[-1])
        X_scaled = self.scaler.transform(X_reshaped)
        return X_scaled.reshape(original_shape)


# ============================================================================
# Part 4: Training & Inference Pipeline
# ============================================================================

class TCNTradingSystem:
    """
    Complete TCN Trading System
    
    Workflow:
    1. Load data → Engineer features → Create windows
    2. Train TCN model
    3. Calibrate probabilities
    4. Generate signals → Risk map → Position size → Execute
    """
    
    def __init__(self, config_path: str = "config.json"):
        with open(config_path, 'r') as f:
            self.config = json.load(f)
        
        # Model parameters
        self.window_size = 64
        self.num_features = 11
        self.num_channels = [64, 128, 64, 32]
        self.kernel_size = 3
        self.dropout = 0.2
        
        # Initialize components
        self.feature_engineer = TradingFeatureEngineer(window_size=self.window_size)
        self.risk_mapper = RiskMapper(
            neutral_zone=0.06,
            tau=4.0,
            sigma_target=0.01,
            max_exposure=0.05
        )
        
        self.model = None
        self.calibrator = None
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        print(f"✅ TCN Trading System initialized")
        print(f"   Device: {self.device}")
        print(f"   Window size: {self.window_size}")
        print(f"   Features: {self.num_features}")
    
    def train(self, df: pd.DataFrame, epochs=50, batch_size=64, lr=0.001):
        """
        Train TCN model on historical data
        
        Args:
            df: DataFrame with OHLCV data
            epochs: Number of training epochs
            batch_size: Batch size
            lr: Learning rate
        """
        print("\n🔧 Starting training pipeline...")
        
        # Step 1: Feature engineering
        print("📊 Engineering features...")
        df_features = self.feature_engineer.engineer_features(df)
        
        # Step 2: Create windows
        print("🪟 Creating sliding windows...")
        X, y = self.feature_engineer.create_windows(df_features, self.feature_engineer.feature_names)
        print(f"   Data shape: X={X.shape}, y={y.shape}")
        
        # Step 3: Train/val split (80/20, time-based)
        split_idx = int(0.8 * len(X))
        X_train, X_val = X[:split_idx], X[split_idx:]
        y_train, y_val = y[:split_idx], y[split_idx:]
        
        # Step 4: Normalize
        print("📏 Normalizing features...")
        self.feature_engineer.fit_scaler(X_train)
        X_train = self.feature_engineer.transform(X_train)
        X_val = self.feature_engineer.transform(X_val)
        
        # Step 5: Convert to PyTorch tensors
        # TCN expects (batch, features, sequence)
        X_train = torch.FloatTensor(X_train).permute(0, 2, 1).to(self.device)
        y_train = torch.FloatTensor(y_train).to(self.device)
        X_val = torch.FloatTensor(X_val).permute(0, 2, 1).to(self.device)
        y_val = torch.FloatTensor(y_val).to(self.device)
        
        # Step 6: Initialize model
        print("🧠 Building TCN model...")
        self.model = TCN(self.num_features, self.num_channels, self.kernel_size, self.dropout).to(self.device)
        
        optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        criterion = nn.BCELoss()
        
        # Step 7: Training loop
        print(f"\n🚀 Training for {epochs} epochs...")
        best_val_loss = float('inf')
        
        # Create save directory if it doesn't exist
        save_dir = Path('models/saved_models')
        save_dir.mkdir(parents=True, exist_ok=True)
        
        for epoch in range(epochs):
            self.model.train()
            
            # Mini-batch training
            for i in range(0, len(X_train), batch_size):
                batch_X = X_train[i:i+batch_size]
                batch_y = y_train[i:i+batch_size]
                
                optimizer.zero_grad()
                outputs = self.model(batch_X)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()
            
            # Validation
            self.model.eval()
            with torch.no_grad():
                val_outputs = self.model(X_val)
                val_loss = criterion(val_outputs, y_val)
                val_acc = ((val_outputs > 0.5) == y_val).float().mean()
            
            if (epoch + 1) % 10 == 0:
                print(f"   Epoch {epoch+1}/{epochs} | Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}")
            
            # Save best model
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save(self.model.state_dict(), save_dir / 'tcn_best.pt')
        
        print("\n✅ Training complete!")
        
        # Step 8: Calibrate probabilities
        print("\n🎯 Calibrating probabilities...")
        self.model.eval()
        with torch.no_grad():
            val_probs = self.model(X_val).cpu().numpy()
        
        # Use isotonic regression for calibration
        self.calibrator = IsotonicRegression(out_of_bounds='clip')
        self.calibrator.fit(val_probs, y_val.cpu().numpy())
        
        # Save calibrator
        with open(save_dir / 'calibrator.pkl', 'wb') as f:
            pickle.dump(self.calibrator, f)
        
        # Save scaler
        with open(save_dir / 'scaler.pkl', 'wb') as f:
            pickle.dump(self.feature_engineer.scaler, f)
        
        print("✅ Model, calibrator, and scaler saved!")
    
    def predict(self, recent_data: pd.DataFrame, current_atr: float, 
                equity: float) -> Dict:
        """
        Generate trading signal from recent data
        
        Args:
            recent_data: Recent OHLCV data (at least window_size bars)
            current_atr: Current ATR value
            equity: Account equity
        
        Returns:
            Dict with signal, probability, position_weight, lot_size
        """
        # Feature engineering
        df_features = self.feature_engineer.engineer_features(recent_data)
        
        # Get last window
        features = df_features[self.feature_engineer.feature_names].values
        if len(features) < self.window_size:
            raise ValueError(f"Need at least {self.window_size} bars, got {len(features)}")
        
        X = features[-self.window_size:].reshape(1, self.window_size, -1)
        
        # Normalize
        X = self.feature_engineer.transform(X)
        
        # Convert to tensor
        X_tensor = torch.FloatTensor(X).permute(0, 2, 1).to(self.device)
        
        # Predict
        self.model.eval()
        with torch.no_grad():
            prob_raw = self.model(X_tensor).cpu().numpy()[0]
        
        # Calibrate
        prob_calibrated = self.calibrator.predict([prob_raw])[0]
        
        # Estimate volatility
        returns = df_features['return'].values[-50:]
        vol_ewma = self.risk_mapper.compute_ewma_vol(returns)[-1]
        vol_atr = self.risk_mapper.atr_to_volatility(current_atr, df_features['close'].values[-1])
        sigma_hat = max(vol_ewma, vol_atr)  # Use max for conservativeness
        
        # Risk mapping
        position_weight = self.risk_mapper.risk_map(prob_calibrated, sigma_hat)
        
        # Lot sizing
        lot_size = self.risk_mapper.weight_to_lots(position_weight, equity, current_atr)
        
        # Generate signal
        if position_weight > 0.001:
            signal = "BUY"
        elif position_weight < -0.001:
            signal = "SELL"
        else:
            signal = "HOLD"
        
        return {
            'signal': signal,
            'probability': float(prob_calibrated),
            'probability_raw': float(prob_raw),
            'position_weight': float(position_weight),
            'lot_size': float(lot_size),
            'volatility': float(sigma_hat),
            'confidence': abs(float(prob_calibrated) - 0.5) * 2  # 0 to 1
        }


# ============================================================================
# Part 5: Testing & Usage Example
# ============================================================================

if __name__ == "__main__":
    print("\n" + "="*70)
    print("🧠 TCN Trading System - Complete Implementation")
    print("="*70 + "\n")
    
    # Initialize system
    system = TCNTradingSystem()
    
    print("\n📋 System Configuration:")
    print(f"   Window Size: {system.window_size}")
    print(f"   Features: {system.num_features}")
    print(f"   TCN Channels: {system.num_channels}")
    print(f"   Kernel Size: {system.kernel_size}")
    print(f"   Risk Parameters:")
    print(f"     - Neutral Zone: {system.risk_mapper.neutral_zone}")
    print(f"     - Tau: {system.risk_mapper.tau}")
    print(f"     - Target Vol: {system.risk_mapper.sigma_target}")
    print(f"     - Max Exposure: {system.risk_mapper.max_exposure}")
    
    print("\n✅ System ready for training!")
    print("\n📝 Usage:")
    print("   1. Prepare your data (OHLCV DataFrame)")
    print("   2. Train: system.train(df, epochs=50)")
    print("   3. Predict: signal = system.predict(recent_df, atr, equity)")
    print("   4. Execute: Use signal['lot_size'] with order_handler")
    
    print("\n" + "="*70)
