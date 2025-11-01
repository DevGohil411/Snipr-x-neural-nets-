"""
Feature Engineering Module
Generates technical indicators, volume features, and time-based features
"""

import pandas as pd
import numpy as np
import json
from pathlib import Path
from typing import List


class FeatureEngineer:
    """
    Transforms raw OHLCV data into ML-ready features
    """
    
    def __init__(self, config_path: str = "config.json"):
        """Initialize feature engineer with configuration"""
        with open(config_path, 'r') as f:
            self.config = json.load(f)
        
        self.features_path = Path(self.config['data']['features_data_path'])
        self.features_path.mkdir(parents=True, exist_ok=True)
    
    def add_moving_averages(self, df: pd.DataFrame, periods: List[int] = [7, 14, 21, 50]) -> pd.DataFrame:
        """Add Moving Average features"""
        for period in periods:
            df[f'MA_{period}'] = df['close'].rolling(window=period).mean()
        return df
    
    def add_rsi(self, df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
        """Add Relative Strength Index"""
        delta = df['close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        rs = gain / loss
        df['RSI'] = 100 - (100 / (1 + rs))
        return df
    
    def add_macd(self, df: pd.DataFrame, fast: int = 12, slow: int = 26, signal: int = 9) -> pd.DataFrame:
        """Add MACD indicators"""
        ema_fast = df['close'].ewm(span=fast, adjust=False).mean()
        ema_slow = df['close'].ewm(span=slow, adjust=False).mean()
        df['MACD'] = ema_fast - ema_slow
        df['MACD_Signal'] = df['MACD'].ewm(span=signal, adjust=False).mean()
        df['MACD_Hist'] = df['MACD'] - df['MACD_Signal']
        return df
    
    def add_atr(self, df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
        """Add Average True Range"""
        high_low = df['high'] - df['low']
        high_close = np.abs(df['high'] - df['close'].shift())
        low_close = np.abs(df['low'] - df['close'].shift())
        tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
        df['ATR'] = tr.rolling(window=period).mean()
        return df
    
    def add_bollinger_bands(self, df: pd.DataFrame, period: int = 20, std: int = 2) -> pd.DataFrame:
        """Add Bollinger Bands"""
        df['BB_Middle'] = df['close'].rolling(window=period).mean()
        bb_std = df['close'].rolling(window=period).std()
        df['BB_Upper'] = df['BB_Middle'] + (bb_std * std)
        df['BB_Lower'] = df['BB_Middle'] - (bb_std * std)
        return df
    
    def add_stochastic(self, df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
        """Add Stochastic Oscillator"""
        low_min = df['low'].rolling(window=period).min()
        high_max = df['high'].rolling(window=period).max()
        df['STOCH_K'] = 100 * ((df['close'] - low_min) / (high_max - low_min))
        df['STOCH_D'] = df['STOCH_K'].rolling(window=3).mean()
        return df
    
    def add_volume_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add volume-based features"""
        df['Volume_MA'] = df['volume'].rolling(window=20).mean()
        df['Volume_Ratio'] = df['volume'] / df['Volume_MA']
        return df
    
    def add_volatility_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add volatility features"""
        df['Returns'] = df['close'].pct_change()
        df['Volatility'] = df['Returns'].rolling(window=20).std()
        return df
    
    def add_time_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add time-based features"""
        df['Hour'] = df.index.hour
        df['DayOfWeek'] = df.index.dayofweek
        df['IsAsianSession'] = ((df['Hour'] >= 0) & (df['Hour'] < 8)).astype(int)
        df['IsLondonSession'] = ((df['Hour'] >= 8) & (df['Hour'] < 16)).astype(int)
        df['IsNYSession'] = ((df['Hour'] >= 13) & (df['Hour'] < 22)).astype(int)
        return df
    
    def create_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Apply all feature engineering steps
        """
        print("🔧 Starting feature engineering...")
        
        df = self.add_moving_averages(df)
        df = self.add_rsi(df)
        df = self.add_macd(df)
        df = self.add_atr(df)
        df = self.add_bollinger_bands(df)
        df = self.add_stochastic(df)
        df = self.add_volume_features(df)
        df = self.add_volatility_features(df)
        df = self.add_time_features(df)
        
        # Drop NaN values created by rolling operations
        df.dropna(inplace=True)
        
        print(f"✅ Feature engineering complete. Shape: {df.shape}")
        return df
    
    def save_features(self, df: pd.DataFrame, filename: str = None) -> str:
        """Save feature-engineered data"""
        if filename is None:
            filename = f"features_{self.config['data']['symbol']}.csv"
        
        filepath = self.features_path / filename
        df.to_csv(filepath)
        print(f"💾 Features saved to: {filepath}")
        return str(filepath)


if __name__ == "__main__":
    engineer = FeatureEngineer()
    print("🔧 Feature Engineer initialized")
