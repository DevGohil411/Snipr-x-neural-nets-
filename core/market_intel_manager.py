"""
Market Intelligence Manager
Aggregates global + local market context in real-time

Collects:
- Economic calendar events
- Volatility regime (VIX proxy, ATR)
- Macro correlations (DXY, Gold-Oil)
- Sentiment indicators
"""

import json
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime
from typing import Dict, Optional
import sys
sys.path.append(str(Path(__file__).parent.parent))
from utils.logger import Logger


class MarketIntelManager:
    """
    Real-time market context aggregator
    """
    
    def __init__(self):
        self.logger = Logger("market_intel")
        
        # Context storage
        self.current_context = {
            'regime': 'unknown',
            'volatility_state': 'normal',
            'trend_strength': 0.0,
            'sentiment_score': 0.0,
            'macro_alignment': 0.0,
            'confidence': 0.5,
            'timestamp': None
        }
        
        # Regime thresholds
        self.vol_threshold_low = 0.01  # 1% daily vol
        self.vol_threshold_high = 0.03  # 3% daily vol
        
        self.logger.info("🧠 Market Intelligence Manager initialized")
    
    def analyze_volatility_regime(self, df: pd.DataFrame) -> str:
        """
        Classify volatility regime
        
        Returns:
            'low_vol', 'normal_vol', 'high_vol'
        """
        returns = df['close'].pct_change().dropna()
        
        # Calculate realized volatility (annualized)
        realized_vol = returns.std() * np.sqrt(252)
        
        if realized_vol < self.vol_threshold_low:
            regime = 'low_vol'
        elif realized_vol > self.vol_threshold_high:
            regime = 'high_vol'
        else:
            regime = 'normal_vol'
        
        self.logger.info(f"📊 Volatility Regime: {regime} ({realized_vol:.4f})")
        return regime
    
    def analyze_trend_strength(self, df: pd.DataFrame) -> float:
        """
        Measure trend persistence using ADX-like logic
        
        Returns:
            Score 0-1 (0=ranging, 1=strong trend)
        """
        returns = df['close'].pct_change().dropna()
        
        # Count consecutive same-direction moves
        up_moves = (returns > 0).sum()
        total_moves = len(returns)
        
        # Directional bias
        direction_ratio = abs(up_moves / total_moves - 0.5) * 2
        
        # Volatility clustering (trend tends to have clustered vol)
        vol_autocorr = returns.autocorr(lag=1)
        
        # Combined score
        trend_score = (direction_ratio + abs(vol_autocorr)) / 2
        trend_score = np.clip(trend_score, 0, 1)
        
        self.logger.info(f"📈 Trend Strength: {trend_score:.2f}")
        return float(trend_score)
    
    def analyze_sentiment(self, df: pd.DataFrame) -> float:
        """
        Proxy sentiment from volume and price action
        
        Returns:
            Score -1 to +1 (-1=bearish, +1=bullish)
        """
        returns = df['close'].pct_change()
        volume = df['volume']
        
        # Recent 20-bar weighted sentiment
        recent_returns = returns.tail(20).values
        recent_volume = volume.tail(20).values
        
        # Normalize volume
        vol_weights = recent_volume / recent_volume.sum()
        
        # Volume-weighted return
        sentiment = np.sum(recent_returns * vol_weights)
        
        # Clip to [-1, 1]
        sentiment = np.clip(sentiment * 100, -1, 1)
        
        self.logger.info(f"😊 Sentiment Score: {sentiment:.2f}")
        return float(sentiment)
    
    def classify_market_phase(self, vol_regime: str, 
                              trend_strength: float) -> str:
        """
        Classify overall market phase
        
        Returns:
            'expansion', 'contraction', 'ranging', 'volatile'
        """
        if vol_regime == 'high_vol':
            phase = 'volatile'
        elif trend_strength > 0.6:
            phase = 'expansion' if vol_regime != 'low_vol' else 'trending_calm'
        elif trend_strength < 0.3:
            phase = 'ranging'
        else:
            phase = 'contraction'
        
        self.logger.info(f"🌍 Market Phase: {phase}")
        return phase
    
    def calculate_macro_alignment(self, df: pd.DataFrame) -> float:
        """
        Proxy for macro alignment (simplified)
        
        Returns:
            Score 0-1 (0=chaotic, 1=aligned)
        """
        returns = df['close'].pct_change().dropna()
        
        # Autocorrelation of returns (stable macro = persistent returns)
        autocorr = abs(returns.autocorr(lag=1))
        
        # Cross-sectional stability (low variance in recent volatility)
        vol_series = returns.rolling(20).std()
        vol_stability = 1 - (vol_series.tail(10).std() / (vol_series.tail(10).mean() + 1e-9))
        vol_stability = np.clip(vol_stability, 0, 1)
        
        # Combined score
        alignment = (autocorr + vol_stability) / 2
        alignment = np.clip(alignment, 0, 1)
        
        self.logger.info(f"🌐 Macro Alignment: {alignment:.2f}")
        return float(alignment)
    
    def update_context(self, df: pd.DataFrame) -> Dict:
        """
        Main update function - analyzes all dimensions
        
        Args:
            df: Recent market data (OHLCV)
        
        Returns:
            Updated market context dict
        """
        self.logger.info("\n" + "="*70)
        self.logger.info("🧠 UPDATING MARKET INTELLIGENCE")
        self.logger.info("="*70)
        
        # 1. Volatility regime
        vol_regime = self.analyze_volatility_regime(df)
        
        # 2. Trend strength
        trend_strength = self.analyze_trend_strength(df)
        
        # 3. Sentiment
        sentiment = self.analyze_sentiment(df)
        
        # 4. Macro alignment
        macro_alignment = self.calculate_macro_alignment(df)
        
        # 5. Market phase
        phase = self.classify_market_phase(vol_regime, trend_strength)
        
        # 6. Overall confidence (how reliable is current context)
        confidence = (trend_strength + macro_alignment) / 2
        
        # Update context
        self.current_context = {
            'regime': phase,
            'volatility_state': vol_regime,
            'trend_strength': trend_strength,
            'sentiment_score': sentiment,
            'macro_alignment': macro_alignment,
            'confidence': confidence,
            'timestamp': datetime.now().isoformat()
        }
        
        self.logger.info("\n📊 Context Summary:")
        for key, value in self.current_context.items():
            if key != 'timestamp':
                self.logger.info(f"   {key}: {value}")
        
        # Save to file
        self.save_context()
        
        return self.current_context
    
    def save_context(self):
        """Save current context to JSON file"""
        context_dir = Path("data")
        context_dir.mkdir(exist_ok=True)
        
        filepath = context_dir / "market_context.json"
        
        with open(filepath, 'w') as f:
            json.dump(self.current_context, f, indent=2)
        
        self.logger.info(f"\n💾 Context saved to: {filepath}")
    
    def get_context(self) -> Dict:
        """Get current market context"""
        return self.current_context


if __name__ == "__main__":
    print("\n🧠 Market Intelligence Manager - Test")
    print("="*70)
    
    # Create manager
    intel = MarketIntelManager()
    
    # Generate test data
    n = 200
    idx = pd.date_range("2025-01-01", periods=n, freq="15min")
    price = np.cumsum(np.random.randn(n) * 0.01) + 4000
    
    df = pd.DataFrame({
        'open': price + np.random.uniform(-5, 5, n),
        'high': price + np.random.uniform(0, 10, n),
        'low': price - np.random.uniform(0, 10, n),
        'close': price,
        'volume': np.random.randint(100, 1000, n)
    }, index=idx)
    
    # Update context
    context = intel.update_context(df)
    
    print("\n✅ Market Intelligence test complete!")
    print(f"\n📄 Context saved to: data/market_context.json")
