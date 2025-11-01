"""
Strategy Weight Manager
Dynamic Bayesian weighting of trading strategies based on:
- Recent performance
- Market context alignment
- Risk-adjusted returns
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List
import json
import sys
sys.path.append(str(Path(__file__).parent.parent))
from utils.logger import Logger


class StrategyWeightManager:
    """
    Adaptive strategy ensemble weighting system
    """
    
    def __init__(self, learning_rate: float = 0.05):
        self.logger = Logger("strategy_weights")
        
        # Strategy registry
        self.strategies = {
            'tcn_neural': 0.4,
            'mmxm': 0.3,
            'msb': 0.2,
            'breakout': 0.1
        }
        
        # Performance tracking
        self.performance_window = 30  # Last 30 trades
        self.trade_history = {name: [] for name in self.strategies}
        
        # Learning rate
        self.learning_rate = learning_rate
        
        self.logger.info("⚖️  Strategy Weight Manager initialized")
        self.logger.info(f"   Initial weights: {self.strategies}")
    
    def update_performance(self, strategy_name: str, pnl: float, 
                          market_context: Dict):
        """
        Record strategy performance
        
        Args:
            strategy_name: Name of strategy
            pnl: Profit/Loss of trade
            market_context: Current market context
        """
        if strategy_name not in self.strategies:
            self.logger.warning(f"Unknown strategy: {strategy_name}")
            return
        
        # Record trade
        self.trade_history[strategy_name].append({
            'pnl': pnl,
            'context': market_context.copy(),
            'timestamp': pd.Timestamp.now()
        })
        
        # Keep only recent window
        if len(self.trade_history[strategy_name]) > self.performance_window:
            self.trade_history[strategy_name].pop(0)
        
        self.logger.info(f"📊 Performance updated: {strategy_name} | PnL: {pnl:.2f}")
    
    def calculate_strategy_score(self, strategy_name: str, 
                                 market_context: Dict) -> float:
        """
        Calculate performance score for strategy
        
        Score = (win_rate * avg_win) - (loss_rate * avg_loss) + context_bonus
        
        Args:
            strategy_name: Name of strategy
            market_context: Current market context
        
        Returns:
            Performance score (-1 to 1)
        """
        history = self.trade_history[strategy_name]
        
        if len(history) < 5:  # Need minimum trades
            return 0.0
        
        # Extract PnLs
        pnls = [trade['pnl'] for trade in history]
        
        # Win rate and avg win/loss
        wins = [p for p in pnls if p > 0]
        losses = [p for p in pnls if p < 0]
        
        win_rate = len(wins) / len(pnls) if len(pnls) > 0 else 0
        avg_win = np.mean(wins) if len(wins) > 0 else 0
        avg_loss = abs(np.mean(losses)) if len(losses) > 0 else 0
        
        # Base score
        base_score = (win_rate * avg_win) - ((1 - win_rate) * avg_loss)
        
        # Context alignment bonus
        context_bonus = self._context_alignment_bonus(strategy_name, market_context)
        
        # Combined score
        score = base_score + context_bonus
        score = np.clip(score, -1, 1)
        
        return float(score)
    
    def _context_alignment_bonus(self, strategy_name: str, 
                                  market_context: Dict) -> float:
        """
        Bonus/penalty based on strategy-context fit
        
        Logic:
        - MMXM: Prefers low_vol + ranging
        - MSB: Prefers high_vol + volatile
        - Breakout: Prefers expansion + strong trend
        - TCN: Adaptable (no specific preference)
        """
        regime = market_context.get('regime', 'unknown')
        vol_state = market_context.get('volatility_state', 'normal_vol')
        trend_strength = market_context.get('trend_strength', 0.5)
        
        bonus = 0.0
        
        if strategy_name == 'mmxm':
            if vol_state == 'low_vol' and regime == 'ranging':
                bonus = 0.2
            elif vol_state == 'high_vol':
                bonus = -0.2
        
        elif strategy_name == 'msb':
            if vol_state == 'high_vol' or regime == 'volatile':
                bonus = 0.2
            elif vol_state == 'low_vol':
                bonus = -0.1
        
        elif strategy_name == 'breakout':
            if trend_strength > 0.6 and regime == 'expansion':
                bonus = 0.3
            elif regime == 'ranging':
                bonus = -0.2
        
        elif strategy_name == 'tcn_neural':
            # Slightly prefer stable contexts
            if market_context.get('confidence', 0) > 0.6:
                bonus = 0.1
        
        return bonus
    
    def update_weights(self, market_context: Dict):
        """
        Update strategy weights using Bayesian-like approach
        
        Formula:
        w_i(t+1) = w_i(t) + η [score_i(t) - mean_score(t)]
        
        Then normalize to sum=1
        """
        self.logger.info("\n" + "="*70)
        self.logger.info("⚖️  UPDATING STRATEGY WEIGHTS")
        self.logger.info("="*70)
        
        # Calculate scores for all strategies
        scores = {}
        for name in self.strategies:
            score = self.calculate_strategy_score(name, market_context)
            scores[name] = score
            self.logger.info(f"   {name}: score={score:.3f}")
        
        # Mean score
        mean_score = np.mean(list(scores.values()))
        
        # Update weights
        for name in self.strategies:
            adjustment = self.learning_rate * (scores[name] - mean_score)
            self.strategies[name] += adjustment
        
        # Normalize to sum=1
        total_weight = sum(self.strategies.values())
        for name in self.strategies:
            self.strategies[name] /= total_weight
        
        # Ensure non-negative and minimum 5%
        for name in self.strategies:
            self.strategies[name] = max(0.05, self.strategies[name])
        
        # Re-normalize
        total_weight = sum(self.strategies.values())
        for name in self.strategies:
            self.strategies[name] /= total_weight
        
        self.logger.info("\n📊 Updated weights:")
        for name, weight in self.strategies.items():
            self.logger.info(f"   {name}: {weight:.2%}")
        
        # Save weights
        self.save_weights()
    
    def save_weights(self):
        """Save current weights to file"""
        weights_dir = Path("data")
        weights_dir.mkdir(exist_ok=True)
        
        filepath = weights_dir / "strategy_weights.json"
        
        with open(filepath, 'w') as f:
            json.dump({
                'weights': self.strategies,
                'timestamp': pd.Timestamp.now().isoformat()
            }, f, indent=2)
        
        self.logger.info(f"\n💾 Weights saved to: {filepath}")
    
    def get_weights(self) -> Dict[str, float]:
        """Get current strategy weights"""
        return self.strategies.copy()


if __name__ == "__main__":
    print("\n⚖️  Strategy Weight Manager - Test")
    print("="*70)
    
    # Create manager
    manager = StrategyWeightManager()
    
    # Simulate some trades
    market_context = {
        'regime': 'ranging',
        'volatility_state': 'low_vol',
        'trend_strength': 0.3,
        'confidence': 0.7
    }
    
    # MMXM performs well in ranging
    for _ in range(10):
        manager.update_performance('mmxm', np.random.uniform(5, 15), market_context)
    
    # MSB performs poorly in low vol
    for _ in range(10):
        manager.update_performance('msb', np.random.uniform(-10, -5), market_context)
    
    # Update weights
    manager.update_weights(market_context)
    
    print("\n✅ Strategy Weight Manager test complete!")
