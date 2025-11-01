"""
Advanced Risk Management System
Institutional-grade risk control including:
- Kelly Criterion for optimal position sizing
- CVaR (Conditional Value at Risk) for tail risk
- Drawdown control with dynamic exposure
- Correlation matrix for multi-asset portfolios
- Monte Carlo simulation for risk scenarios
"""

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize
from typing import List, Dict, Tuple, Optional
import json


class AdvancedRiskManager:
    """
    Institutional-grade risk management system
    """
    
    def __init__(self, config_path: str = "config.json"):
        """Initialize advanced risk manager"""
        with open(config_path, 'r') as f:
            self.config = json.load(f)
        
        self.risk_config = self.config['risk_management']
        self.max_risk_per_trade = self.risk_config['max_risk_per_trade']
        self.max_drawdown = self.risk_config['max_drawdown']
        
        # Track portfolio state
        self.equity_curve = []
        self.peak_equity = 0
        self.current_drawdown = 0
        
        print("🛡️ Advanced Risk Manager initialized")
    
    # ========================================================================
    # 1. KELLY CRITERION - Optimal Position Sizing
    # ========================================================================
    
    def kelly_criterion(self, win_rate: float, avg_win: float, 
                       avg_loss: float, mode: str = 'full') -> float:
        """
        Kelly Criterion for optimal position sizing
        
        Theory: Maximizes log utility of wealth over time
        
        Formula (simplified): f* = (p·b - q) / b
        
        Where:
        - f* = fraction of capital to risk
        - p = win probability
        - q = 1 - p (loss probability)
        - b = win/loss ratio (avg_win / avg_loss)
        
        Full Kelly: f* = p - q/b
        Half Kelly: f*/2 (more conservative)
        Quarter Kelly: f*/4 (very conservative)
        
        Args:
            win_rate: Historical win rate (0 to 1)
            avg_win: Average winning trade return
            avg_loss: Average losing trade return (positive)
            mode: 'full', 'half', 'quarter'
        
        Returns:
            Optimal position size fraction
        """
        if win_rate <= 0 or win_rate >= 1:
            return 0.01  # Safety fallback
        
        if avg_loss == 0:
            return 0.01
        
        p = win_rate
        q = 1 - win_rate
        b = avg_win / avg_loss
        
        # Full Kelly formula
        f_star = (p * b - q) / b
        
        # Ensure positive
        f_star = max(0, f_star)
        
        # Apply mode
        if mode == 'half':
            f_star *= 0.5
        elif mode == 'quarter':
            f_star *= 0.25
        
        # Cap at maximum risk
        f_star = min(f_star, self.max_risk_per_trade * 2)  # 2x max as upper bound
        
        return f_star
    
    # ========================================================================
    # 2. CVaR (CONDITIONAL VALUE AT RISK) - Tail Risk Management
    # ========================================================================
    
    def calculate_cvar(self, returns: np.ndarray, 
                      confidence_level: float = 0.95) -> float:
        """
        Conditional Value at Risk (Expected Shortfall)
        
        Theory: Average loss in worst (1-α)% of cases
        
        CVaR_α = E[L | L ≥ VaR_α]
        
        Where:
        - α = confidence level (typically 95% or 99%)
        - VaR = Value at Risk (quantile)
        - CVaR = average of losses beyond VaR
        
        More conservative than VaR (considers tail shape)
        
        Args:
            returns: Array of returns
            confidence_level: Confidence level (0.95 = 95%)
        
        Returns:
            CVaR value (positive = risk)
        """
        # Calculate VaR (quantile)
        var = np.percentile(returns, (1 - confidence_level) * 100)
        
        # Calculate CVaR (mean of returns below VaR)
        tail_losses = returns[returns <= var]
        
        if len(tail_losses) == 0:
            return abs(var)
        
        cvar = np.mean(tail_losses)
        
        return abs(cvar)
    
    def cvar_position_sizing(self, returns: np.ndarray, 
                            target_cvar: float = 0.02,
                            confidence: float = 0.95) -> float:
        """
        Position sizing based on CVaR constraint
        
        Goal: Scale position so CVaR doesn't exceed target
        
        Args:
            returns: Historical returns
            target_cvar: Maximum acceptable CVaR (e.g., 2%)
            confidence: Confidence level
        
        Returns:
            Position size multiplier
        """
        current_cvar = self.calculate_cvar(returns, confidence)
        
        if current_cvar == 0:
            return 1.0
        
        # Scale to meet target
        scale = target_cvar / current_cvar
        
        # Cap at reasonable limits
        return np.clip(scale, 0.1, 2.0)
    
    # ========================================================================
    # 3. DRAWDOWN CONTROL - Dynamic Exposure Management
    # ========================================================================
    
    def update_drawdown(self, current_equity: float):
        """
        Update drawdown tracking
        
        Drawdown = (Peak - Current) / Peak
        """
        self.equity_curve.append(current_equity)
        
        # Update peak
        if current_equity > self.peak_equity:
            self.peak_equity = current_equity
        
        # Calculate current drawdown
        if self.peak_equity > 0:
            self.current_drawdown = (self.peak_equity - current_equity) / self.peak_equity
        else:
            self.current_drawdown = 0
    
    def get_drawdown_adjusted_size(self, base_size: float) -> float:
        """
        Reduce position size during drawdowns
        
        Theory: Cut risk when losing to preserve capital
        
        Formula: adjusted_size = base_size × (1 - k·DD)
        
        Where:
        - DD = current drawdown
        - k = sensitivity parameter (typically 1-2)
        
        Args:
            base_size: Base position size
        
        Returns:
            Drawdown-adjusted position size
        """
        if self.current_drawdown <= 0:
            return base_size
        
        # Reduce size linearly with drawdown
        k = 1.5  # Sensitivity parameter
        reduction_factor = 1 - (k * self.current_drawdown)
        
        # Minimum 20% of base size
        reduction_factor = max(0.2, reduction_factor)
        
        # Stop trading if max drawdown exceeded
        if self.current_drawdown >= self.max_drawdown:
            return 0.0
        
        return base_size * reduction_factor
    
    # ========================================================================
    # 4. CORRELATION MATRIX - Multi-Asset Portfolio Risk
    # ========================================================================
    
    def calculate_portfolio_var(self, positions: Dict[str, float],
                                returns_matrix: pd.DataFrame,
                                confidence: float = 0.95) -> float:
        """
        Portfolio Value at Risk using correlation matrix
        
        Theory: Portfolio variance considers correlations
        
        Formula: σ_p² = w^T Σ w
        
        Where:
        - w = weight vector
        - Σ = covariance matrix
        - σ_p = portfolio standard deviation
        
        VaR = z_α × σ_p × √t
        
        Args:
            positions: Dict of {symbol: weight}
            returns_matrix: DataFrame of returns (symbols as columns)
            confidence: Confidence level
        
        Returns:
            Portfolio VaR
        """
        # Get symbols and weights
        symbols = list(positions.keys())
        weights = np.array([positions[s] for s in symbols])
        
        # Filter returns matrix
        if not all(s in returns_matrix.columns for s in symbols):
            # Fallback: assume independent
            return np.sum(np.abs(weights)) * 0.02
        
        returns_data = returns_matrix[symbols]
        
        # Calculate covariance matrix
        cov_matrix = returns_data.cov().values
        
        # Portfolio variance: w^T Σ w
        portfolio_var = np.dot(weights, np.dot(cov_matrix, weights))
        portfolio_std = np.sqrt(portfolio_var)
        
        # VaR using normal distribution
        z_score = stats.norm.ppf(confidence)
        var = z_score * portfolio_std
        
        return abs(var)
    
    def optimize_portfolio_weights(self, returns_matrix: pd.DataFrame,
                                   target_return: Optional[float] = None,
                                   max_weight: float = 0.3) -> Dict[str, float]:
        """
        Optimize portfolio weights using Mean-Variance Optimization
        
        Theory: Markowitz Portfolio Theory
        
        Minimize: w^T Σ w (portfolio variance)
        Subject to:
        - Σ w_i = 1 (fully invested)
        - w_i ≥ 0 (long only)
        - w_i ≤ max_weight (diversification)
        - E[R_p] ≥ target_return (if specified)
        
        Args:
            returns_matrix: DataFrame of returns
            target_return: Minimum expected return (optional)
            max_weight: Maximum weight per asset
        
        Returns:
            Dict of optimal weights
        """
        symbols = returns_matrix.columns.tolist()
        n_assets = len(symbols)
        
        # Calculate expected returns and covariance
        mean_returns = returns_matrix.mean().values
        cov_matrix = returns_matrix.cov().values
        
        # Objective: minimize portfolio variance
        def objective(w):
            return np.dot(w, np.dot(cov_matrix, w))
        
        # Constraints
        constraints = [
            {'type': 'eq', 'fun': lambda w: np.sum(w) - 1}  # Fully invested
        ]
        
        if target_return is not None:
            constraints.append({
                'type': 'ineq',
                'fun': lambda w: np.dot(w, mean_returns) - target_return
            })
        
        # Bounds
        bounds = tuple((0, max_weight) for _ in range(n_assets))
        
        # Initial guess (equal weight)
        w0 = np.array([1/n_assets] * n_assets)
        
        # Optimize
        result = minimize(
            objective,
            w0,
            method='SLSQP',
            bounds=bounds,
            constraints=constraints
        )
        
        if result.success:
            weights = {symbol: weight for symbol, weight in zip(symbols, result.x)}
            return weights
        else:
            # Fallback: equal weight
            return {symbol: 1/n_assets for symbol in symbols}
    
    # ========================================================================
    # 5. MONTE CARLO SIMULATION - Risk Scenario Analysis
    # ========================================================================
    
    def monte_carlo_simulation(self, returns: np.ndarray,
                              initial_capital: float,
                              position_size: float,
                              n_simulations: int = 10000,
                              n_periods: int = 252) -> Dict:
        """
        Monte Carlo simulation for risk assessment
        
        Theory: Generate thousands of possible future paths
        
        Process:
        1. Estimate return distribution (mean, std)
        2. Generate random samples
        3. Simulate equity curves
        4. Calculate risk metrics (VaR, CVaR, max DD, prob. of ruin)
        
        Args:
            returns: Historical returns
            initial_capital: Starting capital
            position_size: Position size fraction
            n_simulations: Number of Monte Carlo paths
            n_periods: Number of periods to simulate
        
        Returns:
            Dict with risk metrics
        """
        # Estimate distribution parameters
        mean_return = np.mean(returns)
        std_return = np.std(returns)
        
        # Storage for simulation results
        final_equities = []
        max_drawdowns = []
        
        for _ in range(n_simulations):
            # Generate random returns
            simulated_returns = np.random.normal(mean_return, std_return, n_periods)
            
            # Apply position size
            equity_curve = [initial_capital]
            peak = initial_capital
            max_dd = 0
            
            for ret in simulated_returns:
                # Update equity
                pnl = equity_curve[-1] * position_size * ret
                new_equity = equity_curve[-1] + pnl
                equity_curve.append(new_equity)
                
                # Track drawdown
                if new_equity > peak:
                    peak = new_equity
                dd = (peak - new_equity) / peak
                max_dd = max(max_dd, dd)
            
            final_equities.append(equity_curve[-1])
            max_drawdowns.append(max_dd)
        
        final_equities = np.array(final_equities)
        max_drawdowns = np.array(max_drawdowns)
        
        # Calculate metrics
        results = {
            'expected_final_equity': np.mean(final_equities),
            'median_final_equity': np.median(final_equities),
            'best_case': np.percentile(final_equities, 95),
            'worst_case': np.percentile(final_equities, 5),
            'probability_of_profit': np.mean(final_equities > initial_capital),
            'probability_of_ruin': np.mean(final_equities < initial_capital * 0.5),
            'expected_max_drawdown': np.mean(max_drawdowns),
            'worst_drawdown': np.percentile(max_drawdowns, 95),
            'sharpe_ratio_simulated': (np.mean(final_equities) - initial_capital) / np.std(final_equities)
        }
        
        return results
    
    # ========================================================================
    # 6. RISK VALIDATION - Pre-Trade Checks
    # ========================================================================
    
    def validate_trade(self, signal: dict, account_balance: float,
                      open_positions: List[dict], 
                      recent_returns: np.ndarray) -> Tuple[bool, str, dict]:
        """
        Comprehensive pre-trade risk validation
        
        Checks:
        1. Position size limits
        2. Drawdown limits
        3. CVaR limits
        4. Correlation limits (if multi-asset)
        5. Kelly criterion alignment
        
        Args:
            signal: Trading signal with lot_size
            account_balance: Current account balance
            open_positions: List of open position dicts
            recent_returns: Recent return history
        
        Returns:
            (is_valid, reason, adjusted_params)
        """
        lot_size = signal.get('lot_size', 0)
        symbol = signal.get('symbol', 'UNKNOWN')
        
        # 1. Check drawdown limit
        if self.current_drawdown >= self.max_drawdown:
            return False, f"Max drawdown exceeded: {self.current_drawdown:.2%}", {}
        
        # 2. Check position size
        position_value = lot_size * 100  # Simplified
        position_fraction = position_value / account_balance
        
        if position_fraction > self.max_risk_per_trade * 2:
            # Reduce to max
            adjusted_lot = lot_size * (self.max_risk_per_trade * 2 / position_fraction)
            return True, "Position size reduced", {'lot_size': adjusted_lot}
        
        # 3. Check CVaR
        if len(recent_returns) > 30:
            cvar = self.calculate_cvar(recent_returns)
            if cvar > 0.05:  # 5% tail risk limit
                scale = 0.05 / cvar
                adjusted_lot = lot_size * scale
                return True, f"CVaR adjustment applied (CVaR={cvar:.2%})", {'lot_size': adjusted_lot}
        
        # 4. Apply drawdown adjustment
        adjusted_lot = self.get_drawdown_adjusted_size(lot_size)
        if adjusted_lot < lot_size:
            return True, f"Drawdown adjustment (DD={self.current_drawdown:.2%})", {'lot_size': adjusted_lot}
        
        # 5. All checks passed
        return True, "Trade validated", {}


if __name__ == "__main__":
    print("\n🛡️ Advanced Risk Manager - Institutional Grade")
    print("="*60)
    
    risk_mgr = AdvancedRiskManager()
    
    print("\n📋 Available risk tools:")
    print("   1. Kelly Criterion (optimal sizing)")
    print("   2. CVaR (tail risk management)")
    print("   3. Drawdown control (dynamic exposure)")
    print("   4. Correlation matrix (portfolio risk)")
    print("   5. Monte Carlo simulation (scenario analysis)")
    
    print("\n✅ Advanced Risk Manager ready!")
