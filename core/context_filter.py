"""
Context-Aware Execution Filter
Validates signals before execution based on:
- Strategy signal strength
- Market context alignment
- Meta-model confidence
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

from typing import Dict, Tuple
from utils.logger import Logger


class ContextFilter:
    """
    Pre-execution filtering system
    """
    
    def __init__(self, 
                 min_confidence: float = 0.65,
                 min_trust_score: float = 0.60,
                 min_signal_strength: float = 0.55):
        self.logger = Logger("context_filter")
        
        self.min_confidence = min_confidence
        self.min_trust_score = min_trust_score
        self.min_signal_strength = min_signal_strength
        
        # Track filter decisions
        self.total_signals = 0
        self.passed_signals = 0
        self.rejected_signals = 0
        
        self.logger.info("🔍 Context Filter initialized")
        self.logger.info(f"   Min confidence: {min_confidence}")
        self.logger.info(f"   Min trust score: {min_trust_score}")
        self.logger.info(f"   Min signal strength: {min_signal_strength}")
    
    def validate_signal(self, signal: Dict, market_context: Dict, 
                       trust_score: float) -> Tuple[bool, str]:
        """
        Validate signal for execution
        
        Args:
            signal: Trading signal
            market_context: Current market context
            trust_score: Meta-model trust score
        
        Returns:
            (should_execute, reason)
        """
        self.total_signals += 1
        
        # Check 1: Signal strength
        signal_confidence = signal.get('confidence', 0)
        if signal_confidence < self.min_signal_strength:
            self.rejected_signals += 1
            reason = f"Signal too weak: {signal_confidence:.2f} < {self.min_signal_strength}"
            self.logger.info(f"❌ REJECTED: {reason}")
            return False, reason
        
        # Check 2: Market context confidence
        context_confidence = market_context.get('confidence', 0)
        if context_confidence < self.min_confidence:
            self.rejected_signals += 1
            reason = f"Context uncertain: {context_confidence:.2f} < {self.min_confidence}"
            self.logger.info(f"❌ REJECTED: {reason}")
            return False, reason
        
        # Check 3: Meta-model trust score
        if trust_score < self.min_trust_score:
            self.rejected_signals += 1
            reason = f"Low trust score: {trust_score:.2f} < {self.min_trust_score}"
            self.logger.info(f"❌ REJECTED: {reason}")
            return False, reason
        
        # Check 4: Context alignment
        regime = market_context.get('regime', 'unknown')
        if regime == 'volatile' and signal_confidence < 0.75:
            self.rejected_signals += 1
            reason = f"High volatility requires stronger signal"
            self.logger.info(f"❌ REJECTED: {reason}")
            return False, reason
        
        # All checks passed
        self.passed_signals += 1
        self.logger.info(f"✅ PASSED: Signal validated for execution")
        return True, "Signal validated"
    
    def get_filter_stats(self) -> Dict:
        """Get filtering statistics"""
        pass_rate = (self.passed_signals / self.total_signals * 100) if self.total_signals > 0 else 0
        
        return {
            'total_signals': self.total_signals,
            'passed': self.passed_signals,
            'rejected': self.rejected_signals,
            'pass_rate': f"{pass_rate:.1f}%"
        }


if __name__ == "__main__":
    print("\n🔍 Context Filter - Test")
    print("="*70)
    
    # Create filter
    filter_sys = ContextFilter()
    
    # Test signals
    test_cases = [
        # (signal, context, trust, expected_result)
        (
            {'confidence': 0.8, 'probability': 0.75},
            {'confidence': 0.7, 'regime': 'expansion'},
            0.65,
            True
        ),
        (
            {'confidence': 0.5, 'probability': 0.55},  # Weak signal
            {'confidence': 0.8, 'regime': 'expansion'},
            0.70,
            False
        ),
        (
            {'confidence': 0.8, 'probability': 0.75},
            {'confidence': 0.5, 'regime': 'expansion'},  # Low context
            0.70,
            False
        ),
        (
            {'confidence': 0.8, 'probability': 0.75},
            {'confidence': 0.8, 'regime': 'expansion'},
            0.40,  # Low trust
            False
        ),
    ]
    
    print("\n🧪 Running test cases...")
    for i, (signal, context, trust, expected) in enumerate(test_cases, 1):
        passed, reason = filter_sys.validate_signal(signal, context, trust)
        status = "✅" if passed == expected else "❌"
        print(f"\n{status} Test {i}: {reason}")
    
    # Print stats
    print("\n📊 Filter Statistics:")
    stats = filter_sys.get_filter_stats()
    for key, value in stats.items():
        print(f"   {key}: {value}")
    
    print("\n✅ Context Filter test complete!")
