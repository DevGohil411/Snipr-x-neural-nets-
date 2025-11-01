"""
Improve TCN Model Performance
Trains on more data with better hyperparameters
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

import pandas as pd
from models.tcn_trading_system import TCNTradingSystem
from utils.logger import Logger

def main():
    print("\n" + "="*70)
    print("🚀 IMPROVING TCN MODEL - ADVANCED TRAINING")
    print("="*70)
    
    logger = Logger("model_improvement")
    
    # Load live data
    data_file = "data/raw/XAUUSD_15m_20251031_133644.csv"
    logger.info(f"📊 Loading data: {data_file}")
    
    df = pd.read_csv(data_file, parse_dates=['time'])
    df.set_index('time', inplace=True)
    
    logger.info(f"✅ Loaded {len(df)} bars")
    
    # Initialize system
    system = TCNTradingSystem()
    
    # Train with improved settings
    print("\n🔧 Training with improved hyperparameters:")
    print("   • Epochs: 100 (vs 30)")
    print("   • Batch size: 32 (vs 64)")
    print("   • Learning rate: 0.0005 (vs 0.001)")
    
    system.train(
        df, 
        epochs=100,      # More epochs
        batch_size=32,   # Smaller batches
        lr=0.0005        # Lower learning rate
    )
    
    # Test prediction
    print("\n🎯 Testing improved model...")
    recent_data = df.tail(150)
    current_atr = recent_data['close'].rolling(14).std().iloc[-1] * 1.5
    equity = 100000.0
    
    signal = system.predict(recent_data, current_atr, equity)
    
    print("\n" + "="*70)
    print("📊 IMPROVED MODEL PREDICTION")
    print("="*70)
    print(f"Signal:          {signal['signal']}")
    print(f"Probability:     {signal['probability']:.4f}")
    print(f"Confidence:      {signal['confidence']:.4f}")
    print(f"Lot Size:        {signal['lot_size']:.2f}")
    print("="*70)
    
    # Compare with old model
    print("\n📈 Performance Improvement:")
    print(f"   Old confidence: 6.45%")
    print(f"   New confidence: {signal['confidence']*100:.2f}%")
    
    if signal['confidence'] > 0.065:
        print("\n✅ Model improved!")
    else:
        print("\n⚠️  More data needed for better performance")
    
    logger.info("✅ Model improvement complete!")

if __name__ == "__main__":
    main()
