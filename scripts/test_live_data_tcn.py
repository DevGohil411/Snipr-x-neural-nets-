"""
Test TCN Trading System on Live MT5 Data
Uses the CSV file fetched from your real MT5 account
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

import pandas as pd
import numpy as np
from models.tcn_trading_system import TCNTradingSystem
from utils.logger import Logger

def main():
    print("\n" + "="*70)
    print("🔥 TCN SYSTEM TEST - LIVE MT5 DATA")
    print("="*70)
    
    logger = Logger("tcn_live_test")
    
    # Load your live MT5 data
    data_file = "data/raw/XAUUSD_15m_20251031_133644.csv"
    logger.info(f"📊 Loading live data from: {data_file}")
    
    df = pd.read_csv(data_file, parse_dates=['time'])
    df.set_index('time', inplace=True)
    
    logger.info(f"✅ Data loaded: {len(df)} bars")
    logger.info(f"   Date range: {df.index[0]} to {df.index[-1]}")
    logger.info(f"   Latest close: {df['close'].iloc[-1]:.2f}")
    
    # Initialize TCN system
    logger.info("\n🧠 Initializing TCN Trading System...")
    system = TCNTradingSystem()
    
    # Train on live data
    logger.info("\n🚀 Training TCN on live MT5 data...")
    logger.info(f"   Training bars: {int(len(df) * 0.8)}")
    logger.info(f"   Validation bars: {int(len(df) * 0.2)}")
    
    system.train(df, epochs=30, batch_size=32, lr=0.001)
    
    # Test prediction on recent data
    logger.info("\n🎯 Testing prediction on latest 100 bars...")
    recent_data = df.tail(150)  # Need extra for feature calculation
    current_atr = recent_data['close'].rolling(14).std().iloc[-1] * 1.5  # Estimate
    equity = 100000.0
    
    signal = system.predict(recent_data, current_atr, equity)
    
    print("\n" + "="*70)
    print("📊 LIVE PREDICTION RESULT")
    print("="*70)
    print(f"Signal:             {signal['signal']}")
    print(f"Probability:        {signal['probability']:.4f}")
    print(f"Raw Probability:    {signal['probability_raw']:.4f}")
    print(f"Position Weight:    {signal['position_weight']:.4f}")
    print(f"Lot Size:           {signal['lot_size']:.2f}")
    print(f"Volatility:         {signal['volatility']:.6f}")
    print(f"Confidence:         {signal['confidence']:.4f}")
    print("="*70)
    
    # Interpretation
    print("\n💡 Interpretation:")
    if signal['signal'] == 'BUY':
        print(f"   🟢 BUY signal detected")
        print(f"   📈 Model predicts upward movement with {signal['confidence']:.1%} confidence")
    elif signal['signal'] == 'SELL':
        print(f"   🔴 SELL signal detected")
        print(f"   📉 Model predicts downward movement with {signal['confidence']:.1%} confidence")
    else:
        print(f"   ⚪ HOLD - Neutral zone, insufficient confidence")
    
    print(f"\n💰 Recommended action:")
    print(f"   Entry: Market order")
    print(f"   Size: {signal['lot_size']:.2f} lots")
    print(f"   Risk: {signal['position_weight']*100:.2f}% of equity")
    
    logger.info("\n✅ Live data test complete!")
    print("\n")

if __name__ == "__main__":
    main()
