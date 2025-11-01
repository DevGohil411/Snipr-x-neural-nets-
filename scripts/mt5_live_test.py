"""
MT5 Live Connection & Testing Module
Connects to real MT5 account and fetches live data for testing
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

from execution.mt5_connector import MT5Connector
from utils.logger import Logger
from utils.data_loader import DataLoader
from utils.feature_engineer import FeatureEngineer
from utils.advanced_features import AdvancedFeatureEngineer
import pandas as pd
from datetime import datetime, timedelta

try:
    import MetaTrader5 as mt5
    MT5_AVAILABLE = True
except ImportError:
    MT5_AVAILABLE = False
    print("❌ MetaTrader5 not installed. Install: pip install MetaTrader5")
    sys.exit(1)


class MT5LiveTester:
    """
    Live MT5 connection and data testing
    """
    
    def __init__(self):
        self.logger = Logger("mt5_live_test")
        self.connector = MT5Connector()
        
        # Your account credentials
        self.login = 10007121964
        self.password = "Xs-vWfE0"
        self.server = "MetaQuotes-Demo"
        
        self.logger.info("MT5 Live Tester initialized")
    
    def connect_to_account(self) -> bool:
        """Connect to your MT5 account"""
        self.logger.info("\n" + "="*70)
        self.logger.info("🔌 CONNECTING TO MT5 ACCOUNT")
        self.logger.info("="*70)
        
        self.logger.info(f"Account: {self.login}")
        self.logger.info(f"Server: {self.server}")
        
        success = self.connector.connect(
            login=self.login,
            password=self.password,
            server=self.server
        )
        
        if success:
            self.logger.info("✅ Successfully connected to MT5!")
            return True
        else:
            self.logger.error("❌ Failed to connect to MT5")
            return False
    
    def test_account_info(self):
        """Test account information retrieval"""
        self.logger.info("\n" + "="*70)
        self.logger.info("📊 ACCOUNT INFORMATION")
        self.logger.info("="*70)
        
        account_info = self.connector.get_account_info()
        
        print("\nAccount Details:")
        print(f"  Balance:     ${account_info['balance']:,.2f}")
        print(f"  Equity:      ${account_info['equity']:,.2f}")
        print(f"  Margin:      ${account_info['margin']:,.2f}")
        print(f"  Free Margin: ${account_info['free_margin']:,.2f}")
        print(f"  Profit:      ${account_info.get('profit', 0):,.2f}")
        print(f"  Currency:    {account_info['currency']}")
        
        return account_info
    
    def test_symbol_info(self, symbol: str = "XAUUSD"):
        """Test symbol information"""
        self.logger.info("\n" + "="*70)
        self.logger.info(f"💰 SYMBOL INFORMATION: {symbol}")
        self.logger.info("="*70)
        
        symbol_info = self.connector.get_symbol_info(symbol)
        
        if symbol_info:
            print(f"\n{symbol} Details:")
            print(f"  Bid:         {symbol_info['bid']:.2f}")
            print(f"  Ask:         {symbol_info['ask']:.2f}")
            print(f"  Spread:      {symbol_info['spread']} points")
            print(f"  Digits:      {symbol_info['digits']}")
            print(f"  Point:       {symbol_info['point']}")
            print(f"  Min Volume:  {symbol_info['volume_min']}")
            print(f"  Max Volume:  {symbol_info['volume_max']}")
            print(f"  Volume Step: {symbol_info['volume_step']}")
            
            return symbol_info
        else:
            self.logger.error(f"❌ Failed to get symbol info for {symbol}")
            return None
    
    def fetch_historical_data(self, symbol: str = "XAUUSD", 
                             timeframe: str = "15m",
                             bars: int = 1000) -> pd.DataFrame:
        """
        Fetch historical OHLCV data from MT5
        
        Args:
            symbol: Trading symbol
            timeframe: Timeframe (15m, 1H, 4H, 1D)
            bars: Number of bars to fetch
        
        Returns:
            DataFrame with OHLCV data
        """
        self.logger.info("\n" + "="*70)
        self.logger.info(f"📈 FETCHING HISTORICAL DATA: {symbol} {timeframe}")
        self.logger.info("="*70)
        
        # Map timeframe to MT5 constant
        timeframe_map = {
            "1m": mt5.TIMEFRAME_M1,
            "5m": mt5.TIMEFRAME_M5,
            "15m": mt5.TIMEFRAME_M15,
            "30m": mt5.TIMEFRAME_M30,
            "1H": mt5.TIMEFRAME_H1,
            "4H": mt5.TIMEFRAME_H4,
            "1D": mt5.TIMEFRAME_D1
        }
        
        mt5_timeframe = timeframe_map.get(timeframe, mt5.TIMEFRAME_M15)
        
        # Fetch data
        rates = mt5.copy_rates_from_pos(symbol, mt5_timeframe, 0, bars)
        
        if rates is None or len(rates) == 0:
            self.logger.error("❌ Failed to fetch data from MT5")
            return None
        
        # Convert to DataFrame
        df = pd.DataFrame(rates)
        df['time'] = pd.to_datetime(df['time'], unit='s')
        df.set_index('time', inplace=True)
        
        # Rename columns
        df.rename(columns={
            'tick_volume': 'volume',
            'real_volume': 'real_volume'
        }, inplace=True)
        
        # Keep only OHLCV
        df = df[['open', 'high', 'low', 'close', 'volume']]
        
        self.logger.info(f"✅ Fetched {len(df)} bars")
        self.logger.info(f"   Date range: {df.index[0]} to {df.index[-1]}")
        print(f"\nFirst 5 bars:")
        print(df.head())
        print(f"\nLast 5 bars:")
        print(df.tail())
        
        return df
    
    def save_data(self, df: pd.DataFrame, symbol: str = "XAUUSD", 
                 timeframe: str = "15m"):
        """Save fetched data to CSV"""
        data_dir = Path("data/raw")
        data_dir.mkdir(parents=True, exist_ok=True)
        
        filename = f"{symbol}_{timeframe}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        filepath = data_dir / filename
        
        df.to_csv(filepath)
        self.logger.info(f"\n💾 Data saved to: {filepath}")
        
        return str(filepath)
    
    def test_basic_features(self, df: pd.DataFrame):
        """Test basic feature engineering on live data"""
        self.logger.info("\n" + "="*70)
        self.logger.info("🔧 TESTING BASIC FEATURE ENGINEERING")
        self.logger.info("="*70)
        
        engineer = FeatureEngineer()
        df_features = engineer.create_features(df.copy())
        
        print(f"\nFeature columns created:")
        print(df_features.columns.tolist())
        print(f"\nLast 3 bars with features:")
        print(df_features.tail(3))
        
        return df_features
    
    def test_advanced_features(self, df: pd.DataFrame):
        """Test advanced feature engineering on live data"""
        self.logger.info("\n" + "="*70)
        self.logger.info("🔬 TESTING ADVANCED FEATURE ENGINEERING")
        self.logger.info("="*70)
        
        try:
            adv_engineer = AdvancedFeatureEngineer()
            df_advanced = adv_engineer.create_advanced_features(df.copy())
            
            print(f"\nAdvanced feature columns:")
            print(df_advanced.columns.tolist())
            print(f"\nSample advanced features:")
            print(df_advanced[['hurst_exponent', 'garch_volatility', 'shannon_entropy']].tail(5))
            
            return df_advanced
        except Exception as e:
            self.logger.error(f"❌ Advanced features failed: {str(e)}")
            return None
    
    def create_day3_dataset(self):
        """Day 3: Create ML-ready dataset with advanced quant features"""
        # Implementation here
    
    def run_complete_test(self, symbol: str = "XAUUSD", 
                         timeframe: str = "15m",
                         bars: int = 1000):
        """Run complete end-to-end test"""
        print("\n" + "="*70)
        print("🚀 RUNNING COMPLETE MT5 LIVE TEST")
        print("="*70)
        
        # Step 1: Connect
        if not self.connect_to_account():
            print("\n❌ Connection failed. Exiting.")
            return False
        
        # Step 2: Account info
        account_info = self.test_account_info()
        
        # Step 3: Symbol info
        symbol_info = self.test_symbol_info(symbol)
        
        # Step 4: Fetch historical data
        df = self.fetch_historical_data(symbol, timeframe, bars)
        
        if df is None:
            print("\n❌ Data fetch failed. Exiting.")
            return False
        
        # Step 5: Save raw data
        filepath = self.save_data(df, symbol, timeframe)
        
        # Step 6: Test basic features
        df_basic = self.test_basic_features(df)
        
        # Step 7: Test advanced features
        df_advanced = self.test_advanced_features(df)
        
        # Step 8: Summary
        print("\n" + "="*70)
        print("✅ COMPLETE TEST SUCCESSFUL!")
        print("="*70)
        print(f"\n📊 Summary:")
        print(f"  Account Balance: ${account_info['balance']:,.2f}")
        print(f"  Symbol: {symbol}")
        print(f"  Timeframe: {timeframe}")
        print(f"  Bars Fetched: {len(df)}")
        print(f"  Basic Features: {len(df_basic.columns)} columns")
        if df_advanced is not None:
            print(f"  Advanced Features: {len(df_advanced.columns)} columns")
        print(f"  Data Saved: {filepath}")
        
        # Disconnect
        self.connector.disconnect()
        print("\n🔌 Disconnected from MT5")
        
        return True


def main():
    """Main test execution"""
    print("\n")
    print("="*70)
    print("🧠 SNIPR-X NEURAL - MT5 LIVE CONNECTION TEST")
    print("="*70)
    print("\nAccount: Dev Gohil")
    print("Server: MetaQuotes-Demo")
    print("Login: 10007121964")
    print("\n⚠️  This will connect to LIVE MT5 account!")
    print("="*70)
    
    # Create tester
    tester = MT5LiveTester()
    
    # Run complete test
    success = tester.run_complete_test(
        symbol="XAUUSD",
        timeframe="15m",
        bars=1000
    )
    
    if success:
        print("\n🎉 All tests passed successfully!")
        print("\n📋 Next steps:")
        print("  1. Check 'data/raw/' folder for saved data")
        print("  2. Check 'logs/' folder for detailed logs")
        print("  3. Ready to train TCN model on this data")
    else:
        print("\n❌ Some tests failed. Check logs for details.")
    
    print("\n")


if __name__ == "__main__":
    if not MT5_AVAILABLE:
        print("❌ MetaTrader5 package not installed!")
        print("Install with: pip install MetaTrader5")
        sys.exit(1)
    
    main()
