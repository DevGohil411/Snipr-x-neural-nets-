"""
Data Loader Module
Handles fetching and loading market data from various sources (MT5, CSV, APIs)
"""

import pandas as pd
import json
from pathlib import Path
from typing import Optional, Tuple
from datetime import datetime


class DataLoader:
    """
    Responsible for fetching and loading OHLCV data
    """
    
    def __init__(self, config_path: str = "config.json"):
        """Initialize data loader with configuration"""
        with open(config_path, 'r') as f:
            self.config = json.load(f)
        
        self.symbol = self.config['data']['symbol']
        self.timeframe = self.config['data']['timeframe']
        self.raw_path = Path(self.config['data']['raw_data_path'])
        self.raw_path.mkdir(parents=True, exist_ok=True)
    
    def fetch_mt5_data(self, start_date: datetime, end_date: datetime) -> pd.DataFrame:
        """
        Fetch data from MetaTrader 5
        TODO: Implement MT5 connection and data fetching
        """
        raise NotImplementedError("MT5 integration pending")
    
    def load_csv_data(self, filepath: str) -> pd.DataFrame:
        """Load data from CSV file"""
        df = pd.read_csv(filepath, parse_dates=['time'])
        df.set_index('time', inplace=True)
        return df
    
    def save_raw_data(self, df: pd.DataFrame, filename: Optional[str] = None) -> str:
        """Save raw data to CSV"""
        if filename is None:
            filename = f"{self.symbol}_{self.timeframe}_{datetime.now().strftime('%Y%m%d')}.csv"
        
        filepath = self.raw_path / filename
        df.to_csv(filepath)
        print(f"✅ Data saved to: {filepath}")
        return str(filepath)
    
    def clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Clean and preprocess raw data
        - Remove duplicates
        - Handle missing values
        - Validate OHLCV columns
        """
        # Remove duplicates
        df = df[~df.index.duplicated(keep='first')]
        
        # Forward fill missing values
        df.fillna(method='ffill', inplace=True)
        
        # Drop any remaining NaN
        df.dropna(inplace=True)
        
        # Validate OHLCV columns
        required_cols = ['open', 'high', 'low', 'close', 'volume']
        assert all(col in df.columns for col in required_cols), "Missing required OHLCV columns"
        
        return df


if __name__ == "__main__":
    loader = DataLoader()
    print(f"📊 Data Loader initialized for {loader.symbol} on {loader.timeframe}")
