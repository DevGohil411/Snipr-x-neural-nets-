"""
MetaTrader 5 Connector Module
Handles connection and communication with MT5 terminal
"""

import json
from pathlib import Path
import sys
from typing import Optional, Dict, List
from datetime import datetime

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))
from utils.logger import Logger

try:
    import MetaTrader5 as mt5
    MT5_AVAILABLE = True
except ImportError:
    MT5_AVAILABLE = False
    print("⚠️  MetaTrader5 package not installed. Install with: pip install MetaTrader5")


class MT5Connector:
    """
    Interface for MetaTrader 5 API
    """
    
    def __init__(self, config_path: str = "config.json"):
        """Initialize MT5 connector"""
        with open(config_path, 'r') as f:
            self.config = json.load(f)
        
        self.execution_config = self.config['execution']
        self.logger = Logger("mt5_connector")
        self.connected = False
        self.account_info = None
        
        if not MT5_AVAILABLE:
            self.logger.warning("MT5 package not available, running in simulation mode")
    
    def connect(self, login: Optional[int] = None, 
                password: Optional[str] = None, 
                server: Optional[str] = None) -> bool:
        """
        Establish connection to MT5 terminal
        
        Args:
            login: MT5 account number
            password: MT5 account password
            server: MT5 broker server
        
        Returns:
            True if connected successfully
        """
        if not MT5_AVAILABLE:
            self.logger.warning("MT5 not available, simulating connection")
            self.connected = True
            return True
        
        try:
            # Initialize MT5
            if not mt5.initialize():
                self.logger.error(f"MT5 initialization failed: {mt5.last_error()}")
                return False
            
            # Login if credentials provided
            if login and password and server:
                authorized = mt5.login(login, password, server)
                if not authorized:
                    self.logger.error(f"MT5 login failed: {mt5.last_error()}")
                    return False
            
            # Get account info
            self.account_info = mt5.account_info()
            if self.account_info is None:
                self.logger.error("Failed to get account info")
                return False
            
            self.connected = True
            self.logger.info(f"✅ Connected to MT5 | Account: {self.account_info.login}")
            return True
            
        except Exception as e:
            self.logger.error(f"❌ MT5 connection error: {str(e)}")
            return False
    
    def disconnect(self):
        """Close MT5 connection"""
        if MT5_AVAILABLE and self.connected:
            mt5.shutdown()
            self.connected = False
            self.logger.info("MT5 connection closed")
    
    def get_account_info(self) -> Dict:
        """Get account balance and equity"""
        if not self.connected:
            return {
                'balance': 100000.0,
                'equity': 100000.0,
                'margin': 0.0,
                'free_margin': 100000.0,
                'margin_level': 0.0,
                'currency': 'USD'
            }
        
        if not MT5_AVAILABLE:
            return self._get_simulated_account()
        
        try:
            account = mt5.account_info()
            if account is None:
                self.logger.error("Failed to get account info")
                return self._get_simulated_account()
            
            return {
                'balance': account.balance,
                'equity': account.equity,
                'margin': account.margin,
                'free_margin': account.margin_free,
                'margin_level': account.margin_level,
                'currency': account.currency,
                'profit': account.profit
            }
            
        except Exception as e:
            self.logger.error(f"Error getting account info: {str(e)}")
            return self._get_simulated_account()
    
    def _get_simulated_account(self) -> Dict:
        """Return simulated account info"""
        return {
            'balance': 100000.0,
            'equity': 100000.0,
            'margin': 0.0,
            'free_margin': 100000.0,
            'margin_level': 0.0,
            'currency': 'USD',
            'profit': 0.0
        }
    
    def get_symbol_info(self, symbol: str) -> Optional[Dict]:
        """Get symbol trading information"""
        if not MT5_AVAILABLE or not self.connected:
            return self._get_simulated_symbol_info(symbol)
        
        try:
            info = mt5.symbol_info(symbol)
            if info is None:
                return None
            
            return {
                'symbol': info.name,
                'bid': info.bid,
                'ask': info.ask,
                'spread': info.spread,
                'digits': info.digits,
                'point': info.point,
                'volume_min': info.volume_min,
                'volume_max': info.volume_max,
                'volume_step': info.volume_step,
                'trade_contract_size': info.trade_contract_size
            }
            
        except Exception as e:
            self.logger.error(f"Error getting symbol info: {str(e)}")
            return None
    
    def _get_simulated_symbol_info(self, symbol: str) -> Dict:
        """Return simulated symbol info"""
        return {
            'symbol': symbol,
            'bid': 2650.00,
            'ask': 2650.10,
            'spread': 10,
            'digits': 2,
            'point': 0.01,
            'volume_min': 0.01,
            'volume_max': 100.0,
            'volume_step': 0.01,
            'trade_contract_size': 100.0
        }
    
    def get_current_price(self, symbol: str) -> Optional[tuple]:
        """
        Get current bid/ask prices
        Returns: (bid, ask) tuple
        """
        if not MT5_AVAILABLE or not self.connected:
            return (2650.00, 2650.10)  # Simulated
        
        try:
            tick = mt5.symbol_info_tick(symbol)
            if tick is None:
                return None
            return (tick.bid, tick.ask)
            
        except Exception as e:
            self.logger.error(f"Error getting price: {str(e)}")
            return None
    
    def send_order(self, symbol: str, order_type: int, volume: float,
                   price: float = 0.0, sl: float = 0.0, tp: float = 0.0,
                   comment: str = "", magic: int = 0) -> Optional[Dict]:
        """
        Send order to MT5
        
        Returns:
            Order result dict or None if failed
        """
        if not MT5_AVAILABLE or not self.connected:
            self.logger.warning("Simulating order execution")
            return self._simulate_order(symbol, order_type, volume, price, sl, tp)
        
        try:
            request = {
                "action": mt5.TRADE_ACTION_DEAL,
                "symbol": symbol,
                "volume": volume,
                "type": order_type,
                "price": price,
                "sl": sl,
                "tp": tp,
                "magic": magic or self.execution_config.get('magic_number', 0),
                "comment": comment,
                "type_time": mt5.ORDER_TIME_GTC,
                "type_filling": mt5.ORDER_FILLING_IOC,
            }
            
            result = mt5.order_send(request)
            
            if result is None:
                self.logger.error("Order send failed: result is None")
                return None
            
            if result.retcode != mt5.TRADE_RETCODE_DONE:
                self.logger.error(f"Order failed: {result.comment}")
                return None
            
            return {
                'ticket': result.order,
                'volume': result.volume,
                'price': result.price,
                'bid': result.bid,
                'ask': result.ask,
                'comment': result.comment,
                'retcode': result.retcode
            }
            
        except Exception as e:
            self.logger.error(f"Error sending order: {str(e)}")
            return None
    
    def _simulate_order(self, symbol: str, order_type: int, volume: float,
                       price: float, sl: float, tp: float) -> Dict:
        """Simulate order execution"""
        import random
        return {
            'ticket': random.randint(100000, 999999),
            'volume': volume,
            'price': price if price > 0 else 2650.00,
            'bid': 2650.00,
            'ask': 2650.10,
            'comment': 'Simulated order',
            'retcode': 10009  # TRADE_RETCODE_DONE
        }
    
    def close_position(self, ticket: int) -> bool:
        """Close position by ticket"""
        if not MT5_AVAILABLE or not self.connected:
            self.logger.warning("Simulating position close")
            return True
        
        try:
            position = mt5.positions_get(ticket=ticket)
            if not position:
                self.logger.error(f"Position {ticket} not found")
                return False
            
            position = position[0]
            
            # Create close request
            request = {
                "action": mt5.TRADE_ACTION_DEAL,
                "symbol": position.symbol,
                "volume": position.volume,
                "type": mt5.ORDER_TYPE_SELL if position.type == mt5.ORDER_TYPE_BUY else mt5.ORDER_TYPE_BUY,
                "position": ticket,
                "magic": position.magic,
                "comment": "Close position",
                "type_time": mt5.ORDER_TIME_GTC,
                "type_filling": mt5.ORDER_FILLING_IOC,
            }
            
            result = mt5.order_send(request)
            
            if result.retcode != mt5.TRADE_RETCODE_DONE:
                self.logger.error(f"Position close failed: {result.comment}")
                return False
            
            return True
            
        except Exception as e:
            self.logger.error(f"Error closing position: {str(e)}")
            return False


if __name__ == "__main__":
    connector = MT5Connector()
    print(f"🔌 MT5 Connector initialized")
    print(f"   MT5 Available: {MT5_AVAILABLE}")
    
    if connector.connect():
        print("✅ Connected successfully")
        account = connector.get_account_info()
        print(f"📊 Account Balance: {account['balance']} {account['currency']}")
        
        # Test symbol info
        symbol_info = connector.get_symbol_info("XAUUSD")
        if symbol_info:
            print(f"💰 XAUUSD Bid: {symbol_info['bid']}, Ask: {symbol_info['ask']}")
        
        connector.disconnect()
