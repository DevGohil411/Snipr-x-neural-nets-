"""
Advanced Order Handler Module
Institutional-grade order execution with multi-broker support,
advanced order types, validation, logging, and async capabilities
"""

import json
import time
import asyncio
from enum import Enum
from typing import Optional, Dict, List
from datetime import datetime, time as dt_time
from pathlib import Path
import sys

# Add parent directory to path for imports
sys.path.append(str(Path(__file__).parent.parent))
from utils.logger import Logger


class OrderType(Enum):
    """Supported order types"""
    MARKET = "MARKET"
    LIMIT = "LIMIT"
    STOP = "STOP"
    STOP_LIMIT = "STOP_LIMIT"
    TRAILING_STOP = "TRAILING_STOP"


class OrderSide(Enum):
    """Order side"""
    BUY = "BUY"
    SELL = "SELL"


class OrderStatus(Enum):
    """Order status states"""
    PENDING = "PENDING"
    OPEN = "OPEN"
    FILLED = "FILLED"
    PARTIALLY_FILLED = "PARTIALLY_FILLED"
    CANCELLED = "CANCELLED"
    REJECTED = "REJECTED"
    EXPIRED = "EXPIRED"


class Order:
    """Order data structure"""
    
    def __init__(self, order_id: str, symbol: str, side: OrderSide, 
                 order_type: OrderType, quantity: float, **kwargs):
        self.order_id = order_id
        self.symbol = symbol
        self.side = side
        self.order_type = order_type
        self.quantity = quantity
        self.filled_quantity = 0.0
        self.status = OrderStatus.PENDING
        
        # Optional parameters
        self.price = kwargs.get('price', None)
        self.stop_price = kwargs.get('stop_price', None)
        self.take_profit = kwargs.get('take_profit', None)
        self.stop_loss = kwargs.get('stop_loss', None)
        self.trailing_distance = kwargs.get('trailing_distance', None)
        
        # Metadata
        self.created_at = datetime.now()
        self.filled_at = None
        self.average_fill_price = 0.0
        self.commission = 0.0
        self.slippage = 0.0
        
    def to_dict(self) -> dict:
        """Convert order to dictionary"""
        return {
            'order_id': self.order_id,
            'symbol': self.symbol,
            'side': self.side.value,
            'type': self.order_type.value,
            'quantity': self.quantity,
            'filled_quantity': self.filled_quantity,
            'status': self.status.value,
            'price': self.price,
            'stop_price': self.stop_price,
            'take_profit': self.take_profit,
            'stop_loss': self.stop_loss,
            'created_at': self.created_at.isoformat(),
            'filled_at': self.filled_at.isoformat() if self.filled_at else None,
            'average_fill_price': self.average_fill_price,
            'commission': self.commission,
            'slippage': self.slippage
        }


class OrderHandler:
    """
    Advanced order execution handler with institutional-grade features
    """
    
    def __init__(self, config_path: str = "config.json", broker: str = "paper"):
        """Initialize order handler with configuration"""
        with open(config_path, 'r') as f:
            self.config = json.load(f)
        
        self.broker = broker  # "mt5", "paper", "interactive_brokers", etc.
        self.logger = Logger("order_handler")
        
        # Trading parameters
        self.execution_config = self.config.get('execution', {})
        self.max_slippage = self.execution_config.get('slippage', 10)
        self.max_retries = 3
        self.retry_delay = 1.0  # seconds
        
        # Order tracking
        self.open_orders: Dict[str, Order] = {}
        self.order_history: List[Order] = []
        self.next_order_id = 1
        
        # Performance metrics
        self.total_orders = 0
        self.successful_orders = 0
        self.failed_orders = 0
        
        # Trading hours validation
        self.trading_hours = {
            'start': dt_time(0, 0),  # 00:00
            'end': dt_time(23, 59)   # 23:59 (24/7 for crypto/forex)
        }
        
        self.logger.info(f"OrderHandler initialized | Broker: {self.broker}")
    
    def _generate_order_id(self) -> str:
        """Generate unique order ID"""
        order_id = f"ORD_{self.broker.upper()}_{self.next_order_id:08d}"
        self.next_order_id += 1
        return order_id
    
    def _is_market_open(self) -> bool:
        """Check if market is open for trading"""
        current_time = datetime.now().time()
        return self.trading_hours['start'] <= current_time <= self.trading_hours['end']
    
    def validate_order(self, symbol: str, side: OrderSide, quantity: float, 
                      account_balance: float = 100000.0) -> tuple[bool, str]:
        """
        Validate order before execution
        Returns: (is_valid, error_message)
        """
        # Check market hours
        if not self._is_market_open():
            return False, "Market is closed"
        
        # Check symbol validity
        if not symbol or len(symbol) < 3:
            return False, f"Invalid symbol: {symbol}"
        
        # Check quantity
        if quantity <= 0:
            return False, f"Invalid quantity: {quantity}"
        
        # Check margin/balance (simplified)
        estimated_cost = quantity * 1000  # Placeholder calculation
        if estimated_cost > account_balance * 0.95:  # 95% max utilization
            return False, f"Insufficient margin: required {estimated_cost}, available {account_balance}"
        
        # Check max open positions
        max_positions = self.config.get('risk_management', {}).get('max_open_positions', 5)
        if len(self.open_orders) >= max_positions:
            return False, f"Max open positions reached: {max_positions}"
        
        return True, "Order validated successfully"
    
    def _execute_with_retry(self, func, *args, **kwargs):
        """Execute function with exponential backoff retry logic"""
        for attempt in range(self.max_retries):
            try:
                result = func(*args, **kwargs)
                return result
            except Exception as e:
                self.logger.warning(f"Execution attempt {attempt + 1} failed: {str(e)}")
                if attempt < self.max_retries - 1:
                    delay = self.retry_delay * (2 ** attempt)  # Exponential backoff
                    time.sleep(delay)
                else:
                    raise
    
    def open_trade(self, signal: dict, lot_size: float, 
                   order_type: OrderType = OrderType.MARKET,
                   account_balance: float = 100000.0) -> Optional[Order]:
        """
        Open a new trade based on signal
        
        Args:
            signal: Trading signal dict with keys: 'action', 'symbol', 'confidence', 'sl', 'tp'
            lot_size: Position size
            order_type: Type of order to place
            account_balance: Current account balance for validation
        
        Returns:
            Order object if successful, None otherwise
        """
        try:
            # Extract signal data
            symbol = signal.get('symbol', self.config['data']['symbol'])
            action = signal.get('action', 'BUY')
            side = OrderSide.BUY if action.upper() == 'BUY' else OrderSide.SELL
            
            # Validate order
            is_valid, error_msg = self.validate_order(symbol, side, lot_size, account_balance)
            if not is_valid:
                self.logger.error(f"Order validation failed: {error_msg}")
                self.failed_orders += 1
                return None
            
            # Create order
            order_id = self._generate_order_id()
            order = Order(
                order_id=order_id,
                symbol=symbol,
                side=side,
                order_type=order_type,
                quantity=lot_size,
                price=signal.get('price', None),
                stop_loss=signal.get('sl', None),
                take_profit=signal.get('tp', None)
            )
            
            # Execute based on broker type
            if self.broker == "paper":
                success = self._execute_paper_trade(order)
            elif self.broker == "mt5":
                success = self._execute_mt5_trade(order)
            else:
                raise ValueError(f"Unsupported broker: {self.broker}")
            
            if success:
                order.status = OrderStatus.FILLED
                order.filled_quantity = order.quantity
                order.filled_at = datetime.now()
                
                self.open_orders[order_id] = order
                self.total_orders += 1
                self.successful_orders += 1
                
                # Log trade
                self.logger.trade(
                    action=f"OPEN_{side.value}",
                    symbol=symbol,
                    details=order.to_dict()
                )
                
                self.logger.info(f"✅ Order opened successfully: {order_id}")
                return order
            else:
                self.failed_orders += 1
                return None
                
        except Exception as e:
            self.logger.error(f"❌ Failed to open trade: {str(e)}")
            self.failed_orders += 1
            return None
    
    def _execute_paper_trade(self, order: Order) -> bool:
        """Execute paper trade (simulated)"""
        # Simulate execution delay
        time.sleep(0.1)
        
        # Simulate slippage (±0.5 pips)
        import random
        slippage = random.uniform(-0.5, 0.5)
        order.slippage = slippage
        
        # Set average fill price
        if order.price:
            order.average_fill_price = order.price + slippage
        else:
            order.average_fill_price = 2650.0 + slippage  # Placeholder
        
        # Simulate commission
        order.commission = order.quantity * 0.0001  # 0.01% commission
        
        return True
    
    def _execute_mt5_trade(self, order: Order) -> bool:
        """Execute real MT5 trade"""
        # TODO: Implement actual MT5 API integration
        self.logger.warning("MT5 execution not yet implemented, using paper mode")
        return self._execute_paper_trade(order)
    
    def close_trade(self, order_id: str, reason: str = "manual") -> bool:
        """
        Close existing trade
        
        Args:
            order_id: Order ID to close
            reason: Reason for closing (manual, sl, tp, signal)
        
        Returns:
            True if closed successfully, False otherwise
        """
        try:
            if order_id not in self.open_orders:
                self.logger.error(f"Order {order_id} not found in open orders")
                return False
            
            order = self.open_orders[order_id]
            
            # Execute close based on broker
            if self.broker == "paper":
                success = self._close_paper_trade(order)
            elif self.broker == "mt5":
                success = self._close_mt5_trade(order)
            else:
                raise ValueError(f"Unsupported broker: {self.broker}")
            
            if success:
                # Move to history
                self.order_history.append(order)
                del self.open_orders[order_id]
                
                # Log closure
                self.logger.trade(
                    action=f"CLOSE_{order.side.value}",
                    symbol=order.symbol,
                    details={'order_id': order_id, 'reason': reason}
                )
                
                self.logger.info(f"✅ Order closed successfully: {order_id} | Reason: {reason}")
                return True
            else:
                return False
                
        except Exception as e:
            self.logger.error(f"❌ Failed to close trade {order_id}: {str(e)}")
            return False
    
    def _close_paper_trade(self, order: Order) -> bool:
        """Close paper trade (simulated)"""
        time.sleep(0.1)
        return True
    
    def _close_mt5_trade(self, order: Order) -> bool:
        """Close real MT5 trade"""
        # TODO: Implement actual MT5 API integration
        self.logger.warning("MT5 close not yet implemented, using paper mode")
        return self._close_paper_trade(order)
    
    def modify_order(self, order_id: str, **kwargs) -> bool:
        """
        Modify existing order (SL, TP, etc.)
        
        Args:
            order_id: Order to modify
            **kwargs: Parameters to modify (stop_loss, take_profit, etc.)
        
        Returns:
            True if modified successfully
        """
        try:
            if order_id not in self.open_orders:
                self.logger.error(f"Order {order_id} not found")
                return False
            
            order = self.open_orders[order_id]
            
            # Update parameters
            if 'stop_loss' in kwargs:
                order.stop_loss = kwargs['stop_loss']
            if 'take_profit' in kwargs:
                order.take_profit = kwargs['take_profit']
            if 'trailing_distance' in kwargs:
                order.trailing_distance = kwargs['trailing_distance']
            
            self.logger.info(f"✅ Order {order_id} modified successfully")
            return True
            
        except Exception as e:
            self.logger.error(f"❌ Failed to modify order {order_id}: {str(e)}")
            return False
    
    def get_open_positions(self) -> List[Order]:
        """Get all open positions"""
        return list(self.open_orders.values())
    
    def get_order_status(self, order_id: str) -> Optional[OrderStatus]:
        """Get status of specific order"""
        if order_id in self.open_orders:
            return self.open_orders[order_id].status
        
        # Check history
        for order in self.order_history:
            if order.order_id == order_id:
                return order.status
        
        return None
    
    def get_performance_metrics(self) -> dict:
        """Get handler performance metrics"""
        success_rate = (self.successful_orders / self.total_orders * 100) if self.total_orders > 0 else 0
        
        return {
            'total_orders': self.total_orders,
            'successful_orders': self.successful_orders,
            'failed_orders': self.failed_orders,
            'success_rate': f"{success_rate:.2f}%",
            'open_positions': len(self.open_orders),
            'closed_positions': len(self.order_history)
        }
    
    async def open_trade_async(self, signal: dict, lot_size: float) -> Optional[Order]:
        """
        Async version for high-frequency trading
        """
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self.open_trade, signal, lot_size)
    
    async def close_trade_async(self, order_id: str, reason: str = "manual") -> bool:
        """
        Async version for high-frequency trading
        """
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self.close_trade, order_id, reason)


if __name__ == "__main__":
    handler = OrderHandler(broker="paper")
    
    print("\n" + "="*60)
    print("🧪 Testing Advanced Order Handler")
    print("="*60 + "\n")
    
    # Test order opening
    test_signal = {
        'symbol': 'XAUUSD',
        'action': 'BUY',
        'confidence': 0.85,
        'price': 2650.50,
        'sl': 2645.00,
        'tp': 2660.00
    }
    
    order = handler.open_trade(test_signal, lot_size=0.1)
    
    if order:
        print(f"\n✅ Test order created: {order.order_id}")
        print(f"   Symbol: {order.symbol}")
        print(f"   Side: {order.side.value}")
        print(f"   Quantity: {order.quantity}")
        print(f"   Status: {order.status.value}")
        
        # Test order modification
        time.sleep(1)
        handler.modify_order(order.order_id, stop_loss=2648.00)
        
        # Test order closure
        time.sleep(1)
        handler.close_trade(order.order_id, reason="test_completed")
    
    # Example: Try to open an invalid order (should log an error)
    invalid_signal = {
        'symbol': '',  # Invalid symbol
        'action': 'BUY',
        'confidence': 0.9,
        'price': 2650.50,
        'sl': 2645.00,
        'tp': 2660.00
    }
    handler.open_trade(invalid_signal, lot_size=0.1)

    # Example: Try to close a non-existent order (should log an error)
    handler.close_trade("ORD_PAPER_99999999", reason="not_found")

    # Print metrics
    print("\n📊 Performance Metrics:")
    metrics = handler.get_performance_metrics()
    for key, value in metrics.items():
        print(f"   {key}: {value}")
    
    print("\n✅ Order Handler test complete!")
