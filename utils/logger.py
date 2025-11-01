"""
Advanced Logging System
Centralized logging for training, execution, errors, and audit trails
"""

import logging
import os
from pathlib import Path
from datetime import datetime
from typing import Optional


class Logger:
    """
    Professional logging system with multiple handlers and severity levels
    """
    
    def __init__(self, log_name: str = "main", level: int = logging.INFO):
        """Initialize logger with file and console handlers"""
        # Create logs directory structure
        self.log_dir = Path("logs")
        self.log_dir.mkdir(exist_ok=True)
        
        (self.log_dir / "training").mkdir(exist_ok=True)
        (self.log_dir / "live_trades").mkdir(exist_ok=True)
        (self.log_dir / "errors").mkdir(exist_ok=True)
        (self.log_dir / "audit").mkdir(exist_ok=True)
        
        # Create logger
        self.logger = logging.getLogger(log_name)
        self.logger.setLevel(level)
        
        # Prevent duplicate handlers
        if self.logger.handlers:
            self.logger.handlers.clear()
        
        # File handler
        log_file = self.log_dir / f"{log_name}_{datetime.now().strftime('%Y%m%d')}.log"
        file_handler = logging.FileHandler(log_file, mode="a", encoding='utf-8')
        file_handler.setLevel(level)
        
        # Console handler
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO)
        
        # Formatter
        formatter = logging.Formatter(
            '%(asctime)s | %(levelname)-8s | %(name)s | %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        file_handler.setFormatter(formatter)
        console_handler.setFormatter(formatter)
        
        self.logger.addHandler(file_handler)
        self.logger.addHandler(console_handler)
    
    def info(self, msg: str):
        """Log info message"""
        self.logger.info(msg)
    
    def error(self, msg: str):
        """Log error message"""
        self.logger.error(msg)
    
    def warning(self, msg: str):
        """Log warning message"""
        self.logger.warning(msg)
    
    def debug(self, msg: str):
        """Log debug message"""
        self.logger.debug(msg)
    
    def critical(self, msg: str):
        """Log critical message"""
        self.logger.critical(msg)
    
    def trade(self, action: str, symbol: str, details: dict):
        """Log trade execution with structured format"""
        trade_log = self.log_dir / "live_trades" / f"trades_{datetime.now().strftime('%Y%m%d')}.log"
        
        with open(trade_log, 'a', encoding='utf-8') as f:
            timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S.%f')
            log_entry = f"{timestamp} | {action} | {symbol} | {details}\n"
            f.write(log_entry)
        
        self.info(f"TRADE: {action} {symbol} - {details}")
    
    def audit(self, event: str, user: str, details: dict):
        """Log audit events for compliance"""
        audit_log = self.log_dir / "audit" / f"audit_{datetime.now().strftime('%Y%m%d')}.log"
        
        with open(audit_log, 'a', encoding='utf-8') as f:
            timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S.%f')
            log_entry = f"{timestamp} | {event} | {user} | {details}\n"
            f.write(log_entry)


# Global logger instance
system_logger = Logger("system")
trade_logger = Logger("trades")
error_logger = Logger("errors", level=logging.ERROR)


if __name__ == "__main__":
    logger = Logger("test")
    logger.info("Logger system initialized successfully")
    logger.trade("BUY", "XAUUSD", {"lot": 0.1, "price": 2650.50})
