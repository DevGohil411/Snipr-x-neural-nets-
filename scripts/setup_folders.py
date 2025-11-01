"""
Folder Structure Setup Script
Creates all required directories for the trading system
"""

from pathlib import Path


def create_folder_structure():
    """Create complete folder structure for the project"""
    
    base_path = Path(__file__).parent.parent
    
    folders = [
        # Data folders
        "data/raw",
        "data/processed",
        "data/features",
        
        # Model folders
        "models/saved_models",
        "models/checkpoints",
        "models/backtests",
        
        # Logs folders
        "logs/training",
        "logs/live_trades",
        "logs/errors",
        "logs/audit",
        
        # Reports folders
        "reports/metrics",
        "reports/visualizations",
        "reports/backtest_results",
        
        # Scripts folder (already exists)
        "scripts",
        
        # Notebooks folder
        "notebooks"
    ]
    
    print("🔧 Creating folder structure...")
    print("=" * 60)
    
    for folder in folders:
        folder_path = base_path / folder
        folder_path.mkdir(parents=True, exist_ok=True)
        print(f"✅ Created: {folder}")
    
    print("=" * 60)
    print("✅ Folder structure created successfully!")


if __name__ == "__main__":
    create_folder_structure()
