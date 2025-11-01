# 🧠 Neural-Net Advanced Trading Bot (Snipr-X Next-Gen)

## 📌 Overview
An adaptive AI trading engine that learns market behavior dynamically using neural networks instead of fixed logic rules. Integrates advanced risk management from Snipr-X with a learnable AI decision layer.

## 🎯 Project Goal
Build a self-learning trading system that:
- Analyzes price, volume, indicators, and market events
- Generates high-probability trading signals using LSTM + Attention networks and TCNs
- Manages risk professionally with Snipr-X risk control
- Adapts to changing market conditions through continuous learning

## 📁 Project Structure

---

## 🧪 How to Test Each Module

### 1. **Folder Structure**
```bash
python scripts/setup_folders.py
```
Check that all folders in `data/`, `logs/`, `models/`, etc. are created.

---

### 2. **Order Handler**
```bash
python execution/order_handler.py
```
- Opens, modifies, and closes test orders (see console and `logs/order_handler_YYYYMMDD.log`).
- Also tests invalid order and non-existent order handling.

---

### 3. **MT5 Connector**
```bash
python execution/mt5_connector.py
```
- Tests connection (real or simulated), account info, and symbol info.
- Output in console and `logs/mt5_connector_YYYYMMDD.log`.

---

### 4. **Feature Engineering**
```bash
python utils/feature_engineer.py
```
- Loads and processes sample data.
- Prints feature columns and saves features to `data/features/`.

---

### 5. **Advanced Features**
```bash
python utils/advanced_features.py
```
- Runs all quant-level feature engineering on synthetic data.
- Prints sample features and shape.

---

### 6. **Logger**
```bash
python utils/logger.py
```
- Logs test messages and a sample trade.
- Check `logs/` for output.

---

### 7. **System Identity**
```bash
python utils/system_identity.py
```
- Prints system banner and session ID.

---

### 8. **Main Orchestrator**
```bash
python main.py
```
- Runs full system test: order handler, MT5 connector, logging, and prints next steps.
- Check `logs/main_YYYYMMDD.log` for details.

---

### 9. **Risk Management**
```bash
python risk_management/advanced_risk.py
```
- Prints available risk tools and runs basic checks.

---

### 10. **Model Core**
```bash
python models/neural_core.py
```
- Builds and prints summary of the LSTM+Attention model.

---

### 11. **Trainer & Predictor**
- These are stubs; implement and test after model/data pipeline is ready.

---

## 📋 **Where to Check Results**
- **Console output**: For immediate feedback.
- **logs/**: For detailed logs of each module.
- **data/features/**: For feature-engineered CSVs.
- **models/saved_models/**: For saved models after training.

---

## 🛠️ **Tip**
Always check the corresponding log file in `logs/` for errors or detailed info after running a module.

---

**For live MT5 data, ensure MetaTrader 5 terminal is running and credentials are set in your connector.**
