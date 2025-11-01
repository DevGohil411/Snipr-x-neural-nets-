"""
Neural Network Core Module
Defines the LSTM + Attention architecture for trading signal prediction
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import json
from typing import Tuple


class NeuralTradingModel:
    """
    LSTM-based neural network with attention mechanism for trading signals
    """
    
    def __init__(self, config_path: str = "config.json"):
        """Initialize model with configuration"""
        with open(config_path, 'r') as f:
            self.config = json.load(f)
        
        self.model_config = self.config['model']
        self.input_shape = tuple(self.model_config['input_shape'])
        self.model = None
    
    def build_model(self) -> keras.Model:
        """
        Build LSTM + Attention + Dense model
        Architecture: Input → LSTM → Attention → Dense Layers → Softmax Output
        """
        inputs = layers.Input(shape=self.input_shape, name='input_layer')
        
        # LSTM Layer with return sequences for attention
        lstm_out = layers.LSTM(
            self.model_config['hidden_layers'][0],
            return_sequences=True,
            name='lstm_layer'
        )(inputs)
        
        # Self-Attention Mechanism
        attention = layers.MultiHeadAttention(
            num_heads=4,
            key_dim=32,
            name='attention_layer'
        )(lstm_out, lstm_out)
        
        # Global Average Pooling
        pooled = layers.GlobalAveragePooling1D(name='pooling_layer')(attention)
        
        # Dense Layers
        x = layers.Dense(
            self.model_config['hidden_layers'][1],
            activation=self.model_config['activation'],
            name='dense_1'
        )(pooled)
        x = layers.Dropout(self.model_config['dropout'], name='dropout_1')(x)
        
        x = layers.Dense(
            self.model_config['hidden_layers'][2],
            activation=self.model_config['activation'],
            name='dense_2'
        )(x)
        x = layers.Dropout(self.model_config['dropout'], name='dropout_2')(x)
        
        # Output Layer (BUY, SELL, HOLD)
        outputs = layers.Dense(
            self.model_config['output_classes'],
            activation='softmax',
            name='output_layer'
        )(x)
        
        # Create model
        model = keras.Model(inputs=inputs, outputs=outputs, name='Neural_Trading_Model')
        
        # Compile model
        optimizer = keras.optimizers.AdamW(learning_rate=self.model_config['learning_rate'])
        model.compile(
            optimizer=optimizer,
            loss=self.model_config['loss'],
            metrics=['accuracy', 'AUC']
        )
        
        self.model = model
        print("✅ Neural model built successfully")
        model.summary()
        
        return model
    
    def get_model(self) -> keras.Model:
        """Get the model instance"""
        if self.model is None:
            self.build_model()
        return self.model


if __name__ == "__main__":
    model_builder = NeuralTradingModel()
    model = model_builder.build_model()
    print("🧠 Neural Core initialized")
