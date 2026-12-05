"""
COVID-19 Detection Model - CNN Architecture
This module defines both a custom CNN model and a transfer learning model using ResNet50
"""

import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import ResNet50
import numpy as np


class COVIDDetectionModel:
    """Build and manage COVID-19 detection models"""
    
    @staticmethod
    def build_custom_cnn(input_shape=(224, 224, 3), num_classes=3):
        """
        Build a custom Convolutional Neural Network
        
        Args:
            input_shape: Tuple of input dimensions (height, width, channels)
            num_classes: Number of output classes (3: COVID, Normal, Pneumonia)
            
        Returns:
            Compiled Keras model
        """
        model = models.Sequential([
            # Input and Normalization
            layers.Rescaling(1./255, input_shape=input_shape),
            
            # Block 1
            layers.Conv2D(32, kernel_size=3, activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.Conv2D(32, kernel_size=3, activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling2D(pool_size=2),
            layers.Dropout(0.25),
            
            # Block 2
            layers.Conv2D(64, kernel_size=3, activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.Conv2D(64, kernel_size=3, activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling2D(pool_size=2),
            layers.Dropout(0.25),
            
            # Block 3
            layers.Conv2D(128, kernel_size=3, activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.Conv2D(128, kernel_size=3, activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling2D(pool_size=2),
            layers.Dropout(0.25),
            
            # Block 4
            layers.Conv2D(256, kernel_size=3, activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.Conv2D(256, kernel_size=3, activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling2D(pool_size=2),
            layers.Dropout(0.25),
            
            # Flatten and Dense Layers
            layers.Flatten(),
            
            layers.Dense(256, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            
            layers.Dense(128, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            
            # Output layer with softmax for multi-class classification
            layers.Dense(num_classes, activation='softmax')
        ])
        
        return model
    
    @staticmethod
    def build_resnet50_transfer_learning(num_classes=3, freeze_base=True):
        """
        Build a transfer learning model using ResNet50
        
        Args:
            num_classes: Number of output classes
            freeze_base: Whether to freeze the base model weights
            
        Returns:
            Compiled Keras model
        """
        # Load pre-trained ResNet50 without classification head
        base_model = ResNet50(
            weights='imagenet',
            include_top=False,
            input_shape=(224, 224, 3)
        )
        
        # Freeze base model weights if specified
        if freeze_base:
            base_model.trainable = False
        
        # Build new model on top of ResNet50
        model = models.Sequential([
            layers.Rescaling(1./255),
            base_model,
            layers.GlobalAveragePooling2D(),
            layers.Dense(256, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            layers.Dense(128, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            layers.Dense(num_classes, activation='softmax')
        ])
        
        return model
    
    @staticmethod
    def compile_model(model, learning_rate=0.001):
        """
        Compile the model with Adam optimizer and categorical crossentropy loss
        
        Args:
            model: Keras model to compile
            learning_rate: Learning rate for the optimizer
            
        Returns:
            Compiled model
        """
        optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
        
        model.compile(
            optimizer=optimizer,
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        return model
    
    @staticmethod
    def print_model_summary(model):
        """Print detailed model architecture summary"""
        model.summary()
        return model.count_params()


if __name__ == "__main__":
    # Example usage
    print("Building Custom CNN Model...")
    custom_model = COVIDDetectionModel.build_custom_cnn()
    COVIDDetectionModel.compile_model(custom_model)
    print("\nCustom CNN Model Summary:")
    COVIDDetectionModel.print_model_summary(custom_model)
    
    print("\n" + "="*80)
    print("Building ResNet50 Transfer Learning Model...")
    resnet_model = COVIDDetectionModel.build_resnet50_transfer_learning()
    COVIDDetectionModel.compile_model(resnet_model)
    print("\nResNet50 Model Summary:")
    COVIDDetectionModel.print_model_summary(resnet_model)
