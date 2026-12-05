"""
COVID-19 Detection Model Training Script
Handles data loading, augmentation, model training, evaluation, and visualization
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import confusion_matrix, classification_report, precision_score, recall_score, f1_score
import seaborn as sns
from model import COVIDDetectionModel


class ModelTrainer:
    """Handle training, evaluation, and visualization of the COVID detection model"""
    
    def __init__(self, model_type='custom', use_transfer_learning=False):
        """
        Initialize the trainer
        
        Args:
            model_type: Type of model ('custom' or 'resnet50')
            use_transfer_learning: Whether to use transfer learning
        """
        self.model_type = model_type
        self.use_transfer_learning = use_transfer_learning
        self.history = None
        self.model = None
        self.class_names = ['COVID', 'NORMAL', 'PNEUMONIA']
        
    def build_model(self):
        """Build and compile the model"""
        if self.use_transfer_learning:
            print("Building ResNet50 Transfer Learning Model...")
            self.model = COVIDDetectionModel.build_resnet50_transfer_learning()
        else:
            print("Building Custom CNN Model...")
            self.model = COVIDDetectionModel.build_custom_cnn()
        
        self.model = COVIDDetectionModel.compile_model(self.model)
        print("Model compiled successfully!")
        return self.model
    
    def create_data_generators(self, validation_split=0.2):
        """
        Create ImageDataGenerator with augmentation for training
        
        Args:
            validation_split: Fraction of data to use for validation
            
        Returns:
            Tuple of (train_generator, validation_generator)
        """
        # Training data augmentation
        train_datagen = ImageDataGenerator(
            rescale=1./255,
            rotation_range=20,
            width_shift_range=0.2,
            height_shift_range=0.2,
            shear_range=0.2,
            zoom_range=0.2,
            horizontal_flip=True,
            vertical_flip=False,
            fill_mode='nearest',
            validation_split=validation_split
        )
        
        # Validation data (no augmentation, only rescaling)
        val_datagen = ImageDataGenerator(rescale=1./255)
        
        return train_datagen, val_datagen
    
    def load_data(self, dataset_path='dataset', img_size=(224, 224), batch_size=32, 
                  validation_split=0.2):
        """
        Load training and validation data from directory structure
        
        Args:
            dataset_path: Path to dataset root folder
            img_size: Target image size (height, width)
            batch_size: Batch size for data generators
            validation_split: Fraction of data for validation
            
        Returns:
            Tuple of (train_generator, validation_generator)
        """
        if not os.path.exists(dataset_path):
            raise FileNotFoundError(f"Dataset path '{dataset_path}' not found. "
                                  f"Please ensure dataset structure exists with "
                                  f"'COVID', 'NORMAL', and 'PNEUMONIA' folders.")
        
        train_datagen, val_datagen = self.create_data_generators(validation_split)
        
        # Load training data with augmentation (including validation split)
        train_generator = train_datagen.flow_from_directory(
            dataset_path,
            target_size=img_size,
            batch_size=batch_size,
            class_mode='sparse',
            subset='training'
        )
        
        # Load validation data
        validation_generator = val_datagen.flow_from_directory(
            dataset_path,
            target_size=img_size,
            batch_size=batch_size,
            class_mode='sparse',
            subset='validation'
        )
        
        print(f"Training samples: {train_generator.samples}")
        print(f"Validation samples: {validation_generator.samples}")
        print(f"Classes: {list(train_generator.class_indices.values())}")
        
        return train_generator, validation_generator
    
    def train(self, train_generator, validation_generator, epochs=50, callbacks_list=None):
        """
        Train the model
        
        Args:
            train_generator: Training data generator
            validation_generator: Validation data generator
            epochs: Number of training epochs
            callbacks_list: List of Keras callbacks
            
        Returns:
            Training history
        """
        if self.model is None:
            raise ValueError("Model not built. Call build_model() first.")
        
        if callbacks_list is None:
            callbacks_list = self.create_callbacks()
        
        print(f"\nStarting training for {epochs} epochs...")
        
        self.history = self.model.fit(
            train_generator,
            validation_data=validation_generator,
            epochs=epochs,
            callbacks=callbacks_list,
            verbose=1
        )
        
        print("Training completed!")
        return self.history
    
    def create_callbacks(self):
        """Create training callbacks"""
        callbacks = [
            tf.keras.callbacks.EarlyStopping(
                monitor='val_loss',
                patience=10,
                restore_best_weights=True,
                verbose=1
            ),
            tf.keras.callbacks.ModelCheckpoint(
                'covid_model_best.h5',
                monitor='val_accuracy',
                save_best_only=True,
                verbose=1
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=5,
                min_lr=1e-7,
                verbose=1
            )
        ]
        return callbacks
    
    def evaluate(self, validation_generator):
        """
        Evaluate model on validation data and print metrics
        
        Args:
            validation_generator: Validation data generator
            
        Returns:
            Dictionary containing evaluation metrics
        """
        if self.model is None:
            raise ValueError("Model not trained. Call train() first.")
        
        print("\nEvaluating model on validation data...")
        
        # Get loss and accuracy
        val_loss, val_accuracy = self.model.evaluate(validation_generator, verbose=0)
        
        print(f"Validation Loss: {val_loss:.4f}")
        print(f"Validation Accuracy: {val_accuracy:.4f}")
        
        # Get predictions for detailed metrics
        y_true = validation_generator.classes
        y_pred = np.argmax(self.model.predict(validation_generator), axis=1)
        
        # Calculate metrics
        precision = precision_score(y_true, y_pred, average='weighted', zero_division=0)
        recall = recall_score(y_true, y_pred, average='weighted', zero_division=0)
        f1 = f1_score(y_true, y_pred, average='weighted', zero_division=0)
        
        print(f"\nDetailed Metrics:")
        print(f"Precision: {precision:.4f}")
        print(f"Recall: {recall:.4f}")
        print(f"F1-Score: {f1:.4f}")
        
        # Classification report
        print("\nClassification Report:")
        print(classification_report(y_true, y_pred, target_names=self.class_names, zero_division=0))
        
        metrics = {
            'val_loss': val_loss,
            'val_accuracy': val_accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'y_true': y_true,
            'y_pred': y_pred
        }
        
        return metrics
    
    def plot_training_history(self, save_path='training_history.png'):
        """
        Plot training and validation accuracy/loss curves
        
        Args:
            save_path: Path to save the plot
        """
        if self.history is None:
            raise ValueError("No training history available. Train the model first.")
        
        fig, axes = plt.subplots(1, 2, figsize=(15, 5))
        
        # Accuracy plot
        axes[0].plot(self.history.history['accuracy'], label='Training Accuracy')
        axes[0].plot(self.history.history['val_accuracy'], label='Validation Accuracy')
        axes[0].set_title('Model Accuracy', fontsize=14, fontweight='bold')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Accuracy')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # Loss plot
        axes[1].plot(self.history.history['loss'], label='Training Loss')
        axes[1].plot(self.history.history['val_loss'], label='Validation Loss')
        axes[1].set_title('Model Loss', fontsize=14, fontweight='bold')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Loss')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Training history plot saved to '{save_path}'")
        plt.close()
    
    def plot_confusion_matrix(self, y_true, y_pred, save_path='confusion_matrix.png'):
        """
        Plot confusion matrix
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            save_path: Path to save the plot
        """
        cm = confusion_matrix(y_true, y_pred)
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=self.class_names, 
                   yticklabels=self.class_names,
                   cbar_kws={'label': 'Count'})
        plt.title('Confusion Matrix', fontsize=14, fontweight='bold')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Confusion matrix saved to '{save_path}'")
        plt.close()
    
    def save_model(self, filepath='covid_detection_model.h5'):
        """Save trained model to file"""
        if self.model is None:
            raise ValueError("No trained model to save.")
        
        self.model.save(filepath)
        print(f"Model saved successfully to '{filepath}'")
    
    def summary(self):
        """Print model architecture summary"""
        if self.model is None:
            raise ValueError("Model not built yet.")
        self.model.summary()


def main():
    """Main training pipeline"""
    print("="*80)
    print("COVID-19 Detection Model Training Pipeline")
    print("="*80)
    
    # Configuration
    DATASET_PATH = 'dataset'
    IMG_SIZE = (224, 224)
    BATCH_SIZE = 32
    EPOCHS = 50
    VALIDATION_SPLIT = 0.2
    USE_TRANSFER_LEARNING = False  # Set to True for ResNet50 transfer learning
    
    # Initialize trainer
    trainer = ModelTrainer(use_transfer_learning=USE_TRANSFER_LEARNING)
    
    # Build model
    trainer.build_model()
    trainer.summary()
    
    # Load data
    print("\nLoading data...")
    train_gen, val_gen = trainer.load_data(
        dataset_path=DATASET_PATH,
        img_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        validation_split=VALIDATION_SPLIT
    )
    
    # Train model
    trainer.train(train_gen, val_gen, epochs=EPOCHS)
    
    # Evaluate model
    metrics = trainer.evaluate(val_gen)
    
    # Visualize results
    print("\nGenerating visualizations...")
    trainer.plot_training_history()
    trainer.plot_confusion_matrix(metrics['y_true'], metrics['y_pred'])
    
    # Save model
    trainer.save_model()
    
    print("\n" + "="*80)
    print("Training pipeline completed successfully!")
    print("="*80)


if __name__ == "__main__":
    main()
