"""
COVID-19 Detection Prediction Script
Load trained model and make predictions on new chest X-ray images
"""

import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing import image
import os
import cv2


class COVIDPredictor:
    """Load model and make predictions on X-ray images"""
    
    def __init__(self, model_path='covid_detection_model.h5'):
        """
        Initialize predictor with trained model
        
        Args:
            model_path: Path to saved model file
        """
        self.model_path = model_path
        self.model = None
        self.class_names = ['COVID', 'NORMAL', 'PNEUMONIA']
        self.img_size = (224, 224)
        
        self.load_model()
    
    def load_model(self):
        """Load trained model from file"""
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"Model file not found at '{self.model_path}'. "
                                  f"Please train the model first using train.py")
        
        print(f"Loading model from '{self.model_path}'...")
        self.model = tf.keras.models.load_model(self.model_path)
        print("Model loaded successfully!")
    
    def preprocess_image(self, image_path):
        """
        Load and preprocess image for prediction
        
        Args:
            image_path: Path to X-ray image file
            
        Returns:
            Preprocessed image array ready for prediction
        """
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image file not found at '{image_path}'")
        
        # Load image with OpenCV
        img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        
        if img is None:
            raise ValueError(f"Could not read image from '{image_path}'")
        
        # Resize to model input size
        img = cv2.resize(img, self.img_size)
        
        # Convert grayscale to RGB (if needed)
        if len(img.shape) == 2:  # Grayscale
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        
        # Normalize pixel values
        img = img.astype('float32') / 255.0
        
        # Add batch dimension
        img = np.expand_dims(img, axis=0)
        
        return img
    
    def predict(self, image_path, return_probabilities=True):
        """
        Make prediction on X-ray image
        
        Args:
            image_path: Path to X-ray image
            return_probabilities: Whether to return probabilities for all classes
            
        Returns:
            Dictionary with prediction results
        """
        if self.model is None:
            raise ValueError("Model not loaded. Call load_model() first.")
        
        # Preprocess image
        processed_img = self.preprocess_image(image_path)
        
        # Make prediction
        predictions = self.model.predict(processed_img, verbose=0)
        predicted_class_idx = np.argmax(predictions[0])
        predicted_class = self.class_names[predicted_class_idx]
        confidence = predictions[0][predicted_class_idx]
        
        result = {
            'predicted_class': predicted_class,
            'confidence': float(confidence),
            'image_path': image_path
        }
        
        if return_probabilities:
            probabilities = {}
            for idx, class_name in enumerate(self.class_names):
                probabilities[class_name] = float(predictions[0][idx])
            result['probabilities'] = probabilities
        
        return result
    
    def predict_batch(self, image_paths, return_probabilities=True):
        """
        Make predictions on multiple images
        
        Args:
            image_paths: List of image paths
            return_probabilities: Whether to return probabilities for all classes
            
        Returns:
            List of prediction results
        """
        results = []
        for image_path in image_paths:
            try:
                result = self.predict(image_path, return_probabilities)
                results.append(result)
            except Exception as e:
                results.append({
                    'image_path': image_path,
                    'error': str(e)
                })
        
        return results
    
    def print_prediction(self, result):
        """
        Pretty print prediction result
        
        Args:
            result: Prediction result dictionary
        """
        print("\n" + "="*60)
        print(f"Image: {result['image_path']}")
        print(f"Predicted Class: {result['predicted_class']}")
        print(f"Confidence: {result['confidence']:.4f} ({result['confidence']*100:.2f}%)")
        
        if 'probabilities' in result:
            print("\nClass Probabilities:")
            for class_name, prob in result['probabilities'].items():
                bar_length = int(prob * 30)
                bar = "█" * bar_length + "░" * (30 - bar_length)
                print(f"  {class_name:12} | {bar} | {prob:.4f}")
        print("="*60 + "\n")


def main():
    """Example usage of predictor"""
    
    # Initialize predictor
    predictor = COVIDPredictor(model_path='covid_detection_model.h5')
    
    # Example 1: Predict on single image
    test_image = 'test_image.jpg'  # Replace with actual image path
    
    if os.path.exists(test_image):
        print("Making prediction on single image...")
        result = predictor.predict(test_image, return_probabilities=True)
        predictor.print_prediction(result)
    else:
        print(f"Test image '{test_image}' not found.")
        print("Please provide a valid X-ray image path.")
    
    # Example 2: Predict on multiple images from a directory
    test_dir = 'test_images'  # Directory containing test images
    
    if os.path.exists(test_dir):
        print(f"Making predictions on images in '{test_dir}'...")
        image_files = [f for f in os.listdir(test_dir) 
                      if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        
        if image_files:
            image_paths = [os.path.join(test_dir, f) for f in image_files]
            results = predictor.predict_batch(image_paths, return_probabilities=True)
            
            for result in results:
                if 'error' not in result:
                    predictor.print_prediction(result)
                else:
                    print(f"Error predicting {result['image_path']}: {result['error']}")


def predict_image(image_path, model_path='covid_detection_model.h5'):
    """
    Convenience function for single image prediction
    
    Args:
        image_path: Path to X-ray image
        model_path: Path to trained model
        
    Returns:
        Prediction result dictionary
    """
    predictor = COVIDPredictor(model_path=model_path)
    return predictor.predict(image_path, return_probabilities=True)


if __name__ == "__main__":
    main()
