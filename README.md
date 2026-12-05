# 🫁 COVID-19 Detection from Chest X-ray Images

**A Complete Deep Learning Application for COVID-19 Detection using Convolutional Neural Networks**

---

## 📋 Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Project Structure](#project-structure)
- [Requirements](#requirements)
- [Installation](#installation)
- [Dataset Preparation](#dataset-preparation)
- [Training the Model](#training-the-model)
- [Making Predictions](#making-predictions)
- [Web Application](#web-application)
- [Results and Evaluation](#results-and-evaluation)
- [Bonus Features](#bonus-features)
- [Troubleshooting](#troubleshooting)
- [Disclaimer](#disclaimer)

---

## 🎯 Overview

This project implements a complete supervised machine learning pipeline for detecting COVID-19 from chest X-ray images using deep learning. The application includes:

- **Custom CNN Architecture**: A fully customizable Convolutional Neural Network
- **Transfer Learning Option**: Pre-trained ResNet50 for improved accuracy
- **Data Augmentation**: Robust data preprocessing and augmentation techniques
- **Model Evaluation**: Comprehensive metrics including accuracy, precision, recall, F1-score, and confusion matrix
- **Web Interface**: Interactive Streamlit application for easy prediction
- **Full Pipeline**: Training, evaluation, prediction, and visualization modules

The model classifies chest X-ray images into three categories:
- **COVID-19**: COVID-19 positive cases
- **NORMAL**: Healthy lungs
- **PNEUMONIA**: Viral pneumonia cases

---

## ✨ Features

### Model Architecture
- ✅ Customizable CNN with multiple convolutional blocks
- ✅ Batch normalization for stable training
- ✅ Dropout layers for regularization
- ✅ Transfer learning option using ResNet50
- ✅ Softmax output for multi-class classification

### Training Pipeline
- ✅ Automatic dataset loading from directory structure
- ✅ **Data Augmentation**:
  - Random rotation (±20°)
  - Width/height shifts (±20%)
  - Shear transformation
  - Zoom (±20%)
  - Horizontal flipping
- ✅ Train/validation split (80/20 by default)
- ✅ Early stopping to prevent overfitting
- ✅ Learning rate scheduling (ReduceLROnPlateau)
- ✅ Model checkpointing (saves best model)

### Evaluation Metrics
- ✅ Accuracy and Loss curves
- ✅ Confusion Matrix visualization
- ✅ Precision, Recall, F1-Score
- ✅ Classification report per class
- ✅ Detailed probability distributions

### User Interface
- ✅ Interactive Streamlit web application
- ✅ Image upload and display
- ✅ Real-time predictions
- ✅ Probability visualization with bar charts
- ✅ Confidence threshold control
- ✅ Detailed metrics and reports

---

## 📁 Project Structure

```
covid-detection/
│
├── dataset/                          # Dataset directory (create folders below)
│   ├── COVID/                        # COVID-19 X-ray images
│   ├── NORMAL/                       # Normal X-ray images
│   └── PNEUMONIA/                    # Pneumonia X-ray images
│
├── model.py                          # Model architecture definitions
├── train.py                          # Training pipeline and evaluation
├── predict.py                        # Prediction script for new images
├── app.py                            # Streamlit web application
│
├── requirements.txt                  # Python dependencies
├── README.md                         # Project documentation (this file)
│
├── covid_detection_model.h5          # Saved trained model (generated)
├── covid_model_best.h5               # Best model checkpoint (generated)
├── training_history.png              # Training curves (generated)
└── confusion_matrix.png              # Confusion matrix plot (generated)
```

---

## 📦 Requirements

### System Requirements
- **Python**: 3.8 or higher
- **RAM**: 8GB minimum (16GB recommended for training)
- **GPU**: Optional (NVIDIA GPU with CUDA for faster training)

### Python Dependencies
See `requirements.txt` for complete list:
- TensorFlow/Keras 2.13.0+
- NumPy
- OpenCV
- Matplotlib & Seaborn (visualization)
- scikit-learn (metrics)
- Streamlit (web app)
- Plotly (interactive charts)

---

## 💾 Installation

### Step 1: Clone or Download the Project
```bash
# Navigate to your desired directory
cd path/to/your/directory

# Clone or create the project folder
mkdir covid-detection
cd covid-detection
```

### Step 2: Create Virtual Environment
```bash
# On Windows
python -m venv venv
venv\Scripts\activate

# On macOS/Linux
python3 -m venv venv
source venv/bin/activate
```

### Step 3: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 4: Verify Installation
```bash
# Test TensorFlow installation
python -c "import tensorflow as tf; print(tf.__version__)"

# Test Streamlit installation
streamlit --version
```

---

## 📊 Dataset Preparation

### Directory Structure
Create the following directory structure for your dataset:

```
dataset/
├── COVID/
│   ├── covid_1.jpg
│   ├── covid_2.jpg
│   └── ... (COVID-19 X-ray images)
│
├── NORMAL/
│   ├── normal_1.jpg
│   ├── normal_2.jpg
│   └── ... (Normal X-ray images)
│
└── PNEUMONIA/
    ├── pneumonia_1.jpg
    ├── pneumonia_2.jpg
    └── ... (Pneumonia X-ray images)
```

### Dataset Sources
You can obtain chest X-ray datasets from:
- **COVID-19 X-ray Dataset Initiative**: https://github.com/ieee8023/covid-chestxray-dataset
- **Kaggle COVID-19 Radiography Database**: https://www.kaggle.com/datasets/tawsifurrahman/covid19-radiography-database
- **ChexPert**: https://stanfordmlgroup.github.io/competitions/chexpert/
- **NIH Chest X-ray Dataset**: https://www.nih.gov/news-events/news-releases/nih-clinical-center-provides-one-largest-chest-x-ray-datasets-scientific-community

### Recommended Dataset Size
- **Minimum**: 100 images per class
- **Optimal**: 500+ images per class
- **Total**: 1500+ images combined

---

## 🚀 Training the Model

### Option 1: Train Custom CNN (Recommended for Quick Start)

```bash
python train.py
```

This will:
1. Build a custom CNN architecture
2. Load and preprocess the dataset
3. Apply data augmentation
4. Train for 50 epochs with early stopping
5. Evaluate on validation data
6. Generate visualizations
7. Save the trained model

### Option 2: Train with Transfer Learning (ResNet50)

Edit `train.py`:
```python
USE_TRANSFER_LEARNING = True  # Change to True
```

Then run:
```bash
python train.py
```

### Customizing Training Parameters

Edit the `main()` function in `train.py`:

```python
DATASET_PATH = 'dataset'          # Path to dataset
IMG_SIZE = (224, 224)             # Image size
BATCH_SIZE = 32                   # Batch size
EPOCHS = 50                       # Number of epochs
VALIDATION_SPLIT = 0.2            # Validation split ratio
USE_TRANSFER_LEARNING = False     # Use ResNet50
```

### Training Output

After training completes, you'll see:
- **Model file**: `covid_detection_model.h5`
- **Best checkpoint**: `covid_model_best.h5`
- **Training curves**: `training_history.png`
- **Confusion matrix**: `confusion_matrix.png`
- **Console metrics**: Accuracy, Loss, Precision, Recall, F1-Score

Example output:
```
Validation Loss: 0.4521
Validation Accuracy: 0.8752

Detailed Metrics:
Precision: 0.8654
Recall: 0.8752
F1-Score: 0.8702

Classification Report:
              precision    recall  f1-score   support
       COVID       0.92      0.85      0.88       150
      NORMAL       0.78      0.95      0.86       140
   PNEUMONIA       0.89      0.82      0.85       110
```

---

## 🔮 Making Predictions

### Method 1: Using Predict Script

Create a test image directory:
```bash
mkdir test_images
# Place your test X-ray images here
```

Run predictions:
```bash
python predict.py
```

### Method 2: Batch Prediction

Modify `predict.py` to use batch prediction:

```python
from predict import COVIDPredictor

predictor = COVIDPredictor(model_path='covid_detection_model.h5')

# Single image prediction
result = predictor.predict('path/to/image.jpg')
predictor.print_prediction(result)

# Batch prediction
image_paths = ['image1.jpg', 'image2.jpg', 'image3.jpg']
results = predictor.predict_batch(image_paths)

for result in results:
    predictor.print_prediction(result)
```

### Output Format

```
============================================================
Image: path/to/image.jpg
Predicted Class: COVID
Confidence: 0.8234 (82.34%)

Class Probabilities:
  COVID        | ██████████████████████████░░░░ | 0.8234
  NORMAL       | █████░░░░░░░░░░░░░░░░░░░░░░░░░░ | 0.1002
  PNEUMONIA    | ███░░░░░░░░░░░░░░░░░░░░░░░░░░░░ | 0.0764
============================================================
```

### Using Predictions in Python

```python
from predict import predict_image

result = predict_image('chest_xray.jpg', model_path='covid_detection_model.h5')

print(f"Predicted: {result['predicted_class']}")
print(f"Confidence: {result['confidence']:.4f}")
print(f"Probabilities: {result['probabilities']}")
```

---

## 🌐 Web Application

### Launch Streamlit App

```bash
streamlit run app.py
```

The application will open in your default browser at: `http://localhost:8501`

### Features

1. **Upload Image**: Drag-and-drop or click to upload chest X-ray images
2. **View Results**: See predictions with confidence percentages
3. **Probability Chart**: Interactive bar chart showing all class probabilities
4. **Detailed Metrics**: Expand section to see per-class probabilities
5. **Confidence Threshold**: Adjust minimum confidence for warnings
6. **Warning System**: Alerts for high COVID-19 probability

### App Customization

Edit `app.py` to customize:
- Colors and styling
- Layout and organization
- Model path and threshold defaults
- Additional metrics display

### Deploying the App

Deploy on cloud platforms:

**Streamlit Cloud** (Free):
```bash
# Push to GitHub
git push origin main

# Connect to Streamlit Cloud at: https://share.streamlit.io
```

**Heroku**:
```bash
# Create Procfile
echo "web: streamlit run app.py --logger.level=error" > Procfile

# Deploy
git push heroku main
```

---

## 📈 Results and Evaluation

### Model Performance Metrics

The trained model provides:

1. **Accuracy**: Overall correct predictions
2. **Precision**: True positives among positive predictions
3. **Recall**: True positives among actual positives
4. **F1-Score**: Harmonic mean of precision and recall

### Interpreting Results

**Performance by Class**:
```
COVID-19:
  - High precision indicates few false COVID diagnoses
  - High recall indicates catching most COVID cases
  - F1-score balances both

NORMAL:
  - High accuracy ensures healthy cases are not misclassified
  - Critical for public confidence

PNEUMONIA:
  - Distinguish from COVID is important
  - May have some overlap in X-ray features
```

### Visualizations

Automatically generated:
- **Training History**: Accuracy and loss curves
- **Confusion Matrix**: Misclassification patterns
- **Probability Distribution**: Prediction confidence

---

## 🎁 Bonus Features

### 1. Transfer Learning with ResNet50

The model includes ResNet50 transfer learning:

```python
# In train.py, set:
USE_TRANSFER_LEARNING = True
```

Benefits:
- ✅ Better accuracy with smaller datasets
- ✅ Faster convergence
- ✅ Leverages pre-trained features from ImageNet
- ⚠️ Requires more memory

### 2. Early Stopping

Automatically stops training when validation loss plateaus:
```python
# Configured in model trainer
patience=10  # Stop if no improvement for 10 epochs
```

### 3. Learning Rate Scheduling

Reduces learning rate if validation loss plateaus:
```python
# ReduceLROnPlateau callback
factor=0.5  # Reduce LR by 50%
patience=5  # After 5 epochs without improvement
```

### 4. Model Checkpointing

Saves best model during training:
```python
# Saves: covid_model_best.h5
# Restores best weights at the end
```

### 5. Data Augmentation

Comprehensive augmentation improves generalization:
- Rotation, shift, zoom, flip
- Prevents overfitting
- Improves robustness

### 6. Batch Normalization

Applied after convolutional and dense layers:
- Faster training
- More stable gradients
- Better regularization

---

## 🔧 Troubleshooting

### Issue: "Module not found" Error

**Solution**:
```bash
# Verify all packages are installed
pip install -r requirements.txt

# Check specific package
pip list | grep tensorflow
```

### Issue: Memory/Out of RAM

**Solutions**:
```python
# Reduce batch size in train.py
BATCH_SIZE = 16  # Reduce from 32

# Reduce image size (not recommended)
IMG_SIZE = (128, 128)  # Reduce from 224x224

# Use transfer learning (uses less memory)
USE_TRANSFER_LEARNING = True
```

### Issue: Model Not Found When Predicting

**Solution**:
```bash
# Ensure model file exists
ls covid_detection_model.h5

# Train model first if missing
python train.py
```

### Issue: Poor Accuracy

**Solutions**:
1. **More Data**: Increase dataset size (>500 per class)
2. **Better Quality**: Ensure diverse, clear X-ray images
3. **Longer Training**: Increase EPOCHS in train.py
4. **Transfer Learning**: Use ResNet50 for better features
5. **Data Balance**: Ensure equal samples per class

### Issue: Streamlit App Won't Open

**Solution**:
```bash
# Run with explicit URL
streamlit run app.py --server.port 8501

# Or check if port is in use
# Try different port:
streamlit run app.py --server.port 8502
```

### Issue: GPU Not Being Used

**Verify GPU**:
```python
import tensorflow as tf
print(tf.config.list_physical_devices('GPU'))
```

**Install GPU Support** (if needed):
```bash
pip install tensorflow-gpu
pip install nvidia-cuda-toolkit
```

---

## 📚 Model Architecture Details

### Custom CNN

```
Input (224×224×3)
    ↓
Rescaling (1/255)
    ↓
[4x Conv Block with:]
  - Conv2D (3×3 kernel)
  - BatchNormalization
  - Conv2D (3×3 kernel)
  - BatchNormalization
  - MaxPooling2D
  - Dropout (0.25)
    ↓
Flatten
    ↓
Dense (256, ReLU) + BatchNorm + Dropout (0.5)
Dense (128, ReLU) + BatchNorm + Dropout (0.5)
Dense (3, Softmax)
    ↓
Output (3 classes)
```

### ResNet50 Transfer Learning

```
Input (224×224×3)
    ↓
Rescaling (1/255)
    ↓
ResNet50 (Pre-trained on ImageNet)
    ↓
GlobalAveragePooling2D
    ↓
Dense (256, ReLU) + BatchNorm + Dropout (0.5)
Dense (128, ReLU) + BatchNorm + Dropout (0.5)
Dense (3, Softmax)
    ↓
Output (3 classes)
```

---

## 📖 How to Use Each Module

### model.py
Handles model architecture:
```python
from model import COVIDDetectionModel

# Custom CNN
model = COVIDDetectionModel.build_custom_cnn()
model = COVIDDetectionModel.compile_model(model)

# ResNet50
model = COVIDDetectionModel.build_resnet50_transfer_learning()
model = COVIDDetectionModel.compile_model(model)
```

### train.py
Handles training pipeline:
```python
from train import ModelTrainer

trainer = ModelTrainer(use_transfer_learning=False)
trainer.build_model()
train_gen, val_gen = trainer.load_data('dataset')
trainer.train(train_gen, val_gen, epochs=50)
metrics = trainer.evaluate(val_gen)
trainer.save_model()
```

### predict.py
Handles predictions:
```python
from predict import COVIDPredictor

predictor = COVIDPredictor('covid_detection_model.h5')
result = predictor.predict('image.jpg')
predictor.print_prediction(result)
```

### app.py
Streamlit web interface:
```bash
streamlit run app.py
```

---

## 🎓 Learning Outcomes

After completing this project, you'll understand:
- ✅ CNN architecture design for image classification
- ✅ Data augmentation for improved generalization
- ✅ Transfer learning techniques
- ✅ Model evaluation and metrics
- ✅ Complete machine learning pipeline
- ✅ Web application development with Streamlit
- ✅ Professional code organization

---

## 🔍 Code Quality

The codebase follows:
- **PEP 8**: Python style guidelines
- **Type Hints**: Function documentation
- **Comments**: Explanations of key steps
- **Modularity**: Reusable components
- **Error Handling**: Graceful failure modes
- **Best Practices**: ML and software engineering standards

---

## 📝 Citation & References

### Key Papers
- [COVID-Net: A Tailored Deep Convolutional Neural Network Design for Detection of COVID-19 Cases from Chest X-Ray Images](https://arxiv.org/abs/2003.09871)
- [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385) (ResNet)

### Datasets
- [COVID-19 X-ray Dataset Initiative](https://github.com/ieee8023/covid-chestxray-dataset)
- [COVID-19 Radiography Database](https://www.kaggle.com/datasets/tawsifurrahman/covid19-radiography-database)

### Libraries
- [TensorFlow Documentation](https://www.tensorflow.org/api)
- [Streamlit Documentation](https://docs.streamlit.io/)
- [scikit-learn Metrics](https://scikit-learn.org/stable/modules/model_evaluation.html)

---

## ⚖️ Disclaimer

**IMPORTANT**: This application is designed for **educational and research purposes only**. 

### Medical Disclaimer
- This tool is **NOT** a clinical diagnostic device
- It **CANNOT** replace professional medical diagnosis
- Always consult with qualified medical professionals (radiologists, physicians)
- Predictions should only be used to support, not replace, medical judgment
- Results may vary based on image quality, X-ray technique, and patient factors

### Liability
The creators and maintainers of this project assume no liability for:
- Inaccurate predictions or misdiagnosis
- Medical decisions made based on this tool
- Patient harm resulting from reliance on this application

### Proper Use
✅ Use for: Research, educational demonstrations, model development
❌ Do NOT use for: Clinical diagnosis, patient treatment decisions, medical screening

---

## 🤝 Contributing

Contributions are welcome! To contribute:

1. Fork the repository
2. Create a feature branch
3. Make your improvements
4. Submit a pull request

Areas for contribution:
- Improved model architectures
- Additional datasets
- Performance optimizations
- UI enhancements
- Documentation improvements

---

## 📧 Contact & Support

For issues, questions, or suggestions:
1. Check the **Troubleshooting** section
2. Review existing GitHub issues
3. Create a new issue with detailed description
4. Include error messages and system information

---

## 📄 License

This project is provided as-is for educational purposes.

---

## 🙏 Acknowledgments

This project incorporates best practices from:
- TensorFlow/Keras documentation
- Kaggle competitions
- Open-source ML communities
- Medical imaging research papers

Special thanks to dataset contributors and the open-source community!

---

**Last Updated**: March 2024
**Version**: 1.0
**Status**: Complete and Production-Ready ✅
