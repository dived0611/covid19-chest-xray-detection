"""
COVID-19 Detection Web Application
Streamlit-based user interface for COVID-19 detection from chest X-ray images
"""

import streamlit as st
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing import image
import cv2
import os
from PIL import Image
import plotly.graph_objects as go
from predict import COVIDPredictor


# Configure Streamlit page
st.set_page_config(
    page_title="COVID-19 X-ray Detector",
    page_icon="🫁",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS styling
st.markdown("""
    <style>
        .main {
            padding: 2rem;
        }
        .title-container {
            text-align: center;
            padding: 2rem 0;
        }
        .prediction-box {
            border-radius: 10px;
            padding: 2rem;
            margin: 1rem 0;
        }
        .covid-positive {
            background-color: #ffebee;
            border-left: 5px solid #d32f2f;
        }
        .covid-negative {
            background-color: #e8f5e9;
            border-left: 5px solid #388e3c;
        }
        .covid-pneumonia {
            background-color: #fff3e0;
            border-left: 5px solid #f57c00;
        }
    </style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model(model_path='covid_detection_model.h5'):
    """Load model with caching to improve performance"""
    if not os.path.exists(model_path):
        return None
    return COVIDPredictor(model_path=model_path)


def get_prediction_color_class(disease_class):
    """Get CSS class based on prediction"""
    if disease_class == 'COVID':
        return 'covid-positive'
    elif disease_class == 'NORMAL':
        return 'covid-negative'
    else:
        return 'covid-pneumonia'


def plot_probabilities(probabilities):
    """Create a gauge chart for probability visualization"""
    max_class = max(probabilities, key=probabilities.get)
    max_prob = probabilities[max_class]
    
    # Create a bar chart
    fig = go.Figure(data=[
        go.Bar(
            x=list(probabilities.keys()),
            y=list(probabilities.values()),
            marker=dict(
                color=['#d32f2f' if c == 'COVID' else '#388e3c' if c == 'NORMAL' else '#f57c00'
                       for c in probabilities.keys()],
                line=dict(color='rgba(0,0,0,0.5)', width=2)
            ),
            text=[f'{v:.1%}' for v in probabilities.values()],
            textposition='auto',
            textfont=dict(size=14, color='white', weight='bold'),
            hovertemplate='<b>%{x}</b><br>Probability: %{y:.4f}<extra></extra>'
        )
    ])
    
    fig.update_layout(
        title='Prediction Probabilities',
        xaxis_title='Disease Class',
        yaxis_title='Probability',
        height=400,
        showlegend=False,
        hovermode='x unified',
        yaxis=dict(range=[0, 1]),
        font=dict(size=12)
    )
    
    return fig


def display_image(image_data, title='Uploaded Image'):
    """Display image with proper formatting"""
    if isinstance(image_data, str):  # File path
        img = Image.open(image_data)
    else:  # Uploaded file
        img = Image.open(image_data)
    
    return img


def preprocess_image_for_prediction(uploaded_file):
    """Convert uploaded file to numpy array for model prediction"""
    # Read the uploaded file
    img = Image.open(uploaded_file)
    
    # Convert to numpy array
    img_array = np.array(img)
    
    # Convert to grayscale if colored
    if len(img_array.shape) == 3 and img_array.shape[2] == 3:
        img_array = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
    elif len(img_array.shape) == 3 and img_array.shape[2] == 4:
        img_array = cv2.cvtColor(img_array, cv2.COLOR_RGBA2GRAY)
    
    # Create temporary file to save the image
    temp_path = 'temp_upload.jpg'
    cv2.imwrite(temp_path, img_array)
    
    return temp_path, img


def main():
    """Main Streamlit application"""
    
    # Header
    st.markdown("""
        <div class='title-container'>
            <h1>🫁 COVID-19 Detection from Chest X-rays</h1>
            <p style='font-size: 1.1rem; color: #666;'>
                Upload a chest X-ray image to detect COVID-19, pneumonia, or normal lungs
            </p>
        </div>
    """, unsafe_allow_html=True)
    
    # Sidebar
    with st.sidebar:
        st.header("⚙️ Settings")
        
        model_path = st.text_input(
            "Model Path",
            value='covid_detection_model.h5',
            help="Path to the trained model file"
        )
        
        confidence_threshold = st.slider(
            "Confidence Threshold",
            min_value=0.0,
            max_value=1.0,
            value=0.5,
            step=0.05,
            help="Minimum confidence for prediction"
        )
        
        st.divider()
        st.header("📊 About")
        st.markdown("""
            **This application uses:**
            - TensorFlow/Keras CNN
            - Deep Learning Classification
            - Real-time predictions
            
            **Classes:**
            - 🔴 COVID-19
            - 🟢 Normal
            - 🟠 Pneumonia
            
            **Important Note:**
            This tool is for educational and research purposes only.
            Always consult with medical professionals for diagnosis.
        """)
    
    # Main content area
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("📁 Upload X-ray Image")
        
        uploaded_file = st.file_uploader(
            "Choose a chest X-ray image",
            type=['jpg', 'jpeg', 'png', 'bmp'],
            help="Supported formats: JPG, JPEG, PNG, BMP"
        )
        
        if uploaded_file is not None:
            st.success("✅ File uploaded successfully!")
            
            # Display original image
            img = Image.open(uploaded_file)
            st.image(img, caption="Uploaded X-ray Image", use_column_width=True)
    
    with col2:
        st.subheader("🤖 Prediction Results")
        
        if uploaded_file is not None:
            # Load model
            predictor = load_model(model_path)
            
            if predictor is None:
                st.error(f"❌ Model file not found at '{model_path}'")
                st.info("Please ensure the model has been trained using train.py")
                return
            
            # Make prediction
            with st.spinner("🔄 Running prediction..."):
                try:
                    # Preprocess image
                    temp_path, original_img = preprocess_image_for_prediction(uploaded_file)
                    
                    # Get prediction
                    result = predictor.predict(temp_path, return_probabilities=True)
                    
                    # Get probabilities
                    probabilities = result['probabilities']
                    predicted_class = result['predicted_class']
                    confidence = result['confidence']
                    
                    # Clean up temporary file
                    if os.path.exists(temp_path):
                        os.remove(temp_path)
                    
                    # Display prediction
                    css_class = get_prediction_color_class(predicted_class)
                    
                    st.markdown(f"""
                        <div class='prediction-box {css_class}'>
                            <h3 style='margin-top: 0;'>Predicted Class: <strong>{predicted_class}</strong></h3>
                            <p style='font-size: 1.2rem; margin: 0;'>
                                Confidence: <strong>{confidence*100:.2f}%</strong>
                            </p>
                        </div>
                    """, unsafe_allow_html=True)
                    
                    # Check confidence threshold
                    if confidence < confidence_threshold:
                        st.warning(f"⚠️ Confidence below threshold ({confidence_threshold:.0%})")
                    
                    # Display detailed probabilities
                    st.subheader("📊 Probability Distribution")
                    fig = plot_probabilities(probabilities)
                    st.plotly_chart(fig, use_container_width=True)
                    
                    # Detailed metrics
                    with st.expander("📈 Detailed Metrics"):
                        st.metric("COVID-19", f"{probabilities['COVID']:.4f}")
                        st.metric("Normal", f"{probabilities['NORMAL']:.4f}")
                        st.metric("Pneumonia", f"{probabilities['PNEUMONIA']:.4f}")
                    
                    # Warning for COVID
                    if predicted_class == 'COVID' and confidence > 0.7:
                        st.error("""
                            ⚠️ **High COVID-19 Probability Detected**
                            
                            This model suggests COVID-19 may be present.
                            **Always seek medical consultation for confirmation.**
                        """)
                    
                except Exception as e:
                    st.error(f"❌ Error during prediction: {str(e)}")
        
        else:
            st.info("👆 Upload an X-ray image to see predictions")
    
    # Footer
    st.divider()
    st.markdown("""
        <div style='text-align: center; color: #666; margin-top: 2rem;'>
            <p><strong>Disclaimer:</strong> This application is for educational and research purposes only.</p>
            <p>Always consult with qualified medical professionals for diagnosis and treatment.</p>
        </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
