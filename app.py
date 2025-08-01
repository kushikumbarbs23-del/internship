import streamlit as st
import tensorflow as tf
from tensorflow import keras
import numpy as np
from PIL import Image
import cv2
import os
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime

# Configure Streamlit page
st.set_page_config(
    page_title="Plant Disease Detector",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        text-align: center;
        padding: 2rem 0;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border-radius: 10px;
        margin-bottom: 2rem;
        color: white;
    }
    .confidence-high {
        background-color: #4CAF50;
        color: white;
        padding: 10px;
        border-radius: 5px;
        text-align: center;
    }
    .confidence-medium {
        background-color: #ff9800;
        color: white;
        padding: 10px;
        border-radius: 5px;
        text-align: center;
    }
    .confidence-low {
        background-color: #f44336;
        color: white;
        padding: 10px;
        border-radius: 5px;
        text-align: center;
    }
    .treatment-box {
        background-color: #f8f9fa;
        padding: 1rem;
        border-radius: 10px;
        border-left: 5px solid #4CAF50;
        margin: 1rem 0;
    }
    .stAlert > div {
        background-color: #d4edda;
        border: 1px solid #c3e6cb;
        border-radius: 5px;
    }
</style>
""", unsafe_allow_html=True)

# Disease information database
DISEASE_INFO = {
    'healthy': {
        'name': 'Healthy Plant',
        'description': 'The plant appears to be healthy with no visible signs of disease.',
        'icon': '🌱',
        'color': '#4CAF50',
        'organic_treatments': [
            'Continue regular watering and fertilization',
            'Ensure adequate sunlight and air circulation',
            'Regular inspection for early disease detection'
        ],
        'chemical_treatments': [
            'No treatment needed',
            'Preventive fungicide application during humid seasons (optional)'
        ],
        'prevention_tips': [
            'Maintain proper spacing between plants',
            'Water at soil level to avoid wetting leaves',
            'Remove dead or diseased plant material promptly',
            'Ensure good drainage to prevent root rot'
        ]
    },
    'leaf_spot': {
        'name': 'Leaf Spot Disease',
        'description': 'Characterized by circular or irregular spots on leaves, often with dark borders.',
        'icon': '🦠',
        'color': '#ff9800',
        'organic_treatments': [
            'Remove affected leaves immediately',
            'Apply neem oil spray (2-3 times per week)',
            'Use baking soda solution (1 tsp per quart water)',
            'Compost tea application to boost plant immunity',
            'Copper-based organic fungicides'
        ],
        'chemical_treatments': [
            'Fungicidal sprays containing chlorothalonil',
            'Copper sulfate fungicides',
            'Mancozeb-based fungicides',
            'Systemic fungicides like propiconazole',
            'Rotate different fungicide classes to prevent resistance'
        ],
        'prevention_tips': [
            'Avoid overhead watering',
            'Improve air circulation around plants',
            'Remove plant debris regularly',
            'Apply mulch to prevent soil splashing',
            'Choose resistant plant varieties when possible'
        ]
    },
    'blight': {
        'name': 'Blight Disease',
        'description': 'Rapid browning and death of plant tissues, often spreading quickly in humid conditions.',
        'icon': '🍂',
        'color': '#f44336',
        'organic_treatments': [
            'Remove and destroy infected plant parts immediately',
            'Apply copper-based organic fungicides',
            'Use garlic and chili pepper spray',
            'Hydrogen peroxide solution (1:10 ratio with water)',
            'Beneficial bacteria treatments (Bacillus subtilis)'
        ],
        'chemical_treatments': [
            'Copper hydroxide fungicides',
            'Chlorothalonil-based fungicides',
            'Metalaxyl for systemic protection',
            'Phosphorous acid treatments',
            'Preventive spraying before humid weather'
        ],
        'prevention_tips': [
            'Plant in well-draining soil',
            'Avoid working with wet plants',
            'Provide adequate plant spacing',
            'Use drip irrigation instead of sprinklers',
            'Apply preventive treatments during high-risk periods'
        ]
    },
    'mildew': {
        'name': 'Powdery Mildew',
        'description': 'White, powdery fungal growth on leaf surfaces, particularly in warm, humid conditions.',
        'icon': '☁️',
        'color': '#9c27b0',
        'organic_treatments': [
            'Baking soda spray (1 tbsp per gallon water)',
            'Milk solution (1:10 ratio with water)',
            'Neem oil application',
            'Sulfur-based organic fungicides',
            'Remove affected leaves and improve air circulation'
        ],
        'chemical_treatments': [
            'Triforine-based fungicides',
            'Myclobutanil treatments',
            'Propiconazole fungicides',
            'Sulfur-based chemical treatments',
            'Systemic fungicides for severe infections'
        ],
        'prevention_tips': [
            'Ensure good air circulation',
            'Avoid overcrowding plants',
            'Water at soil level',
            'Choose mildew-resistant varieties',
            'Remove infected plant debris'
        ]
    },
    'rust': {
        'name': 'Rust Disease',
        'description': 'Orange or reddish-brown pustules on leaf undersides, often with yellow spots on top.',
        'icon': '🔶',
        'color': '#ff5722',
        'organic_treatments': [
            'Remove infected leaves immediately',
            'Apply horticultural oil',
            'Use copper-based organic fungicides',
            'Garlic extract spray',
            'Improve plant nutrition with organic fertilizers'
        ],
        'chemical_treatments': [
            'Triazole fungicides',
            'Copper-based fungicides',
            'Chlorothalonil treatments',
            'Systemic fungicides for severe cases',
            'Preventive spraying during favorable conditions'
        ],
        'prevention_tips': [
            'Avoid overhead watering',
            'Improve air circulation',
            'Choose rust-resistant varieties',
            'Remove plant debris',
            'Monitor humidity levels'
        ]
    }
}

class PlantDiseaseModel:
    def __init__(self):
        self.model = None
        self.class_names = ['healthy', 'leaf_spot', 'blight', 'mildew', 'rust']
        self.input_shape = (224, 224, 3)
        
    def create_model(self):
        """Create a CNN model for plant disease detection"""
        model = keras.Sequential([
            keras.layers.Input(shape=self.input_shape),
            
            # First convolutional block
            keras.layers.Conv2D(32, (3, 3), activation='relu'),
            keras.layers.MaxPooling2D(2, 2),
            keras.layers.BatchNormalization(),
            
            # Second convolutional block
            keras.layers.Conv2D(64, (3, 3), activation='relu'),
            keras.layers.MaxPooling2D(2, 2),
            keras.layers.BatchNormalization(),
            
            # Third convolutional block
            keras.layers.Conv2D(128, (3, 3), activation='relu'),
            keras.layers.MaxPooling2D(2, 2),
            keras.layers.BatchNormalization(),
            
            # Fourth convolutional block
            keras.layers.Conv2D(256, (3, 3), activation='relu'),
            keras.layers.MaxPooling2D(2, 2),
            keras.layers.BatchNormalization(),
            
            # Global average pooling and classification
            keras.layers.GlobalAveragePooling2D(),
            keras.layers.Dropout(0.5),
            keras.layers.Dense(128, activation='relu'),
            keras.layers.Dropout(0.3),
            keras.layers.Dense(len(self.class_names), activation='softmax')
        ])
        
        model.compile(
            optimizer='adam',
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        return model
    
    @st.cache_resource
    def load_or_create_model(_self):
        """Load existing model or create a new one"""
        model_path = 'plant_disease_model.h5'
        
        if os.path.exists(model_path):
            try:
                _self.model = keras.models.load_model(model_path)
                st.success("✅ Loaded existing trained model")
                return _self.model
            except Exception as e:
                st.warning(f"⚠️ Error loading model: {e}. Creating new one...")
                
        st.info("🔄 Creating and training new model...")
        _self.model = _self.create_model()
        _self.train_dummy_model()
        return _self.model
    
    def train_dummy_model(self):
        """Train model with dummy data for demonstration purposes"""
        with st.spinner("Training model with sample data..."):
            # Generate dummy training data
            X_train = np.random.random((100, 224, 224, 3))
            y_train = keras.utils.to_categorical(np.random.randint(0, len(self.class_names), 100), len(self.class_names))
            
            # Train for a few epochs
            progress_bar = st.progress(0)
            for epoch in range(5):
                self.model.fit(X_train, y_train, epochs=1, verbose=0, batch_size=16)
                progress_bar.progress((epoch + 1) / 5)
            
            # Save the model
            self.model.save('plant_disease_model.h5')
            st.success("✅ Model trained and saved successfully!")
    
    def preprocess_image(self, image):
        """Preprocess image for model prediction"""
        # Resize image to model input size
        image = image.resize((224, 224))
        
        # Convert to RGB if necessary
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        # Convert to numpy array and normalize
        img_array = np.array(image) / 255.0
        
        # Add batch dimension
        img_array = np.expand_dims(img_array, axis=0)
        
        return img_array
    
    def predict(self, image):
        """Predict disease from image"""
        if self.model is None:
            self.load_or_create_model()
        
        # Preprocess image
        processed_image = self.preprocess_image(image)
        
        # Make prediction
        predictions = self.model.predict(processed_image, verbose=0)
        predicted_class_idx = np.argmax(predictions[0])
        confidence = float(predictions[0][predicted_class_idx])
        predicted_class = self.class_names[predicted_class_idx]
        
        return predicted_class, confidence, predictions[0].tolist()

# Initialize the model
@st.cache_resource
def get_model():
    return PlantDiseaseModel()

def display_confidence_badge(confidence):
    """Display confidence badge with appropriate color"""
    confidence_percent = int(confidence * 100)
    if confidence_percent >= 80:
        css_class = "confidence-high"
    elif confidence_percent >= 60:
        css_class = "confidence-medium"
    else:
        css_class = "confidence-low"
    
    st.markdown(f"""
    <div class="{css_class}">
        <h3>Confidence: {confidence_percent}%</h3>
    </div>
    """, unsafe_allow_html=True)

def display_prediction_chart(all_predictions, class_names):
    """Display prediction breakdown as a bar chart"""
    # Create dataframe for plotting
    df = pd.DataFrame({
        'Disease': [name.replace('_', ' ').title() for name in class_names],
        'Confidence': [pred * 100 for pred in all_predictions],
        'Disease_Key': class_names
    })
    
    # Sort by confidence
    df = df.sort_values('Confidence', ascending=True)
    
    # Create color map
    colors = ['#4CAF50', '#ff9800', '#f44336', '#9c27b0', '#ff5722']
    color_map = {disease: colors[i] for i, disease in enumerate(class_names)}
    df['Color'] = df['Disease_Key'].map(color_map)
    
    # Create horizontal bar chart
    fig = px.bar(df, 
                 x='Confidence', 
                 y='Disease',
                 color='Disease_Key',
                 color_discrete_map=color_map,
                 title="Disease Prediction Breakdown",
                 labels={'Confidence': 'Confidence (%)', 'Disease': 'Disease Type'})
    
    fig.update_layout(
        height=400,
        showlegend=False,
        xaxis_title="Confidence (%)",
        yaxis_title="Disease Type"
    )
    
    st.plotly_chart(fig, use_container_width=True)

def display_treatment_info(disease_info, treatment_type):
    """Display treatment information in a formatted way"""
    treatments = disease_info[f'{treatment_type}_treatments']
    
    for i, treatment in enumerate(treatments, 1):
        st.markdown(f"**{i}.** {treatment}")

def generate_report(predicted_disease, confidence, disease_info, all_predictions, class_names):
    """Generate a downloadable report"""
    date = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    confidence_percent = int(confidence * 100)
    
    report = f"""
PLANT DISEASE DETECTION REPORT
Generated on: {date}
======================================

DIAGNOSIS:
Disease: {disease_info['name']}
Confidence: {confidence_percent}%
Description: {disease_info['description']}

ORGANIC TREATMENTS:
"""
    for i, treatment in enumerate(disease_info['organic_treatments'], 1):
        report += f"{i}. {treatment}\n"
    
    report += f"""
CHEMICAL TREATMENTS:
"""
    for i, treatment in enumerate(disease_info['chemical_treatments'], 1):
        report += f"{i}. {treatment}\n"
    
    report += f"""
PREVENTION TIPS:
"""
    for i, tip in enumerate(disease_info['prevention_tips'], 1):
        report += f"{i}. {tip}\n"
    
    report += f"""
PREDICTION BREAKDOWN:
"""
    for disease, confidence_val in zip(class_names, all_predictions):
        disease_name = disease.replace('_', ' ').title()
        conf_percent = int(confidence_val * 100)
        report += f"{disease_name}: {conf_percent}%\n"
    
    report += f"""
======================================
This report was generated by AI and should be used as a guide only.
Please consult with agricultural experts for professional advice.
"""
    
    return report

def main():
    # Header
    st.markdown("""
    <div class="main-header">
        <h1>🌿 Plant Disease Detector</h1>
        <p>AI-powered plant disease detection and treatment recommendations</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Initialize model
    disease_model = get_model()
    model = disease_model.load_or_create_model()
    
    # Sidebar for additional information
    with st.sidebar:
        st.header("📋 Disease Categories")
        for disease_key, disease_data in DISEASE_INFO.items():
            st.markdown(f"**{disease_data['icon']} {disease_data['name']}**")
            st.markdown(f"_{disease_data['description'][:100]}..._")
            st.markdown("---")
        
        st.header("ℹ️ About")
        st.markdown("""
        This AI-powered tool helps identify common plant diseases from leaf images and provides:
        - **Organic treatments** 🌱
        - **Chemical solutions** 🧪
        - **Prevention tips** 🛡️
        
        **Note**: This tool is for educational purposes. Always consult agricultural experts for professional advice.
        """)
    
    # Main content
    st.header("📸 Upload Plant Leaf Image")
    
    uploaded_file = st.file_uploader(
        "Choose an image of a plant leaf...",
        type=['png', 'jpg', 'jpeg'],
        help="Upload a clear image of a plant leaf for disease detection"
    )
    
    if uploaded_file is not None:
        # Display uploaded image
        image = Image.open(uploaded_file)
        
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.subheader("📷 Uploaded Image")
            st.image(image, caption="Uploaded plant leaf", use_column_width=True)
        
        with col2:
            st.subheader("🔍 Analysis")
            
            if st.button("🚀 Analyze Disease", type="primary", use_container_width=True):
                with st.spinner("Analyzing image... Please wait."):
                    try:
                        # Predict disease
                        predicted_disease, confidence, all_predictions = disease_model.predict(image)
                        disease_info = DISEASE_INFO[predicted_disease]
                        
                        # Store results in session state
                        st.session_state.prediction_results = {
                            'predicted_disease': predicted_disease,
                            'confidence': confidence,
                            'disease_info': disease_info,
                            'all_predictions': all_predictions,
                            'class_names': disease_model.class_names
                        }
                        
                        st.success("✅ Analysis complete!")
                        
                    except Exception as e:
                        st.error(f"❌ Error during analysis: {str(e)}")
                        st.stop()
        
        # Display results if available
        if 'prediction_results' in st.session_state:
            results = st.session_state.prediction_results
            
            st.markdown("---")
            st.header(f"{results['disease_info']['icon']} Disease Detection Results")
            
            # Disease name and confidence
            col1, col2 = st.columns([2, 1])
            
            with col1:
                st.subheader(f"Detected: {results['disease_info']['name']}")
                st.markdown(f"**Description:** {results['disease_info']['description']}")
            
            with col2:
                display_confidence_badge(results['confidence'])
            
            # Prediction breakdown chart
            st.subheader("📊 Prediction Breakdown")
            display_prediction_chart(results['all_predictions'], results['class_names'])
            
            # Treatment recommendations
            st.subheader("💊 Treatment Recommendations")
            
            treatment_tabs = st.tabs(["🌱 Organic Treatments", "🧪 Chemical Treatments", "🛡️ Prevention Tips"])
            
            with treatment_tabs[0]:
                st.markdown("### Natural and Eco-friendly Solutions")
                display_treatment_info(results['disease_info'], 'organic')
            
            with treatment_tabs[1]:
                st.markdown("### Chemical Treatment Options")
                display_treatment_info(results['disease_info'], 'chemical')
            
            with treatment_tabs[2]:
                st.markdown("### Prevention and Best Practices")
                for i, tip in enumerate(results['disease_info']['prevention_tips'], 1):
                    st.markdown(f"**{i}.** {tip}")
            
            # Download report
            st.markdown("---")
            col1, col2, col3 = st.columns([1, 1, 1])
            
            with col2:
                report_content = generate_report(
                    results['predicted_disease'],
                    results['confidence'],
                    results['disease_info'],
                    results['all_predictions'],
                    results['class_names']
                )
                
                st.download_button(
                    label="📄 Download Detailed Report",
                    data=report_content,
                    file_name=f"plant-disease-report-{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
                    mime="text/plain",
                    use_container_width=True
                )
    
    else:
        st.info("👆 Please upload an image of a plant leaf to begin analysis")
        
        # Display sample images or instructions
        st.subheader("📖 How to Use")
        st.markdown("""
        1. **Upload Image**: Click the upload button and select a clear image of a plant leaf
        2. **Analyze**: Click the "Analyze Disease" button to process the image
        3. **Review Results**: Check the detected disease and confidence level
        4. **Treatment Options**: Explore organic and chemical treatment recommendations
        5. **Prevention**: Learn how to prevent future disease occurrences
        6. **Download Report**: Get a detailed report for your records
        """)
        
        st.subheader("📝 Tips for Best Results")
        st.markdown("""
        - Use high-quality, clear images
        - Ensure the leaf fills most of the frame
        - Good lighting conditions work best
        - Avoid blurry or heavily filtered images
        - Single leaf images work better than multiple leaves
        """)

if __name__ == "__main__":
    main()
