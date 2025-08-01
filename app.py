from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import tensorflow as tf
from tensorflow import keras
import numpy as np
from PIL import Image
import cv2
import os
import base64
from io import BytesIO
import json

app = Flask(__name__)
CORS(app)

# Disease information database
DISEASE_INFO = {
    'healthy': {
        'name': 'Healthy Plant',
        'description': 'The plant appears to be healthy with no visible signs of disease.',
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
    
    def load_or_create_model(self):
        """Load existing model or create a new one"""
        model_path = 'plant_disease_model.h5'
        
        if os.path.exists(model_path):
            try:
                self.model = keras.models.load_model(model_path)
                print("Loaded existing model")
            except:
                print("Error loading model, creating new one")
                self.model = self.create_model()
                # Train with dummy data for demonstration
                self.train_dummy_model()
        else:
            print("Creating new model")
            self.model = self.create_model()
            # Train with dummy data for demonstration
            self.train_dummy_model()
    
    def train_dummy_model(self):
        """Train model with dummy data for demonstration purposes"""
        print("Training model with sample data...")
        
        # Generate dummy training data
        X_train = np.random.random((100, 224, 224, 3))
        y_train = keras.utils.to_categorical(np.random.randint(0, len(self.class_names), 100), len(self.class_names))
        
        # Train for a few epochs
        self.model.fit(X_train, y_train, epochs=5, verbose=1, batch_size=16)
        
        # Save the model
        self.model.save('plant_disease_model.h5')
        print("Model trained and saved")
    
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
        predictions = self.model.predict(processed_image)
        predicted_class_idx = np.argmax(predictions[0])
        confidence = float(predictions[0][predicted_class_idx])
        predicted_class = self.class_names[predicted_class_idx]
        
        return predicted_class, confidence, predictions[0].tolist()

# Initialize the model
disease_model = PlantDiseaseModel()

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/detect', methods=['POST'])
def detect_disease():
    try:
        # Get image from request
        if 'image' not in request.files:
            return jsonify({'error': 'No image provided'}), 400
        
        image_file = request.files['image']
        
        if image_file.filename == '':
            return jsonify({'error': 'No image selected'}), 400
        
        # Open and process image
        image = Image.open(image_file.stream)
        
        # Predict disease
        predicted_disease, confidence, all_predictions = disease_model.predict(image)
        
        # Get disease information
        disease_info = DISEASE_INFO.get(predicted_disease, DISEASE_INFO['healthy'])
        
        # Prepare response
        response = {
            'predicted_disease': predicted_disease,
            'confidence': confidence,
            'disease_info': disease_info,
            'all_predictions': {
                disease_model.class_names[i]: float(all_predictions[i]) 
                for i in range(len(disease_model.class_names))
            }
        }
        
        return jsonify(response)
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/diseases')
def get_diseases():
    """Get all available disease information"""
    return jsonify(DISEASE_INFO)

if __name__ == '__main__':
    # Load the model on startup
    disease_model.load_or_create_model()
    app.run(debug=True, host='0.0.0.0', port=5000)
