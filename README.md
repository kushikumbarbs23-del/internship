# Plant Disease Detection App

A comprehensive web application that uses Convolutional Neural Networks (CNN) to detect plant diseases from leaf images and provides organic/chemical treatment recommendations along with prevention tips.

## Features

### 🔍 AI-Powered Disease Detection
- **CNN Model**: Custom-built convolutional neural network for accurate disease classification
- **Multi-Disease Support**: Detects 5 categories:
  - Healthy plants
  - Leaf spot disease
  - Blight disease
  - Powdery mildew
  - Rust disease
- **Confidence Scoring**: Provides confidence levels for each prediction

### 🌿 Treatment Recommendations
- **Organic Treatments**: Natural, eco-friendly treatment options
- **Chemical Treatments**: Conventional chemical solutions for severe cases
- **Prevention Tips**: Proactive measures to prevent disease occurrence
- **Detailed Information**: Comprehensive descriptions for each disease

### 💻 Modern Web Interface
- **Drag & Drop Upload**: Easy image upload with drag-and-drop functionality
- **Responsive Design**: Works seamlessly on desktop, tablet, and mobile devices
- **Interactive Results**: Tabbed interface for organizing treatment information
- **Visual Feedback**: Confidence meters and prediction breakdowns
- **Report Generation**: Download detailed analysis reports

## Technology Stack

### Backend
- **Flask**: Python web framework
- **TensorFlow/Keras**: Deep learning framework for CNN model
- **PIL (Pillow)**: Image processing library
- **NumPy**: Numerical computing
- **OpenCV**: Computer vision library

### Frontend
- **HTML5**: Modern semantic markup
- **CSS3**: Responsive design with flexbox and grid
- **JavaScript**: Interactive functionality and API communication
- **Font Awesome**: Icon library for enhanced UI

## Installation

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Setup Instructions

1. **Clone the repository**:
   ```bash
   git clone <repository-url>
   cd plant-disease-detection
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the application**:
   ```bash
   python app.py
   ```

4. **Access the application**:
   Open your web browser and navigate to `http://localhost:5000`

## Usage Guide

### 1. Upload Image
- **Method 1**: Click "Choose File" button and select an image
- **Method 2**: Drag and drop an image file onto the upload area
- **Supported formats**: JPG, JPEG, PNG, GIF

### 2. Analyze Disease
- Click "Analyze Disease" button after uploading an image
- Wait for the AI model to process the image (usually 2-5 seconds)

### 3. View Results
- **Disease Name**: Identified disease with confidence percentage
- **Description**: Detailed information about the detected condition
- **Treatment Options**: Switch between organic and chemical treatments
- **Prevention Tips**: Proactive measures to prevent future occurrences
- **Prediction Breakdown**: Confidence scores for all disease categories

### 4. Download Report
- Click "Download Report" to get a detailed text file with all analysis results
- Report includes diagnosis, treatments, and prevention recommendations

## Disease Categories

### 1. Healthy Plant
- **Indicators**: No visible signs of disease
- **Action**: Continue regular maintenance and monitoring

### 2. Leaf Spot Disease
- **Indicators**: Circular or irregular spots with dark borders
- **Common Causes**: Fungal or bacterial infections
- **Treatment Focus**: Immediate leaf removal and fungicide application

### 3. Blight Disease
- **Indicators**: Rapid browning and tissue death
- **Common Causes**: Fungal pathogens in humid conditions
- **Treatment Focus**: Quick intervention and environmental control

### 4. Powdery Mildew
- **Indicators**: White, powdery fungal growth on leaves
- **Common Causes**: Poor air circulation and high humidity
- **Treatment Focus**: Improve ventilation and apply treatments

### 5. Rust Disease
- **Indicators**: Orange/reddish-brown pustules on leaf undersides
- **Common Causes**: Fungal spores spread by wind and water
- **Treatment Focus**: Environmental management and targeted treatments

## Model Architecture

The CNN model uses the following architecture:
- **Input Layer**: 224x224x3 RGB images
- **Convolutional Layers**: 4 blocks with increasing filters (32, 64, 128, 256)
- **Pooling Layers**: Max pooling for dimensionality reduction
- **Batch Normalization**: For training stability
- **Global Average Pooling**: To reduce overfitting
- **Dense Layers**: Classification with dropout regularization
- **Output Layer**: 5-class softmax for disease categories

## API Endpoints

### POST /api/detect
Analyzes uploaded plant leaf image for disease detection.

**Request**: Multipart form data with image file
**Response**: JSON object with prediction results

```json
{
    "predicted_disease": "leaf_spot",
    "confidence": 0.85,
    "disease_info": {
        "name": "Leaf Spot Disease",
        "description": "...",
        "organic_treatments": [...],
        "chemical_treatments": [...],
        "prevention_tips": [...]
    },
    "all_predictions": {
        "healthy": 0.05,
        "leaf_spot": 0.85,
        "blight": 0.07,
        "mildew": 0.02,
        "rust": 0.01
    }
}
```

### GET /api/diseases
Returns information about all supported disease categories.

## File Structure

```
plant-disease-detection/
├── app.py                 # Main Flask application
├── requirements.txt       # Python dependencies
├── README.md             # Project documentation
├── templates/
│   └── index.html        # Main HTML template
├── static/
│   ├── css/
│   │   └── style.css     # Application styles
│   └── js/
│       └── app.js        # Frontend JavaScript
└── plant_disease_model.h5 # Trained CNN model (generated)
```

## Performance Considerations

### Model Performance
- **Training Data**: Uses synthetic data for demonstration (replace with real dataset)
- **Accuracy**: Current model is for demonstration; train with proper dataset for production
- **Inference Time**: ~2-5 seconds per image on standard hardware

### Scalability
- **Concurrent Users**: Flask development server handles limited concurrent requests
- **Production Deployment**: Use Gunicorn with multiple workers for production
- **GPU Acceleration**: TensorFlow will use GPU if available for faster inference

## Customization

### Adding New Disease Categories
1. Update `DISEASE_INFO` dictionary in `app.py`
2. Modify `class_names` in `PlantDiseaseModel`
3. Retrain model with new categories
4. Update frontend display logic if needed

### Modifying Treatment Recommendations
1. Edit the `DISEASE_INFO` dictionary in `app.py`
2. Add or modify organic/chemical treatments and prevention tips
3. No frontend changes required

## Limitations

### Current Model
- **Training Data**: Uses synthetic data for demonstration
- **Disease Coverage**: Limited to 5 basic categories
- **Plant Species**: Not species-specific (generic plant diseases)

### Recommendations for Production
1. **Real Training Data**: Use large datasets of actual plant disease images
2. **Species-Specific Models**: Train separate models for different plant types
3. **Expert Validation**: Have agricultural experts review treatment recommendations
4. **Continuous Learning**: Implement feedback mechanisms for model improvement

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/new-feature`)
3. Commit your changes (`git commit -am 'Add new feature'`)
4. Push to the branch (`git push origin feature/new-feature`)
5. Create a Pull Request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Disclaimer

This application is for educational and research purposes. Disease detection results should be verified by agricultural experts before implementing treatment recommendations. Always consult with professionals for commercial agricultural decisions.

## Support

For questions, issues, or contributions, please open an issue on the GitHub repository.

---

**Built with ❤️ for sustainable agriculture and plant health monitoring**