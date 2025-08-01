# Plant Disease Detection App (Streamlit)

A comprehensive web application built with **Streamlit** that uses Convolutional Neural Networks (CNN) to detect plant diseases from leaf images and provides organic/chemical treatment recommendations along with prevention tips.

## 🎯 Features

### 🔍 AI-Powered Disease Detection
- **CNN Model**: Custom-built convolutional neural network for accurate disease classification
- **Multi-Disease Support**: Detects 5 categories:
  - 🌱 Healthy plants
  - 🦠 Leaf spot disease
  - 🍂 Blight disease
  - ☁️ Powdery mildew
  - 🔶 Rust disease
- **Confidence Scoring**: Real-time confidence levels for each prediction

### 🌿 Treatment Recommendations
- **Organic Treatments**: Natural, eco-friendly treatment options
- **Chemical Treatments**: Conventional chemical solutions for severe cases
- **Prevention Tips**: Proactive measures to prevent disease occurrence
- **Detailed Information**: Comprehensive descriptions for each disease

### 💻 Modern Streamlit Interface
- **Drag & Drop Upload**: Easy image upload with file uploader
- **Interactive Charts**: Beautiful Plotly visualizations for prediction breakdown
- **Responsive Design**: Works seamlessly on desktop and mobile devices
- **Real-time Results**: Instant feedback with loading indicators
- **Report Generation**: Download detailed analysis reports

## 🛠️ Technology Stack

### Backend & ML
- **Streamlit**: Modern Python web framework for data apps
- **TensorFlow/Keras**: Deep learning framework for CNN model
- **PIL (Pillow)**: Image processing library
- **NumPy**: Numerical computing
- **OpenCV**: Computer vision library
- **Pandas**: Data manipulation and analysis

### Visualization
- **Plotly**: Interactive charts and graphs
- **Streamlit Charts**: Built-in charting capabilities

## 🚀 Installation & Setup

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Quick Start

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
   streamlit run app.py
   ```
   
   Or use the provided script:
   ```bash
   ./run.sh
   ```

4. **Access the application**:
   Open your web browser and navigate to `http://localhost:8501`

## 📖 Usage Guide

### 1. Upload Image
- Click the file uploader and select an image of a plant leaf
- Supported formats: JPG, JPEG, PNG
- The image will be displayed immediately upon upload

### 2. Analyze Disease
- Click the **"🚀 Analyze Disease"** button after uploading an image
- Wait for the AI model to process the image (usually 2-5 seconds)
- A progress spinner will show during analysis

### 3. View Results
- **Disease Name**: Identified disease with emoji icon
- **Confidence Score**: Color-coded confidence percentage
- **Description**: Detailed information about the detected condition
- **Interactive Chart**: Visual breakdown of all prediction confidences

### 4. Treatment Information
Navigate through three tabs:
- **🌱 Organic Treatments**: Natural and eco-friendly solutions
- **🧪 Chemical Treatments**: Conventional chemical options
- **🛡️ Prevention Tips**: Proactive measures to prevent future occurrences

### 5. Download Report
- Click **"📄 Download Detailed Report"** to get a comprehensive text file
- Report includes diagnosis, treatments, and prevention recommendations

## 🦠 Disease Categories

### 1. 🌱 Healthy Plant
- **Indicators**: No visible signs of disease
- **Action**: Continue regular maintenance and monitoring

### 2. 🦠 Leaf Spot Disease
- **Indicators**: Circular or irregular spots with dark borders
- **Common Causes**: Fungal or bacterial infections
- **Treatment Focus**: Immediate leaf removal and fungicide application

### 3. 🍂 Blight Disease
- **Indicators**: Rapid browning and tissue death
- **Common Causes**: Fungal pathogens in humid conditions
- **Treatment Focus**: Quick intervention and environmental control

### 4. ☁️ Powdery Mildew
- **Indicators**: White, powdery fungal growth on leaves
- **Common Causes**: Poor air circulation and high humidity
- **Treatment Focus**: Improve ventilation and apply treatments

### 5. 🔶 Rust Disease
- **Indicators**: Orange/reddish-brown pustules on leaf undersides
- **Common Causes**: Fungal spores spread by wind and water
- **Treatment Focus**: Environmental management and targeted treatments

## 🧠 Model Architecture

The CNN model architecture:
- **Input Layer**: 224x224x3 RGB images
- **Convolutional Layers**: 4 blocks with increasing filters (32, 64, 128, 256)
- **Pooling Layers**: Max pooling for dimensionality reduction
- **Batch Normalization**: For training stability
- **Global Average Pooling**: To reduce overfitting
- **Dense Layers**: Classification with dropout regularization
- **Output Layer**: 5-class softmax for disease categories

## 📁 File Structure

```
plant-disease-detection/
├── app.py                     # Main Streamlit application
├── requirements.txt           # Python dependencies
├── README.md                 # Project documentation
├── run.sh                    # Bash script to run the app
└── plant_disease_model.h5    # Trained CNN model (generated)
```

## ⚙️ Configuration Options

### Streamlit Configuration
The app is configured with:
- **Wide layout**: Full-width display
- **Sidebar**: Expanded by default with disease information
- **Custom styling**: CSS for better visual appearance

### Model Parameters
- **Input size**: 224x224 pixels
- **Batch size**: 16 (for training)
- **Training epochs**: 5 (demonstration)
- **Confidence threshold**: Visual indicators at 60% and 80%

## 🎨 Customization

### Adding New Disease Categories
1. Update `DISEASE_INFO` dictionary in `app.py`
2. Add appropriate emoji and color for the new disease
3. Modify `class_names` in `PlantDiseaseModel`
4. Retrain model with new categories

### Modifying UI Elements
1. Update CSS in the `st.markdown()` sections
2. Modify layout using Streamlit columns and containers
3. Customize charts using Plotly parameters

### Treatment Database Updates
Edit the `DISEASE_INFO` dictionary to:
- Add new organic/chemical treatments
- Update prevention tips
- Modify disease descriptions

## 🚀 Deployment Options

### Local Development
```bash
streamlit run app.py
```

### Streamlit Cloud
1. Push code to GitHub repository
2. Connect to Streamlit Cloud
3. Deploy with one click

### Docker Deployment
```dockerfile
FROM python:3.9-slim
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . .
EXPOSE 8501
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
```

### Production Considerations
- **Caching**: Model loading is cached with `@st.cache_resource`
- **Memory Management**: Efficient image processing
- **Error Handling**: Comprehensive try-catch blocks
- **Security**: No file system writes except model saving

## 📊 Performance

### Model Performance
- **Training Data**: Synthetic data for demonstration (replace with real dataset)
- **Inference Time**: ~2-5 seconds per image
- **Memory Usage**: ~500MB including model and dependencies
- **Accuracy**: Depends on training data quality

### App Performance
- **Loading Time**: Initial load ~3-5 seconds
- **Response Time**: Real-time after model loading
- **Concurrent Users**: Streamlit handles multiple sessions efficiently
- **Browser Compatibility**: Works on all modern browsers

## 🔒 Limitations & Disclaimers

### Current Model Limitations
- **Training Data**: Uses synthetic data for demonstration
- **Disease Coverage**: Limited to 5 basic categories
- **Plant Species**: Generic plant diseases (not species-specific)
- **Environmental Factors**: Doesn't consider climate/location

### Important Notes
- **Educational Purpose**: This tool is for learning and demonstration
- **Professional Consultation**: Always verify results with agricultural experts
- **Commercial Use**: Requires proper training data and validation
- **Accuracy**: Results depend on image quality and training data

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/new-feature`)
3. Commit your changes (`git commit -am 'Add new feature'`)
4. Push to the branch (`git push origin feature/new-feature`)
5. Create a Pull Request

### Development Setup
```bash
git clone <your-fork>
cd plant-disease-detection
pip install -r requirements.txt
streamlit run app.py
```

## 📝 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🆘 Support & Troubleshooting

### Common Issues

1. **Model Loading Error**:
   - Delete `plant_disease_model.h5` to retrain
   - Check TensorFlow installation

2. **Streamlit Import Error**:
   - Run: `pip install streamlit`
   - Check Python version compatibility

3. **Image Upload Issues**:
   - Ensure file is JPG, JPEG, or PNG
   - Check file size (< 200MB recommended)

### Getting Help
- Open an issue on GitHub
- Check Streamlit documentation
- Review error messages in the app

## 🙏 Acknowledgments

- **Streamlit**: For the amazing web app framework
- **TensorFlow**: For the machine learning capabilities
- **Plotly**: For beautiful interactive visualizations
- **Agricultural Community**: For inspiration and requirements

---

**Built with ❤️ using Streamlit for sustainable agriculture and plant health monitoring**

🌱 **Try it now**: Upload a plant leaf image and see the magic happen!