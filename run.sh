#!/bin/bash

echo "🌿 Starting Plant Disease Detection App..."
echo "=================================="

# Check if Streamlit is installed
if ! command -v python3 &> /dev/null; then
    echo "❌ Python3 is not installed"
    exit 1
fi

# Check if streamlit is available
python3 -c "import streamlit" 2>/dev/null
if [ $? -ne 0 ]; then
    echo "❌ Streamlit is not installed. Installing..."
    pip install --break-system-packages streamlit pandas plotly tensorflow pillow numpy opencv-python scikit-learn
fi

echo "✅ Dependencies are ready"
echo "🚀 Starting Streamlit application..."
echo ""
echo "📱 Access the app at: http://localhost:8501"
echo "🌐 Or at: http://0.0.0.0:8501"
echo ""
echo "Press Ctrl+C to stop the application"
echo "=================================="

# Run the Streamlit app
python3 -m streamlit run app.py --server.port 8501 --server.address 0.0.0.0