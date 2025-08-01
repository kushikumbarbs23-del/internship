// Plant Disease Detection App JavaScript

let selectedFile = null;
let currentResults = null;

// DOM Elements
const uploadArea = document.getElementById('uploadArea');
const imageInput = document.getElementById('imageInput');
const imagePreview = document.getElementById('imagePreview');
const previewImg = document.getElementById('previewImg');
const analyzeBtn = document.getElementById('analyzeBtn');
const changeImageBtn = document.getElementById('changeImageBtn');
const loadingSection = document.getElementById('loadingSection');
const resultsSection = document.getElementById('resultsSection');
const errorModal = document.getElementById('errorModal');
const errorMessage = document.getElementById('errorMessage');

// Tab elements
const tabButtons = document.querySelectorAll('.tab-btn');
const tabPanels = document.querySelectorAll('.tab-panel');

// Results elements
const diseaseTitle = document.getElementById('diseaseTitle');
const confidenceValue = document.getElementById('confidenceValue');
const confidenceBadge = document.getElementById('confidenceBadge');
const diseaseDescription = document.getElementById('diseaseDescription');
const organicTreatments = document.getElementById('organicTreatments');
const chemicalTreatments = document.getElementById('chemicalTreatments');
const preventionTips = document.getElementById('preventionTips');
const predictionsList = document.getElementById('predictionsList');

// Action buttons
const newAnalysisBtn = document.getElementById('newAnalysisBtn');
const downloadReportBtn = document.getElementById('downloadReportBtn');

// Initialize app
document.addEventListener('DOMContentLoaded', function() {
    initializeEventListeners();
    resetToUploadState();
});

function initializeEventListeners() {
    // File input change
    imageInput.addEventListener('change', handleFileSelect);
    
    // Drag and drop events
    uploadArea.addEventListener('dragover', handleDragOver);
    uploadArea.addEventListener('dragleave', handleDragLeave);
    uploadArea.addEventListener('drop', handleDrop);
    uploadArea.addEventListener('click', () => imageInput.click());
    
    // Button events
    analyzeBtn.addEventListener('click', analyzeImage);
    changeImageBtn.addEventListener('click', resetToUploadState);
    newAnalysisBtn.addEventListener('click', resetToUploadState);
    downloadReportBtn.addEventListener('click', downloadReport);
    
    // Tab switching
    tabButtons.forEach(button => {
        button.addEventListener('click', () => switchTab(button.dataset.tab));
    });
}

// File handling functions
function handleFileSelect(event) {
    const file = event.target.files[0];
    if (file && file.type.startsWith('image/')) {
        selectedFile = file;
        displayImagePreview(file);
    } else {
        showError('Please select a valid image file.');
    }
}

function handleDragOver(event) {
    event.preventDefault();
    uploadArea.classList.add('dragover');
}

function handleDragLeave(event) {
    event.preventDefault();
    uploadArea.classList.remove('dragover');
}

function handleDrop(event) {
    event.preventDefault();
    uploadArea.classList.remove('dragover');
    
    const files = event.dataTransfer.files;
    if (files.length > 0 && files[0].type.startsWith('image/')) {
        selectedFile = files[0];
        displayImagePreview(files[0]);
    } else {
        showError('Please drop a valid image file.');
    }
}

function displayImagePreview(file) {
    const reader = new FileReader();
    reader.onload = function(e) {
        previewImg.src = e.target.result;
        showSection('preview');
    };
    reader.readAsDataURL(file);
}

// Disease analysis function
async function analyzeImage() {
    if (!selectedFile) {
        showError('Please select an image first.');
        return;
    }
    
    showSection('loading');
    
    const formData = new FormData();
    formData.append('image', selectedFile);
    
    try {
        const response = await fetch('/api/detect', {
            method: 'POST',
            body: formData
        });
        
        if (!response.ok) {
            throw new Error(`HTTP error! status: ${response.status}`);
        }
        
        const result = await response.json();
        
        if (result.error) {
            throw new Error(result.error);
        }
        
        currentResults = result;
        displayResults(result);
        
    } catch (error) {
        console.error('Error analyzing image:', error);
        showError('Failed to analyze the image. Please try again.');
        showSection('preview');
    }
}

// Results display functions
function displayResults(result) {
    // Update disease title and confidence
    diseaseTitle.textContent = result.disease_info.name;
    const confidencePercent = Math.round(result.confidence * 100);
    confidenceValue.textContent = `${confidencePercent}%`;
    
    // Set confidence badge color based on confidence level
    if (confidencePercent >= 80) {
        confidenceBadge.style.background = 'linear-gradient(135deg, #4CAF50, #45a049)';
    } else if (confidencePercent >= 60) {
        confidenceBadge.style.background = 'linear-gradient(135deg, #ff9800, #f57c00)';
    } else {
        confidenceBadge.style.background = 'linear-gradient(135deg, #f44336, #d32f2f)';
    }
    
    // Update description
    diseaseDescription.textContent = result.disease_info.description;
    
    // Update treatments and tips
    updateTreatmentList(organicTreatments, result.disease_info.organic_treatments);
    updateTreatmentList(chemicalTreatments, result.disease_info.chemical_treatments);
    updateTreatmentList(preventionTips, result.disease_info.prevention_tips);
    
    // Update prediction breakdown
    updatePredictionBreakdown(result.all_predictions);
    
    // Show results section
    showSection('results');
}

function updateTreatmentList(element, treatments) {
    element.innerHTML = '';
    treatments.forEach(treatment => {
        const li = document.createElement('li');
        li.textContent = treatment;
        element.appendChild(li);
    });
}

function updatePredictionBreakdown(predictions) {
    predictionsList.innerHTML = '';
    
    // Sort predictions by confidence
    const sortedPredictions = Object.entries(predictions).sort((a, b) => b[1] - a[1]);
    
    sortedPredictions.forEach(([disease, confidence]) => {
        const predictionItem = document.createElement('div');
        predictionItem.className = 'prediction-item';
        
        const label = document.createElement('div');
        label.className = 'prediction-label';
        
        const diseaseName = disease.replace('_', ' ').replace(/\b\w/g, l => l.toUpperCase());
        const confidencePercent = Math.round(confidence * 100);
        
        label.innerHTML = `
            <span>${diseaseName}</span>
            <span>${confidencePercent}%</span>
        `;
        
        const bar = document.createElement('div');
        bar.className = 'prediction-bar';
        
        const fill = document.createElement('div');
        fill.className = 'prediction-fill';
        fill.style.width = '0%';
        
        bar.appendChild(fill);
        predictionItem.appendChild(label);
        predictionItem.appendChild(bar);
        predictionsList.appendChild(predictionItem);
        
        // Animate the bar
        setTimeout(() => {
            fill.style.width = `${confidencePercent}%`;
        }, 100);
    });
}

// Tab switching function
function switchTab(tabName) {
    // Remove active class from all tabs and panels
    tabButtons.forEach(btn => btn.classList.remove('active'));
    tabPanels.forEach(panel => panel.classList.remove('active'));
    
    // Add active class to selected tab and panel
    document.querySelector(`[data-tab="${tabName}"]`).classList.add('active');
    document.getElementById(`${tabName}Tab`).classList.add('active');
}

// Section display functions
function showSection(section) {
    // Hide all sections
    document.querySelector('.upload-section').style.display = 'none';
    imagePreview.style.display = 'none';
    loadingSection.style.display = 'none';
    resultsSection.style.display = 'none';
    
    // Show upload area by default
    document.querySelector('.upload-section').style.display = 'block';
    
    switch (section) {
        case 'preview':
            imagePreview.style.display = 'block';
            break;
        case 'loading':
            loadingSection.style.display = 'block';
            break;
        case 'results':
            resultsSection.style.display = 'block';
            break;
        default:
            // Upload section is already shown
            break;
    }
}

function resetToUploadState() {
    selectedFile = null;
    currentResults = null;
    imageInput.value = '';
    previewImg.src = '';
    showSection('upload');
    
    // Reset to first tab
    switchTab('organic');
}

// Error handling
function showError(message) {
    errorMessage.textContent = message;
    errorModal.style.display = 'flex';
}

function closeModal() {
    errorModal.style.display = 'none';
}

// Report download function
function downloadReport() {
    if (!currentResults) {
        showError('No results to download.');
        return;
    }
    
    const report = generateTextReport(currentResults);
    const blob = new Blob([report], { type: 'text/plain' });
    const url = URL.createObjectURL(blob);
    
    const a = document.createElement('a');
    a.href = url;
    a.download = `plant-disease-report-${new Date().toISOString().split('T')[0]}.txt`;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
}

function generateTextReport(results) {
    const date = new Date().toLocaleDateString();
    const confidence = Math.round(results.confidence * 100);
    
    let report = `PLANT DISEASE DETECTION REPORT\n`;
    report += `Generated on: ${date}\n`;
    report += `======================================\n\n`;
    
    report += `DIAGNOSIS:\n`;
    report += `Disease: ${results.disease_info.name}\n`;
    report += `Confidence: ${confidence}%\n`;
    report += `Description: ${results.disease_info.description}\n\n`;
    
    report += `ORGANIC TREATMENTS:\n`;
    results.disease_info.organic_treatments.forEach((treatment, index) => {
        report += `${index + 1}. ${treatment}\n`;
    });
    report += `\n`;
    
    report += `CHEMICAL TREATMENTS:\n`;
    results.disease_info.chemical_treatments.forEach((treatment, index) => {
        report += `${index + 1}. ${treatment}\n`;
    });
    report += `\n`;
    
    report += `PREVENTION TIPS:\n`;
    results.disease_info.prevention_tips.forEach((tip, index) => {
        report += `${index + 1}. ${tip}\n`;
    });
    report += `\n`;
    
    report += `PREDICTION BREAKDOWN:\n`;
    Object.entries(results.all_predictions).forEach(([disease, confidence]) => {
        const diseaseName = disease.replace('_', ' ').replace(/\b\w/g, l => l.toUpperCase());
        const confidencePercent = Math.round(confidence * 100);
        report += `${diseaseName}: ${confidencePercent}%\n`;
    });
    
    report += `\n======================================\n`;
    report += `This report was generated by AI and should be used as a guide only.\n`;
    report += `Please consult with agricultural experts for professional advice.\n`;
    
    return report;
}

// Utility functions
function capitalizeWords(str) {
    return str.replace(/\b\w/g, l => l.toUpperCase());
}

// Close modal when clicking outside
window.addEventListener('click', function(event) {
    if (event.target === errorModal) {
        closeModal();
    }
});

// Keyboard navigation
document.addEventListener('keydown', function(event) {
    if (event.key === 'Escape') {
        closeModal();
    }
});