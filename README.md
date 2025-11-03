# Brain Tumor Detection using CNN

A deep learning-based approach to detect brain tumors from MRI images
using a Convolutional Neural Network (CNN). The model processes MRI
scans, performs feature extraction, and classifies images into Tumor or
No Tumor categories, achieving ~88% accuracy in evaluation.

# Features: 
- End-to-end brain tumor classification pipeline - Custom CNN architecture 
- Image preprocessing using OpenCV (CLAHE enhancement for MRI clarity) 
- Model checkpointing & early stopping 
- Detailed performance evaluation (Accuracy, Precision, Recall, F1-Score, AUC,
Confusion Matrix)

# Dataset Structure: 
dataset/ 
    ├── train/ 
    │   ├── Tumor/ 
    │   └── No_Tumor/ 
    └──test/ 
        ├── Tumor/ 
        └── No_Tumor/

# Tech Stack:
 - Python 
 - TensorFlow/Keras 
 - OpenCV 
 - NumPy, Pandas 
 - Matplotlib

# Installation: 
git clone cd brain-tumor-detection 
pip install -r requirements.txt

# requirements.txt: 
tensorflow opencv-python numpy pandas matplotlib
scikit-learn

# Run Training: 
python train.py

# Outputs: 
- best_brain_tumor_model.h5 
- final_best_brain_tumor_model.h5 
- test_metrics.csv - test_predictions.csv

# Results: 
Accuracy ~88% Includes classification report, confusion matrix,ROC curve.

# Future Improvements: 
- Transfer learning (EfficientNet / ResNet) 
- Deploy with Flask / Streamlit 
- Grad-CAM visualization 
- Hyperparameter tuning

# Disclaimer: 
For educational and research purposes only. Not for medical use.

# Author:
Sanjay S
