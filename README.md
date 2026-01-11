# AI vs Human Art Detector

A deep learning image classifier that distinguishes between AI-generated and human-made artwork using transfer learning with MobileNetV2.

## Overview

This project uses a convolutional neural network to classify images as either AI-generated or created by humans. The model achieves 76.71% accuracy on unseen test data.

## Dataset

- **Source**: Kaggle AI vs Human Art Dataset
- **Total Images**: Approx. 970 images
- **Classes**: AI-generated images, Human-made art

## Model Architecture

- **Base Model**: MobileNetV2 (pre-trained on ImageNet, frozen)
- **Custom Layers**: 
  - GlobalAveragePooling2D
  - Dense(128, activation='relu')
  - Dropout(0.5)
  - Dense(1, activation='sigmoid')
- **Optimizer**: Stochastic Gradient Descent (learning_rate=0.01)
- **Loss Function**: Binary Crossentropy

## Results

- **Training Accuracy**: 76.14%
- **Validation Accuracy**: 76.55%
- **Test Accuracy**: 76.71%

The model demonstrates consistent performance across all datasets, indicating good generalization to unseen images.

## Installation & Usage

### Prerequisites
- Python 3.10+
- pip

### Setup

1. Clone the repository:
```bash
git clone https://github.com/YOUR_USERNAME/ai-art-detector.git
cd ai-art-detector
```

2. Create and activate virtual environment:
```bash
python -m venv venv
# Windows:
venv\Scripts\activate
# Mac/Linux:
source venv/bin/activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

### Running the Project

1. **Split the dataset**:
```bash
python src/split_data.py
```

2. **Train the model**:
```bash
python src/train.py
```

3. **Evaluate the model**:
```bash
python src/test.py
```

## Technologies Used

- **TensorFlow/Keras**: Deep learning framework
- **MobileNetV2**: Pre-trained CNN for transfer learning
- **Python**: Programming language
- **NumPy**: Numerical computing
- **Matplotlib**: Visualization
