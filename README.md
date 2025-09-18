# MNIST Digit Recognition with CNN

A comprehensive implementation of a Convolutional Neural Network for MNIST digit recognition, featuring both a Jupyter notebook for training and a FastAPI web application for inference.

## 🎯 Project Overview

This project implements a lightweight CNN architecture that achieves **99.62% test accuracy** on the MNIST dataset in just 20 epochs with only **20,849 parameters**. The model is deployed as both a local FastAPI application and an AWS Lambda function.

## 📊 Model Architecture

### Network Structure
The CNN architecture consists of three convolutional blocks followed by a fully connected layer:

```
Conv Block 1: 1 → 13 → 13 channels (28x28 → 14x14)
Conv Block 2: 13 → 26 → 26 channels (14x14 → 7x7)  
Conv Block 3: 26 → 13 → 13 channels (7x7 → 7x7)
FC Layer: 637 → 10 (classification)
```

### Model Parameters
- **Total Parameters**: 20,849
- **Trainable Parameters**: 20,849 (before freezing)
- **Model Size**: Lightweight and efficient for edge deployment

### Layer Details
```python
class Net(nn.Module):
    def __init__(self):
        super(Net, self).__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(1, 13, 3, padding=1),     # 1×28×28 → 13×28×28
            nn.BatchNorm2d(13),
            nn.ReLU(),
            nn.Conv2d(13, 13, 3, padding=1),    # 13×28×28 → 13×28×28
            nn.BatchNorm2d(13),
            nn.ReLU(),
            nn.MaxPool2d(2,2)                   # 13×28×28 → 13×14×14
        )

        self.conv2 = nn.Sequential(
            nn.Conv2d(13, 26, 3, padding=1),    # 13×14×14 → 26×14×14
            nn.BatchNorm2d(26),
            nn.ReLU(),
            nn.Conv2d(26, 26, 3, padding=1),    # 26×14×14 → 26×14×14
            nn.BatchNorm2d(26),
            nn.ReLU(),
            nn.MaxPool2d(2,2)                   # 26×14×14 → 26×7×7
        )

        self.conv3 = nn.Sequential(
            nn.Conv2d(26, 13, 1),               # 26×7×7 → 13×7×7
            nn.BatchNorm2d(13),
            nn.ReLU(),
            nn.Conv2d(13, 13, 3, padding=1),    # 13×7×7 → 13×7×7
            nn.BatchNorm2d(13),
            nn.ReLU(),
            nn.Conv2d(13, 13, 3, padding=1)     # 13×7×7 → 13×7×7
        )

        self.fc = nn.Sequential(
            nn.Linear(7*7*13, 10),              # 637 → 10
        )
```

### Best practices followed:
- Max pooling as away as possible from the final FC layers
- Max pooling used after proper intervels
- No Relu after last convolution

## Receptive field calculation:

### Achieved the Receptive Field of 32 in 7 layers (6 conv + 1 FC)
![receptive-field-calculation](./assests/rf-calculation.png)

## 📈 Training Configuration

### Dataset Split
- **Training Set**: 59,940 images (99.9% of original training data)
- **Validation Set**: 60 images (0.1% of original training data)
- **Test Set**: 10,000 images

### Training Parameters
- **Optimizer**: Adam (lr=0.01)
- **Scheduler**: StepLR (step_size=15, gamma=0.1)
- **Loss Function**: CrossEntropyLoss
- **Batch Size**: 512
- **Epochs**: 20
- **Device**: MPS (Apple Silicon GPU)

### Data Augmentation
```python
train_transforms = transforms.Compose([
    transforms.RandomApply([transforms.CenterCrop(22), ], p=0.1),
    transforms.Resize((28, 28)),
    transforms.RandomRotation((-15., 15.), fill=0),
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,)),
])
```

## 📊 Training Results

### Complete Training Log

| Epoch | Train Loss | Train Accuracy | Test Loss | Test Accuracy | Test Correct/Total |
|-------|------------|---------------|-----------|---------------|-------------------|
| 1     | 0.0299     | 93.20%        | 0.0001    | 98.40%        | 9840/10000        |
| 2     | 0.0541     | 97.72%        | 0.0001    | 98.61%        | 9861/10000        |
| 3     | 0.0038     | 98.06%        | 0.0001    | 99.09%        | 9909/10000        |
| 4     | 0.0057     | 98.42%        | 0.0001    | 98.90%        | 9890/10000        |
| 5     | 0.0012     | 98.65%        | 0.0001    | 98.94%        | 9894/10000        |
| 6     | 0.0008     | 98.68%        | 0.0001    | 98.74%        | 9874/10000        |
| 7     | 0.0131     | 98.77%        | 0.0000    | **99.27%**    | 9927/10000        |
| 8     | 0.0011     | 98.77%        | 0.0001    | 99.00%        | 9900/10000        |
| 9     | 0.0022     | 98.78%        | 0.0001    | 98.89%        | 9889/10000        |
| 10    | 0.0275     | 98.91%        | 0.0000    | 99.22%        | 9922/10000        |
| 11    | 0.0015     | 98.87%        | 0.0000    | 99.26%        | 9926/10000        |
| 12    | 0.0017     | 98.95%        | 0.0000    | **99.40%**    | 9940/10000        |
| 13    | 0.0005     | 99.08%        | 0.0000    | 99.19%        | 9919/10000        |
| 14    | 0.0014     | 99.04%        | 0.0001    | 99.13%        | 9913/10000        |
| 15    | 0.0012     | 99.08%        | 0.0000    | 99.32%        | 9932/10000        |
| 16    | 0.0002     | 99.39%        | 0.0000    | **99.54%**    | 9954/10000        |
| 17    | 0.0005     | 99.46%        | 0.0000    | **99.59%**    | 9959/10000        |
| 18    | 0.0001     | 99.51%        | 0.0000    | **99.62%**    | 9962/10000        |
| 19    | 0.0001     | 99.53%        | 0.0000    | 99.60%        | 9960/10000        |
| 20    | 0.0001     | **99.54%**    | 0.0000    | **99.62%**    | 9962/10000        |


### Performance Highlights
- **Best Test Accuracy**: 99.62% (Epochs 18 & 20)
- **Final Test Accuracy**: 99.62%
- **Final Training Accuracy**: 99.54%
- **Convergence**: Rapid improvement after epoch 15 (learning rate scheduler activation)

### Detailed Training Progress

#### Epoch 1-5: Initial Learning Phase
```
Epoch 1: Train=93.20% → Test=98.40%
Epoch 2: Train=97.72% → Test=98.61%
Epoch 3: Train=98.06% → Test=99.09%
Epoch 4: Train=98.42% → Test=98.90%
Epoch 5: Train=98.65% → Test=98.94%
```

#### Epoch 6-15: Steady Improvement
```
Epoch 6: Train=98.68% → Test=98.74%
Epoch 7: Train=98.77% → Test=99.27%
Epoch 8: Train=98.77% → Test=99.00%
Epoch 9: Train=98.78% → Test=98.89%
Epoch 10: Train=98.91% → Test=99.22%
Epoch 11: Train=98.87% → Test=99.26%
Epoch 12: Train=98.95% → Test=99.40%
Epoch 13: Train=99.08% → Test=99.19%
Epoch 14: Train=99.04% → Test=99.13%
Epoch 15: Train=99.08% → Test=99.32%
```

#### Epoch 16-20: Learning Rate Scheduler Boost
```
Epoch 16: Train=99.39% → Test=99.54% ⭐ (LR Scheduler Effect)
Epoch 17: Train=99.46% → Test=99.59%
Epoch 18: Train=99.51% → Test=99.62% ⭐ (Peak Performance)
Epoch 19: Train=99.53% → Test=99.60%
Epoch 20: Train=99.54% → Test=99.62% ⭐ (Final Performance)
```

## 🚀 Deployment Options

### 1. Local Development Server
```bash
cd local/
pip install -r requirements.txt
python main.py
```
Access at: `http://localhost:8000`

### 2. Demo

![Demo gif](./assests/mnist-app-gif.gif)

### 3. AWS Lambda Deployment
```bash
# Build Docker image
docker build -t mnist-lambda .

# Deploy to AWS Lambda (requires AWS CLI configuration)
```

## 📁 Project Structure

```
mnist-20-epoch/
├── Session5_assignment.ipynb    # Main training notebook
├── main.py                      # AWS Lambda FastAPI app
├── local/
│   ├── main.py                  # Local FastAPI app
│   ├── requirements.txt         # Local dependencies
│   └── Dockerfile              # Local container
├── saved_models/
│   └── mnist_model.pt          # Trained model weights
├── requirements.txt            # Lambda dependencies
├── Dockerfile                  # Lambda container
├── mnist_model.pt             # Model backup
└── README.md                  # This file
```

## 🔧 Dependencies

### Core Dependencies
```
fastapi>=0.116.2     # Web framework
torch>=2.8.0         # Deep learning framework
torchvision>=0.23.0  # Computer vision utilities
Pillow>=11.3.0       # Image processing
mangum>=0.19.0       # ASGI adapter for AWS Lambda
```

### Development Dependencies
```
matplotlib           # Plotting and visualization
tqdm                 # Progress bars
torchsummary         # Model architecture summary
```

## 🎮 Web Interface Features

- **Interactive Drawing Canvas**: Draw digits with mouse or touch
- **Real-time Prediction**: Instant digit recognition
- **Modern UI**: Dark theme with responsive design
- **Cross-platform**: Works on desktop and mobile devices

## 🔬 Model Analysis

### Key Architectural Decisions
1. **Batch Normalization**: Improves training stability and convergence
2. **1x1 Convolution**: Reduces parameters while maintaining performance
3. **MaxPooling**: Provides translation invariance and reduces computation
4. **Single FC Layer**: Minimizes parameters while maintaining accuracy

### Training Insights
- **Fast Convergence**: Achieves 99%+ accuracy by epoch 3
- **Stable Learning**: Consistent performance across epochs
- **Efficient Architecture**: High accuracy with minimal parameters
- **Good Generalization**: Small gap between train and test accuracy

## 🏆 Performance Metrics

- **Parameter Efficiency**: 99.27% accuracy with only 20,849 parameters
- **Training Speed**: ~4 seconds per epoch on MPS
- **Memory Usage**: Lightweight model suitable for edge deployment
- **Inference Speed**: Real-time prediction capability

## 🚀 Quick Start

1. **Clone and Setup**:
   ```bash
   git clone <repository-url>
   cd mnist-20-epoch
   pip install -r requirements.txt
   ```

2. **Run Training** (optional):
   ```bash
   jupyter notebook Session5_assignment.ipynb
   ```

3. **Start Web App**:
   ```bash
   cd local/
   python main.py
   ```

4. **Test the Model**:
   - Open browser to `http://localhost:8000`
   - Draw a digit on the canvas
   - Click "Predict" to see results

## 📝 Model Validation

The model demonstrates excellent generalization with:
- **Test Accuracy**: 99.62%
- **Training Accuracy**: 99.54%
- **No Overfitting**: Small train/test gap (0.08%) indicates good generalization
- **Robust Performance**: Consistent 99.60%+ accuracy in final epochs
- **Learning Rate Scheduler Impact**: Significant improvement after epoch 15

---

*This project demonstrates efficient CNN architecture design for digit recognition, achieving state-of-the-art accuracy with minimal computational requirements.*
