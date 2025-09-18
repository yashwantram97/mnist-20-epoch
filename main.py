import base64
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from PIL import Image
import io
import torch
import torch.nn as nn
from torchvision import transforms
import torch.nn.functional as F
from mangum import Mangum

# 1. FastAPI App Initialization
app = FastAPI()

def load_model(filepath, model_class, device='cpu'):
    """
    Load a saved model from file
    """
    # Load the saved dictionary
    checkpoint = torch.load(filepath, map_location=device)
    
    # Create model instance
    model = model_class().to(device)
    
    # Load the state dictionary
    model.load_state_dict(checkpoint['model_state_dict'])
    
    # Set to evaluation mode
    model.eval()
    
    return model

# 2. Pydantic model for receiving image data from the frontend
class ImageData(BaseModel):
    image_data: str

class Net(nn.Module):
    #This defines the structure of the NN.
    def __init__(self):
        super(Net, self).__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(1, 12, 3, padding=1),
            nn.BatchNorm2d(12),
            nn.ReLU(), # 28x28x12
            nn.Conv2d(12, 12, 3, padding=1),
            nn.BatchNorm2d(12),
            nn.ReLU(), # 28x28x12
            nn.MaxPool2d(2,2) # 14x14x12
        )

        self.conv2 = nn.Sequential(
            nn.Conv2d(12, 24, 3, padding=1),
            nn.BatchNorm2d(24),
            nn.ReLU(), # 14x14x24
            nn.Conv2d(24, 24, 3, padding=1),
            nn.BatchNorm2d(24),
            nn.ReLU(), # 14x14x24
            nn.MaxPool2d(2,2) # 7x7x24
        )

        self.conv3 = nn.Sequential(
            nn.Conv2d(24, 12, 1),
            nn.BatchNorm2d(12),
            nn.ReLU(), # 7x7x12
            nn.Conv2d(12, 12, 3, padding=1),
            nn.BatchNorm2d(12),
            nn.ReLU(), # 7x7x12
            nn.Conv2d(12, 12, 3, padding=1) # 7x7x12
        )

        self.fc = nn.Sequential(
            nn.Linear(7*7*12, 12),
            nn.ReLU(),
            nn.Linear(12, 10)
        )

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x 

app.model = load_model('./saved_models/mnist_model.pt', Net)

# 3. HTML, CSS, and JavaScript for the frontend
# This is all served as a single string from the root endpoint.
html_content = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Digit Recognizer</title>
    <style>
        :root {
            --background-color: #121212;
            --surface-color: #1e1e1e;
            --primary-text-color: #e0e0e0;
            --border-color: #333;
            --accent-color: #007BFF;
            --accent-hover-color: #0056b3;
            --success-color: #4CAF50;
        }
        body {
            background-color: var(--background-color);
            color: var(--primary-text-color);
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
            display: flex;
            justify-content: center;
            align-items: center;
            min-height: 100vh;
            margin: 0;
            padding: 1rem;
            box-sizing: border-box;
        }
        .container {
            display: flex;
            flex-direction: column;
            align-items: center;
            gap: 1.25rem;
            padding: 1.5rem;
            border: 1px solid var(--border-color);
            border-radius: 12px;
            background-color: var(--surface-color);
            box-shadow: 0 8px 32px rgba(0, 0, 0, 0.3);
            width: 100%;
            max-width: 500px;
        }
        #prediction-bar {
            display: flex;
            flex-wrap: wrap;
            justify-content: center;
            gap: 0.625rem;
        }
        .box {
            width: 38px;
            height: 38px;
            border: 2px solid var(--border-color);
            display: flex;
            justify-content: center;
            align-items: center;
            font-size: 1.1rem;
            font-weight: bold;
            border-radius: 6px;
            transition: all 0.3s ease;
        }
        .highlight {
            background-color: var(--success-color);
            color: white;
            border-color: var(--success-color);
            transform: scale(1.1);
        }
        #drawing-canvas {
            background-color: black;
            border: 2px solid #555;
            border-radius: 8px;
            cursor: crosshair;
            width: 100%;
            height: auto;
            aspect-ratio: 1 / 1;
        }
        .buttons {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 1rem;
            width: 100%;
        }
        button {
            padding: 0.75rem 1rem;
            font-size: 1rem;
            font-weight: 500;
            border: none;
            border-radius: 6px;
            cursor: pointer;
            transition: background-color 0.2s;
            background-color: var(--accent-color);
            color: white;
        }
        button:hover {
            background-color: var(--accent-hover-color);
        }
        button:disabled {
            background-color: #555;
            cursor: not-allowed;
        }
        #clear-button {
            background-color: #6c757d;
        }
        #clear-button:hover {
            background-color: #5a6268;
        }
    </style>
</head>
<body>
    <div class="container">
        <div id="prediction-bar">
            <div id="box-0" class="box">0</div>
            <div id="box-1" class="box">1</div>
            <div id="box-2" class="box">2</div>
            <div id="box-3" class="box">3</div>
            <div id="box-4" class="box">4</div>
            <div id="box-5" class="box">5</div>
            <div id="box-6" class="box">6</div>
            <div id="box-7" class="box">7</div>
            <div id="box-8" class="box">8</div>
            <div id="box-9" class="box">9</div>
        </div>
        <canvas id="drawing-canvas" width="300" height="300"></canvas>
        <div class="buttons">
             <button id="predict-button">Predict</button>
             <button id="clear-button">Clear</button>
        </div>
    </div>

    <script>
        document.addEventListener('DOMContentLoaded', () => {
            const canvas = document.getElementById('drawing-canvas');
            const ctx = canvas.getContext('2d');
            const predictButton = document.getElementById('predict-button');
            const clearButton = document.getElementById('clear-button');
            const predictionBoxes = document.querySelectorAll('.box');

            let drawing = false;

            // --- ✨ FIX STARTS HERE ✨ ---
            // These functions now scale the coordinates correctly.
            function getMousePos(canvasDom, mouseEvent) {
                const rect = canvasDom.getBoundingClientRect();
                const scaleX = canvasDom.width / rect.width;    // Relationship between internal and display size
                const scaleY = canvasDom.height / rect.height;
                return {
                    x: (mouseEvent.clientX - rect.left) * scaleX,
                    y: (mouseEvent.clientY - rect.top) * scaleY
                };
            }

            function getTouchPos(canvasDom, touchEvent) {
                const rect = canvasDom.getBoundingClientRect();
                const scaleX = canvasDom.width / rect.width;
                const scaleY = canvasDom.height / rect.height;
                return {
                    x: (touchEvent.touches[0].clientX - rect.left) * scaleX,
                    y: (touchEvent.touches[0].clientY - rect.top) * scaleY
                };
            }
            // --- ✨ FIX ENDS HERE ✨ ---
            
            function draw(pos) {
                ctx.lineWidth = 15;
                ctx.lineCap = 'round';
                ctx.strokeStyle = 'white';
                ctx.lineTo(pos.x, pos.y);
                ctx.stroke();
                ctx.beginPath();
                ctx.moveTo(pos.x, pos.y);
            }

            function clearCanvas() {
                ctx.fillStyle = 'black';
                ctx.fillRect(0, 0, canvas.width, canvas.height);
            }
            clearCanvas();

            // --- Event Listeners for Drawing (Mouse) ---
            canvas.addEventListener('mousedown', (e) => {
                drawing = true;
                const pos = getMousePos(canvas, e);
                ctx.beginPath();
                ctx.moveTo(pos.x, pos.y);
            });
            canvas.addEventListener('mouseup', () => { drawing = false; });
            canvas.addEventListener('mousemove', (e) => {
                if (!drawing) return;
                draw(getMousePos(canvas, e));
            });
            canvas.addEventListener('mouseout', () => { drawing = false; });
            
            // --- Event Listeners for Drawing (Touch) ---
            canvas.addEventListener('touchstart', (e) => {
                e.preventDefault();
                drawing = true;
                const pos = getTouchPos(canvas, e);
                ctx.beginPath();
                ctx.moveTo(pos.x, pos.y);
            });
            canvas.addEventListener('touchend', (e) => {
                e.preventDefault();
                drawing = false;
            });
            canvas.addEventListener('touchmove', (e) => {
                if (!drawing) return;
                e.preventDefault();
                draw(getTouchPos(canvas, e));
            });

            clearButton.addEventListener('click', () => {
                clearCanvas();
                predictionBoxes.forEach(box => box.classList.remove('highlight'));
            });

            predictButton.addEventListener('click', async () => {
                const imageDataURL = canvas.toDataURL('image/png');
                predictButton.textContent = 'Predicting...';
                predictButton.disabled = true;

                try {
                    const response = await fetch('/predict', {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify({ image_data: imageDataURL }),
                    });
                    
                    if (!response.ok) throw new Error(`HTTP error! status: ${response.status}`);

                    const result = await response.json();
                    const prediction = result.prediction;

                    predictionBoxes.forEach(box => box.classList.remove('highlight'));
                    
                    const highlightedBox = document.getElementById(`box-${prediction}`);
                    if(highlightedBox) highlightedBox.classList.add('highlight');

                } catch (error) {
                    console.error("Error during prediction:", error);
                    alert("Could not get a prediction. Please check the console.");
                } finally {
                    predictButton.textContent = 'Predict';
                    predictButton.disabled = false;
                }
            });
        });
    </script>
</body>
</html>
"""

# 4. FastAPI Endpoints

@app.get("/", response_class=HTMLResponse)
async def read_root():
    """Serves the main HTML page."""
    return HTMLResponse(content=html_content)

def preprocess_single_image(image):
    """
    Preprocess a single image for inference
    """
    transform = transforms.Compose([
        transforms.Resize((28, 28)),  # Ensure correct size
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))  # Same normalization as training
    ])
    
    
    # Apply transforms
    image_tensor = transform(image).unsqueeze(0)  # Add batch dimension    
    return image_tensor

def predict_single_image(model, image_tensor):
    """
    Make prediction on a single image tensor
    """
    model.eval()
    
    with torch.no_grad():
        # Get prediction
        output = model(image_tensor)
        
        # Apply softmax to get probabilities
        probabilities = F.softmax(output, dim=1)
        
        predicted_class = probabilities.argmax(dim=1).item()
        # confidence = probabilities[0][predicted_class].item()
            
    return int(predicted_class)


@app.post("/predict")
async def predict(image_data: ImageData):
    """
    Receives image data, processes it (mocked here), and returns a prediction.
    In a real application, you would decode the base64 string and pass the
    image to a machine learning model.
    """
    # The image_data.image_data is a Base64 encoded string like "data:image/png;base64,iVBORw0KGgo..."
    # We are not using it here since we are just mocking the prediction.
    # If you had a model, you would decode it and process it.
    
    # Example of how you *could* save the file if needed:
    header, encoded = image_data.image_data.split(",", 1)
    data = base64.b64decode(encoded)
    image = Image.open(io.BytesIO(data))

    background = Image.new("RGB", image.size, (255, 255, 255))
    background.paste(image, mask=image.split()[3])

    grayscale_image = background.convert('L')
    resized_image = grayscale_image.resize((28, 28), Image.Resampling.LANCZOS)

    preprocessed_image = preprocess_single_image(resized_image)
    prediction = predict_single_image(app.model, preprocessed_image)
    
    return {"prediction": prediction}

handler = Mangum(app)