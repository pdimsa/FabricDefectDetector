import uvicorn
from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import io

app = FastAPI()

# Enable CORS for Flutter app
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Configuration
MODEL_PATH = "best_hybrid_model.pth" # Ensure this file is present or path is correct
IMG_SIZE = 128
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Model Definition (Must match training structure)
def get_model():
    model = models.resnet18(pretrained=False) # We load weights, so pretrained=False structure
    num_ftrs = model.fc.in_features
    # Our model was trained with 1 output neuron
    model.fc = nn.Linear(num_ftrs, 1)
    return model

model = get_model()

# Load Weights
try:
    # map_location ensures it loads on CPU if CUDA not available
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.to(DEVICE)
    model.eval()
    print("Model loaded successfully!")
except Exception as e:
    print(f"Error loading model: {e}")
    print("Ensure 'best_hybrid_model.pth' is in the same directory.")

# Preprocessing
transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
])

@app.get("/")
def home():
    return {"message": "Fabric Defect Detection API is running"}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    try:
        # Read image
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert('RGB')
        
        # Preprocess
        input_tensor = transform(image).unsqueeze(0).to(DEVICE)
        
        # Inference
        with torch.no_grad():
            output = model(input_tensor)
            probability = torch.sigmoid(output).item()
            
        prediction = "Defect" if probability > 0.5 else "Normal"
        confidence = probability if probability > 0.5 else 1 - probability
        
        return {
            "prediction": prediction,
            "confidence": f"{confidence * 100:.2f}%",
            "probability": probability
        }
        
    except Exception as e:
        return {"error": str(e)}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
