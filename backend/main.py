"""
LeafGuard AI — FastAPI Backend
Main application with inference, treatment, and analysis endpoints.
"""

import io
import os
import sys
import time
import base64
import uuid
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional

import numpy as np
import torch
from PIL import Image

from fastapi import FastAPI, File, UploadFile, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

# Add paths
sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "ml"))

from treatment_engine import get_treatment, get_healthy_tips, get_severity_level
from dataset import IMAGENET_MEAN, IMAGENET_STD, IMG_SIZE
from model import build_model
from classes import NUM_CLASSES


# ── App Configuration ────────────────────────────────────────────
app = FastAPI(
    title="LeafGuard AI",
    description="Intelligent Plant Disease Detection API — Detect diseases, estimate severity, and get treatment recommendations from leaf images.",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Response Models ──────────────────────────────────────────────
class PredictionResult(BaseModel):
    class_id: int
    class_name: str
    crop: str
    disease: Optional[str]
    is_healthy: bool
    confidence: float


class AnalysisResponse(BaseModel):
    request_id: str
    timestamp: str
    prediction: PredictionResult
    top5: List[PredictionResult]
    severity_score: Optional[float]
    severity_level: Optional[str]
    is_confident: bool
    latency_ms: float
    gradcam_base64: Optional[str]


class TreatmentResponse(BaseModel):
    disease: str
    description: str
    severity_score: float
    severity_level: str
    severity_assessment: str
    urgency: str
    spread_risk: str
    priority_action: str
    organic_remedies: List[str]
    chemical_treatments: Optional[List[str]]
    prevention_tips: List[str]


# ── Disease Classes (inline for demo mode) ───────────────────────
DISEASE_CLASSES = {
    0:  {"name": "Apple — Apple Scab",              "crop": "Apple",      "disease": "Apple Scab",              "is_healthy": False},
    1:  {"name": "Apple — Black Rot",               "crop": "Apple",      "disease": "Black Rot",               "is_healthy": False},
    2:  {"name": "Apple — Cedar Apple Rust",         "crop": "Apple",      "disease": "Cedar Apple Rust",        "is_healthy": False},
    3:  {"name": "Apple — Healthy",                  "crop": "Apple",      "disease": None,                      "is_healthy": True},
    4:  {"name": "Blueberry — Healthy",              "crop": "Blueberry",  "disease": None,                      "is_healthy": True},
    5:  {"name": "Cherry — Powdery Mildew",          "crop": "Cherry",     "disease": "Powdery Mildew",          "is_healthy": False},
    6:  {"name": "Cherry — Healthy",                 "crop": "Cherry",     "disease": None,                      "is_healthy": True},
    7:  {"name": "Corn — Cercospora Leaf Spot",      "crop": "Corn",       "disease": "Cercospora Leaf Spot",    "is_healthy": False},
    8:  {"name": "Corn — Common Rust",               "crop": "Corn",       "disease": "Common Rust",             "is_healthy": False},
    9:  {"name": "Corn — Northern Leaf Blight",      "crop": "Corn",       "disease": "Northern Leaf Blight",    "is_healthy": False},
    10: {"name": "Corn — Healthy",                   "crop": "Corn",       "disease": None,                      "is_healthy": True},
    11: {"name": "Grape — Black Rot",                "crop": "Grape",      "disease": "Black Rot",               "is_healthy": False},
    12: {"name": "Grape — Esca (Black Measles)",     "crop": "Grape",      "disease": "Esca (Black Measles)",    "is_healthy": False},
    13: {"name": "Grape — Leaf Blight",              "crop": "Grape",      "disease": "Leaf Blight",             "is_healthy": False},
    14: {"name": "Grape — Healthy",                  "crop": "Grape",      "disease": None,                      "is_healthy": True},
    15: {"name": "Orange — Citrus Greening",         "crop": "Orange",     "disease": "Huanglongbing",           "is_healthy": False},
    16: {"name": "Peach — Bacterial Spot",           "crop": "Peach",      "disease": "Bacterial Spot",          "is_healthy": False},
    17: {"name": "Peach — Healthy",                  "crop": "Peach",      "disease": None,                      "is_healthy": True},
    18: {"name": "Pepper — Bacterial Spot",          "crop": "Pepper",     "disease": "Bacterial Spot",          "is_healthy": False},
    19: {"name": "Pepper — Healthy",                 "crop": "Pepper",     "disease": None,                      "is_healthy": True},
    20: {"name": "Potato — Early Blight",            "crop": "Potato",     "disease": "Early Blight",            "is_healthy": False},
    21: {"name": "Potato — Late Blight",             "crop": "Potato",     "disease": "Late Blight",             "is_healthy": False},
    22: {"name": "Potato — Healthy",                 "crop": "Potato",     "disease": None,                      "is_healthy": True},
    23: {"name": "Raspberry — Healthy",              "crop": "Raspberry",  "disease": None,                      "is_healthy": True},
    24: {"name": "Soybean — Healthy",                "crop": "Soybean",    "disease": None,                      "is_healthy": True},
    25: {"name": "Squash — Powdery Mildew",          "crop": "Squash",     "disease": "Powdery Mildew",          "is_healthy": False},
    26: {"name": "Strawberry — Leaf Scorch",         "crop": "Strawberry", "disease": "Leaf Scorch",             "is_healthy": False},
    27: {"name": "Strawberry — Healthy",             "crop": "Strawberry", "disease": None,                      "is_healthy": True},
    28: {"name": "Tomato — Bacterial Spot",          "crop": "Tomato",     "disease": "Bacterial Spot",          "is_healthy": False},
    29: {"name": "Tomato — Early Blight",            "crop": "Tomato",     "disease": "Early Blight",            "is_healthy": False},
    30: {"name": "Tomato — Late Blight",             "crop": "Tomato",     "disease": "Late Blight",             "is_healthy": False},
    31: {"name": "Tomato — Leaf Mold",               "crop": "Tomato",     "disease": "Leaf Mold",               "is_healthy": False},
    32: {"name": "Tomato — Septoria Leaf Spot",      "crop": "Tomato",     "disease": "Septoria Leaf Spot",      "is_healthy": False},
    33: {"name": "Tomato — Spider Mites",            "crop": "Tomato",     "disease": "Spider Mites",            "is_healthy": False},
    34: {"name": "Tomato — Target Spot",             "crop": "Tomato",     "disease": "Target Spot",             "is_healthy": False},
    35: {"name": "Tomato — Yellow Leaf Curl Virus",  "crop": "Tomato",     "disease": "Yellow Leaf Curl Virus",  "is_healthy": False},
    36: {"name": "Tomato — Mosaic Virus",            "crop": "Tomato",     "disease": "Mosaic Virus",            "is_healthy": False},
    37: {"name": "Tomato — Healthy",                 "crop": "Tomato",     "disease": None,                      "is_healthy": True},
}


# ── Inference Engine ─────────────────────────────────────────────
class PyTorchInferenceEngine:
    """
    Real PyTorch inference engine using the trained model.
    """
    
    def __init__(self, checkpoint_path: str = "../checkpoints/best_model.pt"):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.img_size = IMG_SIZE
        
        print(f"[Engine] Initializing PyTorch on {self.device}...")
        try:
            self.model = build_model(num_classes=NUM_CLASSES, backbone="tf_efficientnetv2_s", pretrained=False)
            checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
            self.model.load_state_dict(checkpoint["model_state_dict"])
            self.model.to(self.device)
            self.model.eval()
            self.model_loaded = True
            print(f"[Engine] Successfully loaded model from {checkpoint_path}")
        except Exception as e:
            print(f"[Engine] Failed to load model: {e}")
            self.model_loaded = False
    
    def preprocess(self, image: Image.Image) -> torch.Tensor:
        """Preprocess image matching the training pipeline."""
        img = image.resize((self.img_size, self.img_size), Image.Resampling.BILINEAR)
        img_np = np.array(img).astype(np.float32) / 255.0
        
        mean = np.array(IMAGENET_MEAN, dtype=np.float32)
        std = np.array(IMAGENET_STD, dtype=np.float32)
        img_np = (img_np - mean) / std
        
        img_np = img_np.transpose(2, 0, 1)  # HWC to CHW
        tensor = torch.tensor(img_np, dtype=torch.float32).unsqueeze(0)
        return tensor.to(self.device)
    
    def predict(self, image_array: np.ndarray) -> Dict:
        """Run inference on a single image array."""
        t_start = time.perf_counter()
        
        # Convert numpy array back to PIL Image for preprocessing
        image = Image.fromarray(image_array)
        input_tensor = self.preprocess(image)
        
        with torch.no_grad():
            outputs = self.model(input_tensor)
            
        probs = outputs["probabilities"][0].cpu().numpy()
        severity = outputs["severity"][0].item() if "severity" in outputs else 0.0
        
        # Top-5 predictions
        top5_idx = np.argsort(probs)[::-1][:5]
        top5 = []
        for idx in top5_idx:
            cls_info = DISEASE_CLASSES[int(idx)]
            top5.append({
                "class_id": int(idx),
                "class_name": cls_info["name"],
                "crop": cls_info["crop"],
                "disease": cls_info["disease"],
                "is_healthy": cls_info["is_healthy"],
                "confidence": float(probs[idx]),
            })
            
        predicted_class = top5[0]["class_id"]
        confidence = float(probs[predicted_class])
        latency_ms = (time.perf_counter() - t_start) * 1000
        
        result = {
            "prediction": top5[0],
            "top5": top5,
            "severity_score": float(severity * 100),
            "confidence": confidence,
            "is_confident": confidence >= 0.65,
            "latency_ms": round(latency_ms, 2),
        }
        
        return result


# ── Initialize Engine ────────────────────────────────────────────
engine = PyTorchInferenceEngine()

# ── In-memory history storage ────────────────────────────────────
analysis_history: List[Dict] = []


# ── Routes ───────────────────────────────────────────────────────

@app.get("/", tags=["Health"])
async def root():
    """API health check."""
    return {
        "service": "LeafGuard AI",
        "version": "1.0.0",
        "status": "operational",
        "model_loaded": engine.model_loaded,
        "supported_crops": sorted(set(v["crop"] for v in DISEASE_CLASSES.values())),
        "total_classes": len(DISEASE_CLASSES),
    }


@app.post("/api/analyze", tags=["Analysis"])
async def analyze_image(
    file: UploadFile = File(..., description="Leaf image to analyze"),
    include_gradcam: bool = Query(True, description="Include Grad-CAM visualization"),
    include_treatment: bool = Query(True, description="Include treatment recommendations"),
):
    """
    Analyze a leaf image for disease detection.
    
    Upload a clear photo of a plant leaf and receive:
    - Disease classification with confidence scores
    - Severity estimation
    - Grad-CAM visualization (what the model sees)
    - Treatment recommendations
    """
    # Validate file
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(400, "File must be an image (JPEG, PNG, etc.)")
    
    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")
        image_array = np.array(image)
    except Exception as e:
        raise HTTPException(400, f"Could not process image: {str(e)}")
    
    # Run inference
    result = engine.predict(image_array)
    
    request_id = str(uuid.uuid4())[:8]
    timestamp = datetime.utcnow().isoformat()
    
    response = {
        "request_id": request_id,
        "timestamp": timestamp,
        "image_size": f"{image.width}x{image.height}",
        "prediction": result["prediction"],
        "top5": result["top5"],
        "severity_score": result["severity_score"],
        "severity_level": get_severity_level(result["severity_score"]) if result["severity_score"] > 0 else "healthy",
        "is_confident": result["is_confident"],
        "latency_ms": result["latency_ms"],
    }
    
    # Add treatment if requested and disease detected
    if include_treatment:
        pred = result["prediction"]
        if pred["is_healthy"]:
            response["treatment"] = get_healthy_tips(pred["crop"])
        elif pred["disease"]:
            response["treatment"] = get_treatment(
                pred["disease"], result["severity_score"]
            )
    
    # Store in history
    analysis_history.append({
        "request_id": request_id,
        "timestamp": timestamp,
        "prediction": result["prediction"]["class_name"],
        "confidence": result["confidence"],
        "severity": result["severity_score"],
    })
    
    return response


@app.get("/api/treatment/{disease_name}", tags=["Treatment"])
async def get_treatment_info(
    disease_name: str,
    severity: float = Query(50.0, ge=0, le=100, description="Severity score (0-100)"),
    include_chemical: bool = Query(True, description="Include chemical treatments"),
):
    """Get detailed treatment recommendations for a specific disease."""
    result = get_treatment(disease_name, severity, include_chemical)
    if result.get("status") == "no_data":
        raise HTTPException(404, result["message"])
    return result


@app.get("/api/diseases", tags=["Reference"])
async def list_diseases():
    """List all supported disease classes."""
    diseases = []
    for idx, info in DISEASE_CLASSES.items():
        diseases.append({
            "class_id": idx,
            "name": info["name"],
            "crop": info["crop"],
            "disease": info["disease"],
            "is_healthy": info["is_healthy"],
        })
    return {"total": len(diseases), "diseases": diseases}


@app.get("/api/crops", tags=["Reference"])
async def list_crops():
    """List all supported crop species."""
    crops = {}
    for info in DISEASE_CLASSES.values():
        crop = info["crop"]
        if crop not in crops:
            crops[crop] = {"healthy_class": None, "diseases": []}
        if info["is_healthy"]:
            crops[crop]["healthy_class"] = info["name"]
        elif info["disease"]:
            crops[crop]["diseases"].append(info["disease"])
    
    return {"total_crops": len(crops), "crops": crops}


@app.get("/api/history", tags=["History"])
async def get_history(limit: int = Query(20, ge=1, le=100)):
    """Get recent analysis history."""
    return {
        "total": len(analysis_history),
        "records": analysis_history[-limit:][::-1],
    }


@app.get("/api/stats", tags=["Statistics"])
async def get_stats():
    """Get system statistics."""
    if not analysis_history:
        return {"total_analyses": 0, "message": "No analyses performed yet."}
    
    confidences = [r["confidence"] for r in analysis_history]
    severities = [r["severity"] for r in analysis_history if r["severity"] > 0]
    
    return {
        "total_analyses": len(analysis_history),
        "avg_confidence": round(np.mean(confidences), 4),
        "avg_severity": round(np.mean(severities), 1) if severities else 0,
        "most_common_diseases": _get_top_diseases(),
    }


def _get_top_diseases() -> List[Dict]:
    """Get most frequently detected diseases."""
    from collections import Counter
    counts = Counter(r["prediction"] for r in analysis_history)
    return [
        {"disease": name, "count": count}
        for name, count in counts.most_common(5)
    ]


# ── Static Files (Frontend) ──────────────────────────────────────
# Mount the React build directory (after it's built in the Dockerfile)
try:
    app.mount("/", StaticFiles(directory="static", html=True), name="static")
except Exception as e:
    print(f"[Backend] Warning: Static files directory not found. Frontend will not be served locally. Error: {e}")

# ── Run ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    # Port 7860 is required for Hugging Face Spaces
    uvicorn.run(app, host="0.0.0.0", port=7860)
