"""
LeafGuard AI — ONNX Export & Inference
Export trained PyTorch model to ONNX format for production deployment.
"""

import torch
import numpy as np
import onnxruntime as ort
from pathlib import Path
from typing import Dict, Optional
from PIL import Image
import cv2

from model import LeafGuardModel, build_model
from dataset import IMAGENET_MEAN, IMAGENET_STD, IMG_SIZE
from classes import NUM_CLASSES, get_class_name, get_crop, is_healthy


def export_to_onnx(
    checkpoint_path: str,
    output_path: str = "models/leafguard.onnx",
    backbone: str = "tf_efficientnetv2_s",
    img_size: int = IMG_SIZE,
    opset_version: int = 17,
):
    """Export trained model to ONNX format."""
    print(f"[Export] Loading checkpoint: {checkpoint_path}")
    
    # Load model
    model = build_model(num_classes=NUM_CLASSES, backbone=backbone, pretrained=False)
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    
    # Dummy input
    dummy_input = torch.randn(1, 3, img_size, img_size)
    
    # Export
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    torch.onnx.export(
        model,
        dummy_input,
        str(output_path),
        opset_version=opset_version,
        input_names=["input"],
        output_names=["logits", "probabilities", "severity"],
        dynamic_axes={
            "input": {0: "batch_size"},
            "logits": {0: "batch_size"},
            "probabilities": {0: "batch_size"},
            "severity": {0: "batch_size"},
        },
    )
    
    # Verify
    import onnx
    onnx_model = onnx.load(str(output_path))
    onnx.checker.check_model(onnx_model)
    
    size_mb = output_path.stat().st_size / (1024 * 1024)
    print(f"[Export] Model exported to: {output_path} ({size_mb:.1f} MB)")


class ONNXInferenceEngine:
    """
    ONNX Runtime inference engine for production deployment.
    Supports CPU and GPU acceleration.
    """

    def __init__(
        self,
        model_path: str,
        device: str = "cpu",
        img_size: int = IMG_SIZE,
    ):
        self.img_size = img_size
        
        # Configure providers
        providers = ["CPUExecutionProvider"]
        if device == "cuda":
            providers.insert(0, "CUDAExecutionProvider")
        
        self.session = ort.InferenceSession(model_path, providers=providers)
        self.input_name = self.session.get_inputs()[0].name
        
        print(f"[ONNX] Loaded model: {model_path}")
        print(f"[ONNX] Providers: {self.session.get_providers()}")

    def preprocess(self, image: np.ndarray) -> np.ndarray:
        """Preprocess image for inference."""
        # Resize
        img = cv2.resize(image, (self.img_size, self.img_size))
        img = img.astype(np.float32) / 255.0
        
        # Normalize
        mean = np.array(IMAGENET_MEAN, dtype=np.float32)
        std = np.array(IMAGENET_STD, dtype=np.float32)
        img = (img - mean) / std
        
        # CHW format + batch dimension
        img = img.transpose(2, 0, 1)
        img = np.expand_dims(img, axis=0)
        
        return img

    def predict(self, image: np.ndarray) -> Dict:
        """
        Run inference on a single image.
        
        Args:
            image: RGB image as numpy array (H, W, 3)
            
        Returns:
            Dictionary with prediction results
        """
        import time
        
        # Preprocess
        input_data = self.preprocess(image)
        
        # Inference
        t_start = time.perf_counter()
        outputs = self.session.run(None, {self.input_name: input_data})
        latency_ms = (time.perf_counter() - t_start) * 1000
        
        logits = outputs[0][0]
        probabilities = outputs[1][0]
        severity = outputs[2][0][0] if len(outputs) > 2 else None
        
        # Top-5 predictions
        top5_idx = np.argsort(probabilities)[::-1][:5]
        top5 = [
            {
                "class_id": int(idx),
                "class_name": get_class_name(idx),
                "crop": get_crop(idx),
                "is_healthy": is_healthy(idx),
                "confidence": float(probabilities[idx]),
            }
            for idx in top5_idx
        ]
        
        predicted_class = top5[0]["class_id"]
        
        result = {
            "prediction": top5[0],
            "top5": top5,
            "severity_score": float(severity * 100) if severity is not None else None,
            "confidence": float(probabilities[predicted_class]),
            "is_confident": float(probabilities[predicted_class]) >= 0.65,
            "latency_ms": round(latency_ms, 2),
        }
        
        return result
