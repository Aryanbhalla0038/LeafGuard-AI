"""
LeafGuard AI — Grad-CAM Explainability Module
Generates saliency maps showing what the model focuses on.
"""

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
import cv2
from typing import Optional, Tuple


class GradCAM:
    """
    Gradient-weighted Class Activation Mapping (Grad-CAM).
    
    Produces visual explanations for CNN decisions by using
    the gradients flowing into the final convolutional layer.
    """

    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        
        # Register hooks
        self._register_hooks()

    def _register_hooks(self):
        """Register forward and backward hooks on target layer."""
        def forward_hook(module, input, output):
            self.activations = output.detach()

        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()

        self.target_layer.register_forward_hook(forward_hook)
        self.target_layer.register_full_backward_hook(backward_hook)

    def generate(
        self,
        input_tensor: torch.Tensor,
        target_class: Optional[int] = None,
    ) -> np.ndarray:
        """
        Generate Grad-CAM heatmap.
        
        Args:
            input_tensor: Preprocessed input image (1, 3, H, W)
            target_class: Target class index. If None, uses predicted class.
            
        Returns:
            Heatmap as numpy array (H, W) with values in [0, 1]
        """
        self.model.eval()
        
        # Forward pass
        output = self.model(input_tensor)
        logits = output["logits"] if isinstance(output, dict) else output
        
        if target_class is None:
            target_class = logits.argmax(dim=1).item()
        
        # Backward pass
        self.model.zero_grad()
        target = logits[0, target_class]
        target.backward()
        
        # Compute weights: global average pooling of gradients
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)  # (1, C, 1, 1)
        
        # Weighted combination of activation maps
        cam = (weights * self.activations).sum(dim=1, keepdim=True)  # (1, 1, H, W)
        cam = F.relu(cam)  # Only keep positive contributions
        
        # Normalize to [0, 1]
        cam = cam.squeeze().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        
        return cam

    def overlay(
        self,
        image: np.ndarray,
        heatmap: np.ndarray,
        alpha: float = 0.5,
        colormap: int = cv2.COLORMAP_JET,
    ) -> np.ndarray:
        """
        Overlay Grad-CAM heatmap on the original image.
        
        Args:
            image: Original image (H, W, 3) in RGB, uint8
            heatmap: Grad-CAM heatmap (h, w) in [0, 1]
            alpha: Blending factor
            colormap: OpenCV colormap
            
        Returns:
            Overlaid image (H, W, 3) in RGB, uint8
        """
        h, w = image.shape[:2]
        
        # Resize heatmap to image size
        heatmap_resized = cv2.resize(heatmap, (w, h))
        
        # Apply colormap
        heatmap_colored = cv2.applyColorMap(
            (heatmap_resized * 255).astype(np.uint8), colormap
        )
        heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
        
        # Blend
        overlay = (alpha * heatmap_colored + (1 - alpha) * image).astype(np.uint8)
        
        return overlay

    def compute_severity(self, heatmap: np.ndarray, threshold: float = 0.4) -> float:
        """
        Estimate disease severity from the heatmap.
        
        Calculates the percentage of the leaf area that shows
        high activation (potential disease regions).
        
        Args:
            heatmap: Grad-CAM heatmap (H, W) in [0, 1]
            threshold: Activation threshold for "diseased" area
            
        Returns:
            Severity percentage (0-100)
        """
        diseased_area = (heatmap > threshold).sum()
        total_area = heatmap.size
        severity = (diseased_area / total_area) * 100
        return min(severity * 2, 100.0)  # Scale up, cap at 100


class GradCAMPlusPlus(GradCAM):
    """
    Grad-CAM++ variant with improved localization.
    Better at capturing multiple occurrences of a class.
    """

    def generate(
        self,
        input_tensor: torch.Tensor,
        target_class: Optional[int] = None,
    ) -> np.ndarray:
        self.model.eval()
        
        output = self.model(input_tensor)
        logits = output["logits"] if isinstance(output, dict) else output
        
        if target_class is None:
            target_class = logits.argmax(dim=1).item()
        
        self.model.zero_grad()
        target = logits[0, target_class]
        target.backward()
        
        gradients = self.gradients[0]  # (C, H, W)
        activations = self.activations[0]  # (C, H, W)
        
        # Grad-CAM++ weighting
        grad_power_2 = gradients ** 2
        grad_power_3 = gradients ** 3
        
        sum_activations = activations.sum(dim=(1, 2), keepdim=True)
        alpha = grad_power_2 / (
            2 * grad_power_2 + sum_activations * grad_power_3 + 1e-8
        )
        
        weights = (alpha * F.relu(gradients)).sum(dim=(1, 2))
        cam = (weights.unsqueeze(-1).unsqueeze(-1) * activations).sum(dim=0)
        cam = F.relu(cam)
        
        cam = cam.cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        
        return cam
