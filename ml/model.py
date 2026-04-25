"""
LeafGuard AI — Model Architecture
Multi-task model: Disease Classification + Severity Estimation.
Uses EfficientNetV2 / ConvNeXt backbone with custom heads.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
from typing import Dict, Optional, Tuple


class LeafGuardModel(nn.Module):
    """
    Multi-task plant disease detection model.
    
    Architecture:
        Backbone (EfficientNetV2-S/M/L or ConvNeXt)
            ├── Classification Head → Disease class probabilities
            └── Severity Head → Severity score (0-100%)
    """

    def __init__(
        self,
        num_classes: int = 38,
        backbone: str = "tf_efficientnetv2_s",
        pretrained: bool = True,
        dropout: float = 0.3,
        enable_severity: bool = True,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.enable_severity = enable_severity
        
        # ── Backbone ─────────────────────────────────────────
        self.backbone = timm.create_model(
            backbone,
            pretrained=pretrained,
            num_classes=0,  # Remove default classifier
            global_pool="avg",
        )
        feat_dim = self.backbone.num_features
        
        # ── Classification Head ──────────────────────────────
        self.classifier = nn.Sequential(
            nn.LayerNorm(feat_dim),
            nn.Dropout(p=dropout),
            nn.Linear(feat_dim, 512),
            nn.GELU(),
            nn.Dropout(p=dropout * 0.5),
            nn.Linear(512, num_classes),
        )
        
        # ── Severity Regression Head ─────────────────────────
        if enable_severity:
            self.severity_head = nn.Sequential(
                nn.LayerNorm(feat_dim),
                nn.Dropout(p=dropout),
                nn.Linear(feat_dim, 256),
                nn.GELU(),
                nn.Dropout(p=dropout * 0.5),
                nn.Linear(256, 1),
                nn.Sigmoid(),  # Output 0-1, multiply by 100 for percentage
            )
        
        # ── Temperature Scaling (for calibration) ────────────
        self.temperature = nn.Parameter(torch.ones(1) * 1.5)

    def forward(
        self,
        x: torch.Tensor,
        return_features: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass.
        
        Args:
            x: Input tensor of shape (B, 3, H, W)
            return_features: If True, also return backbone features
            
        Returns:
            Dictionary with:
                - logits: Raw classification logits (B, num_classes)
                - probabilities: Calibrated probabilities (B, num_classes)
                - severity: Severity scores 0-1 (B, 1) [if enabled]
                - features: Backbone features (B, feat_dim) [if requested]
        """
        features = self.backbone(x)
        logits = self.classifier(features)
        
        # Temperature-scaled probabilities
        probabilities = F.softmax(logits / self.temperature, dim=-1)
        
        output = {
            "logits": logits,
            "probabilities": probabilities,
        }
        
        if self.enable_severity:
            severity = self.severity_head(features)
            output["severity"] = severity
        
        if return_features:
            output["features"] = features
        
        return output

    def get_cam_target_layer(self):
        """Get the target layer for Grad-CAM visualization."""
        # For EfficientNetV2, use the last conv block
        if hasattr(self.backbone, "conv_head"):
            return self.backbone.conv_head
        elif hasattr(self.backbone, "stages"):
            return self.backbone.stages[-1]
        else:
            # Fallback: iterate to find last conv layer
            layers = list(self.backbone.modules())
            for layer in reversed(layers):
                if isinstance(layer, nn.Conv2d):
                    return layer
            raise ValueError("Could not find a suitable CAM target layer")


class FocalLoss(nn.Module):
    """
    Focal Loss for handling class imbalance.
    Reduces the relative loss for well-classified examples,
    focusing training on hard, misclassified examples.
    """

    def __init__(
        self,
        alpha: Optional[torch.Tensor] = None,
        gamma: float = 2.0,
        reduction: str = "mean",
    ):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce_loss = F.cross_entropy(inputs, targets, weight=self.alpha, reduction="none")
        pt = torch.exp(-ce_loss)
        focal_loss = ((1 - pt) ** self.gamma) * ce_loss
        
        if self.reduction == "mean":
            return focal_loss.mean()
        elif self.reduction == "sum":
            return focal_loss.sum()
        return focal_loss


class MultiTaskLoss(nn.Module):
    """
    Combined loss for classification + severity regression.
    Uses uncertainty weighting (Kendall et al., 2018).
    """

    def __init__(
        self,
        class_weights: Optional[torch.Tensor] = None,
        focal_gamma: float = 2.0,
    ):
        super().__init__()
        self.classification_loss = FocalLoss(alpha=class_weights, gamma=focal_gamma)
        self.severity_loss = nn.MSELoss()
        
        # Learnable uncertainty weights
        self.log_var_cls = nn.Parameter(torch.zeros(1))
        self.log_var_sev = nn.Parameter(torch.zeros(1))

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        severity_pred: Optional[torch.Tensor] = None,
        severity_target: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        # Classification loss
        cls_loss = self.classification_loss(logits, targets)
        
        total_loss = cls_loss
        output = {"cls_loss": cls_loss}
        
        # Severity loss (when available)
        if severity_pred is not None and severity_target is not None:
            sev_loss = self.severity_loss(
                severity_pred.squeeze(), severity_target.float()
            )
            
            # Uncertainty-weighted combination
            precision_cls = torch.exp(-self.log_var_cls)
            precision_sev = torch.exp(-self.log_var_sev)
            
            total_loss = (
                precision_cls * cls_loss + self.log_var_cls +
                precision_sev * sev_loss + self.log_var_sev
            )
            output["sev_loss"] = sev_loss
        
        output["total_loss"] = total_loss
        return output


def build_model(
    num_classes: int = 38,
    backbone: str = "tf_efficientnetv2_s",
    pretrained: bool = True,
) -> LeafGuardModel:
    """Factory function to create a LeafGuard model."""
    model = LeafGuardModel(
        num_classes=num_classes,
        backbone=backbone,
        pretrained=pretrained,
    )
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[Model] {backbone}")
    print(f"  Total params:     {total_params:,}")
    print(f"  Trainable params: {trainable_params:,}")
    
    return model
