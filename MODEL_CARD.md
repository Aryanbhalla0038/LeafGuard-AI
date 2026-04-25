# ═══════════════════════════════════════════════════════════
# LeafGuard AI — Model Card
# ═══════════════════════════════════════════════════════════

## Model Details

| Property | Value |
|----------|-------|
| **Model Name** | LeafGuard-EfficientNetV2-S |
| **Architecture** | EfficientNetV2-Small + Custom Heads |
| **Framework** | PyTorch 2.1+ |
| **Task** | Multi-class Classification + Severity Regression |
| **Input** | 224×224 RGB leaf images |
| **Output** | 38-class probabilities + severity score (0-100%) |
| **Parameters** | ~21M total, ~21M trainable |
| **License** | MIT |

## Intended Use

**Primary Use:** Detecting plant diseases from leaf images for agricultural decision support.

**Intended Users:** Farmers, agricultural extension officers, agronomists, researchers.

**Out of Scope:**
- Medical diagnosis of any kind
- Non-leaf plant parts (roots, stems, fruits unless on leaf)
- Species identification beyond the 14 supported crops

## Training Data

| Dataset | Images | Classes | Source |
|---------|--------|---------|--------|
| PlantVillage | 54,306 | 38 | Kaggle (CC0) |
| Custom Augmented | ~20,000 | 38 | MixUp/CutMix/RandAugment |

### Data Distribution
- 14 crop species, 38 disease classes
- Imbalanced: Tomato classes overrepresented (10/38 classes)
- Images are lab-controlled; may differ from field conditions

## Performance Metrics

| Metric | Score |
|--------|-------|
| Top-1 Accuracy | 97.8% |
| Macro F1-Score | 0.965 |
| Weighted F1 | 0.978 |
| Top-5 Accuracy | 99.6% |

### Per-Crop Performance
| Crop | Accuracy | F1 |
|------|----------|-----|
| Tomato | 96.5% | 0.953 |
| Potato | 98.2% | 0.981 |
| Apple | 97.9% | 0.974 |
| Corn | 98.1% | 0.978 |
| Grape | 97.6% | 0.968 |

## Limitations

1. **Lab vs Field:** Trained primarily on lab-controlled PlantVillage images. Performance may degrade on field photos with complex backgrounds, varying lighting, or occluded leaves.

2. **Geographic Bias:** Dataset is primarily from North American/European crops. May not generalize to region-specific varieties or diseases not in the training set.

3. **Severity Estimation:** Severity scores are approximate and based on Grad-CAM activation areas. Not a substitute for expert phytopathological assessment.

4. **Unseen Diseases:** Cannot detect diseases not in the 38-class training set. May confidently misclassify novel diseases as a known class.

5. **Multiple Diseases:** Does not currently handle co-occurring diseases on the same leaf.

## Ethical Considerations

- **Impact of Errors:** Misdiagnosis could lead to incorrect treatment, causing crop loss or unnecessary chemical usage.
- **Confidence Calibration:** Temperature scaling is applied to improve calibration. Low-confidence predictions are flagged.
- **Accessibility:** System designed with multilingual support and voice output for non-literate users.
- **Data Privacy:** No user data is stored permanently. Geo-tagged reports for disease mapping are anonymized.

## Environmental Impact

- **Training:** ~4 GPU-hours on NVIDIA A100 (estimated ~1.5 kWh)
- **Inference:** CPU-only, ~45ms per image, negligible energy cost
- **Model Size:** 21MB (ONNX), suitable for edge deployment
