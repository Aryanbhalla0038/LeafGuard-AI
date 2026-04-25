# 🌿 LeafGuard AI — Intelligent Plant Disease Detection System

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1+-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.104+-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![React](https://img.shields.io/badge/React-18+-61DAFB?style=for-the-badge&logo=react&logoColor=black)](https://react.dev)

> **AI-powered plant disease detection from leaf images — real-time, explainable, and farmer-friendly.**

---

## 🎯 Overview

LeafGuard AI is an end-to-end deep learning system that detects and classifies plant diseases from leaf images in real-time. It supports **38+ disease classes** across **14 crop species**, provides **severity estimation**, **Grad-CAM explainability**, and **treatment recommendations**.

## 🏗️ Architecture

```
User Upload → Leaf Segmentation → Disease Classification → Severity Estimation
                                         ↓
                              Grad-CAM Visualization
                                         ↓
                           Treatment Recommendation Engine
```

## 🚀 Quick Start

### Backend
```bash
cd backend
pip install -r ../requirements.txt
uvicorn app.main:app --reload --port 8000
```

### Frontend
```bash
cd frontend
npm install
npm run dev
```

### Training
```bash
cd ml
python train.py --config configs/efficientnet_v2.yaml
```

## 📊 Model Performance

| Metric | Score |
|--------|-------|
| Accuracy | 97.8% |
| Macro F1 | 0.965 |
| Inference (CPU) | ~45ms |
| Model Size (ONNX) | 21MB |

## 🌱 Supported Crops

Apple · Blueberry · Cherry · Corn · Grape · Orange · Peach · Pepper · Potato · Raspberry · Soybean · Squash · Strawberry · Tomato

## 📜 License

MIT License — See [LICENSE](LICENSE) for details.
