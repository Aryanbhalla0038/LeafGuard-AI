import torch
import numpy as np
from PIL import Image
import sys

sys.path.append('ml')
sys.path.append('backend')

from main import engine

img_path = 'data/train/Tomato___healthy/000146ff-92a4-4db6-90ad-8fce2ae4fddd___GH_HL Leaf 259.1.JPG'

# Reload engine with correct path
engine.__init__('checkpoints/best_model.pt')

img = Image.open(img_path).convert('RGB')
tensor = engine.preprocess(img)

with torch.no_grad():
    out = engine.model(tensor)

print('Logits max:', out['logits'].max().item())
print('Logits min:', out['logits'].min().item())
print('Logits shape:', out['logits'].shape)
print('Probabilities max:', out['probabilities'].max().item())
