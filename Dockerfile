# ═══════════════════════════════════════════════════════════
# Stage 1: Build the React Frontend
# ═══════════════════════════════════════════════════════════
FROM node:20-slim AS frontend-builder

WORKDIR /app/frontend
COPY frontend/package*.json ./
RUN npm install
COPY frontend/ ./
RUN npm run build

# ═══════════════════════════════════════════════════════════
# Stage 2: Build the FastAPI Backend & Final Image
# ═══════════════════════════════════════════════════════════
FROM python:3.10-slim

# Set environment variables
ENV PYTHONDONTWRITEBYTECODE 1
ENV PYTHONUNBUFFERED 1
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH

# Create a non-root user
RUN useradd -m -u 1000 user
USER user
WORKDIR /app

# Install system dependencies
USER root
RUN apt-get update && apt-get install -y \
    build-essential \
    libgl1-mesa-glx \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*
USER user

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade -r requirements.txt

# Copy model checkpoints (Optional: You can also download them inside Docker)
# We expect checkpoints/best_model.pt to exist locally when building
COPY checkpoints/ ./checkpoints/

# Copy Backend code
COPY backend/ ./backend/
COPY ml/ ./ml/

# Copy built frontend from Stage 1 to the backend's static directory
COPY --from=frontend-builder /app/frontend/dist ./backend/static

# Expose port 7860 for Hugging Face
EXPOSE 7860

# Start the application
WORKDIR /app/backend
CMD ["python", "main.py"]
