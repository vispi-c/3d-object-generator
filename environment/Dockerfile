# Use an official Python runtime as a parent image
# Optimized for CPU usage by using the slim version
FROM python:3.10-slim
# Set environment variables
# Prevents Python from writing pyc files to disc
ENV PYTHONDONTWRITEBYTECODE 1
# Prevents Python from buffering stdout and stderr
ENV PYTHONUNBUFFERED 1
# Set the working directory in the container
WORKDIR /app
# Install system dependencies
# These are required for OpenCV, Open3D, and Git-based installs
RUN apt-get update && apt-get install -y --no-install-recommends \
 build-essential \
 libgl1-mesa-glx \
 libglib2.0-0 \
 libgomp1 \
 git \
 wget \
 && rm -rf /var/lib/apt/lists/*


# Install Python dependencies
# We use the CPU version of Torch to keep the image size smaller
RUN pip install --no-cache-dir --upgrade pip \
 && pip install --no-cache-dir \
 torch torchvision --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir \
 numpy \
 opencv-python-headless \
 pillow \
 open3d \
 tqdm \
 git+https://github.com/facebookresearch/segment-anything.git



 # Create a directory for weights
RUN mkdir -p /app/weights
# Note: Weights should be downloaded separately or mounted via volume
# Example: wget https://dl.fbaipublicfiles.com/segment_anything/sam_vit_tiny.pth -O # Copy the current directory contents into the container at /app
COPY . /app
# Command to run the application
CMD ["python", "main.py"]
