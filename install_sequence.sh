#!/bin/bash

# Complete installation script for Automatic Neuroscientist on new Mac
# This recreates the working environment step by step

echo "=== Step 1: System Dependencies ==="
# Install Homebrew if not present
if ! command -v brew &> /dev/null; then
    echo "Installing Homebrew..."
    /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
fi

# Install Python 3.10
echo "Installing Python 3.10..."
brew install python@3.10

# Install ffmpeg
echo "Installing ffmpeg..."
brew install ffmpeg

# Install Xcode Command Line Tools
echo "Installing Xcode Command Line Tools..."
xcode-select --install

echo "=== Step 2: Create Virtual Environment ==="
# Create virtual environment
python3.10 -m venv .venv

# Activate environment
source .venv/bin/activate

echo "=== Step 3: Upgrade pip and setuptools ==="
pip install --upgrade pip setuptools wheel

echo "=== Step 4: Install Core Scientific Packages ==="
# Install core packages first
pip install numpy==2.0.1
pip install scipy==1.15.3
pip install matplotlib==3.10.1
pip install pandas==2.2.3

echo "=== Step 5: Install PyTorch Ecosystem ==="
pip install torch torchvision torchaudio

echo "=== Step 6: Install Neuroimaging Packages ==="
pip install nibabel==5.2.1
pip install nilearn==0.10.4
pip install brainspace==0.1.20

echo "=== Step 7: Install Audio Packages ==="
pip install gtts==2.5.4
pip install pydub==0.25.1
pip install sounddevice==0.5.1

echo "=== Step 8: Install PsychoPy (handles pyobjc automatically) ==="
pip install psychopy==2023.2.3

echo "=== Step 9: Install Remaining Packages ==="
pip install antspyx==0.5.4
pip install gadgetron==1.4.1
pip install psychtoolbox==3.0.19.14

echo "=== Step 10: Install Additional Dependencies ==="
pip install scikit-learn==1.6.1
pip install scikit-optimize==0.10.2
pip install seaborn==0.13.2
pip install opencv-python==4.11.0.86
pip install pillow==11.2.1

echo "=== Step 11: Test Installation ==="
python -c "
import numpy
import scipy
import matplotlib
import pandas
import torch
import nibabel
import nilearn
import psychopy
import pydub
import gtts
import ants
print('All core packages imported successfully!')
"

echo "=== Installation Complete ==="
echo "Virtual environment is ready in .venv/"
echo "Activate with: source .venv/bin/activate" 