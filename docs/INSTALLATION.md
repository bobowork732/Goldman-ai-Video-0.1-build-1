# Installation Guide

## Requirements

- Python 3.8 or higher
- CUDA-capable GPU (recommended for training)
- 8GB+ RAM (16GB+ recommended)
- 10GB+ disk space

## Installation Steps

### 1. Clone or Download

```bash
cd "D:\code\ai model\Video\Goldman ai"
```

### 2. Create Virtual Environment

```bash
python -m venv venv
venv\Scripts\activate  # On Windows
# source venv/bin/activate  # On Linux/Mac
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Verify Installation

```bash
python -c "import goldman; print(goldman.__version__)"
```

### 5. Optional: Install Additional Dependencies

For memory-efficient attention (recommended for low VRAM):

```bash
pip install xformers
```

For video processing:

```bash
pip install moviepy
```

## GPU Setup

### NVIDIA CUDA

1. Install NVIDIA drivers
2. Install CUDA Toolkit (11.8 or 12.1 recommended)
3. Install cuDNN

### Verify GPU Availability

```bash
python -c "import torch; print(torch.cuda.is_available())"
```

## Troubleshooting

### PyTorch Installation Issues

If you encounter PyTorch installation issues, visit [pytorch.org](https://pytorch.org/get-started/locally/) for platform-specific instructions.

### Memory Issues

If you have limited VRAM, enable low VRAM mode:

```python
from goldman import GoldmanAI
model = GoldmanAI()
model.enable_low_vram_mode()
```

### Import Errors

Ensure all dependencies are installed:

```bash
pip install --upgrade -r requirements.txt
```

## Development Installation

For development, install in editable mode:

```bash
pip install -e .
```

This allows you to make changes to the code without reinstalling.
