# Goldman AI - Video Generation Model

**Version:** 0.1 Build 1  
**Age Rating:** 13+

A lightweight, realistic AI video generation model inspired by Stable Video Diffusion, designed for low VRAM systems with custom dataset support.

## Features

- **Video Generation Modes:**
  - Text-to-Video
  - Image-to-Video
  - Motion-to-Video
  - Image Motion in Video

- **Style Support:**
  - 3D Cartoon Style
  - 3D Stick Figure Cartoon Style
  - 2D Cartoon Style
  - 2D Stick Figure Cartoon Style
  - Real Life Style

- **Technical Specifications:**
  - 5-second video support
  - 24 FPS support (default: 16 FPS)
  - Low VRAM optimization
  - MP4 output format
  - Audio support with synchronization
  - Lip-sync functionality
  - VAE encoding/decoding
  - Diffusion model architecture

- **Data Support:**
  - Custom dataset folder ("Goldman" folder)
  - Video MP4 data
  - Video GIF data
  - Image data
  - Audio data
  - Prompt-based data

## Project Structure

```
Goldman ai/
├── goldman/              # Source code
│   ├── models/          # Model architectures
│   ├── data/            # Dataset management
│   ├── training/        # Training pipeline
│   ├── inference/       # Inference system
│   ├── api/             # API interface
│   ├── utils/           # Utilities
│   └── config/          # Configuration
├── Goldman/             # Custom dataset folder
├── tests/               # Test files
├── docs/                # Documentation
└── requirements.txt     # Dependencies
```

## Installation

```bash
pip install -r requirements.txt
```

## Usage

### Text-to-Video
```python
from goldman import GoldmanAI

model = GoldmanAI()
video = model.text_to_video("guy walking with dog", style="real_life")
```

### Image-to-Video
```python
video = model.image_to_video("input.jpg", prompt="walking animation")
```

### Training
```python
model.train(dataset_path="Goldman/", epochs=100)
```

## Safety

- Built-in safety filters
- Age rating system (13+)
- Content moderation
- Ethical AI guidelines

## License

Proprietary - Goldman AI
