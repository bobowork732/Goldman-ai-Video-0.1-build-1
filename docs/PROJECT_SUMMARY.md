# Goldman AI - Project Summary

## Overview

Goldman AI is a lightweight, realistic AI video generation model (Version 0.1 Build 1) designed for low VRAM systems. It supports multiple generation modes including text-to-video, image-to-video, and motion-to-video, with various animation styles.

## Key Features

### Video Generation Modes
- **Text-to-Video**: Generate videos from text descriptions
- **Image-to-Video**: Animate static images with motion
- **Motion-to-Video**: Generate videos from motion data
- **Image Motion in Video**: Apply motion to existing videos

### Style System
- Real Life Style
- 3D Cartoon Style
- 3D Stick Figure Cartoon Style
- 2D Cartoon Style
- 2D Stick Figure Cartoon Style

### Technical Specifications
- **Video Length**: 5 seconds (configurable)
- **Frame Rate**: 16 FPS default, up to 24 FPS
- **Resolution**: 256x256 (configurable)
- **Output Format**: MP4
- **Audio Support**: Yes, with synchronization
- **Lip-Sync**: Built-in functionality

### Architecture
- **VAE**: Video Variational Autoencoder for efficient encoding/decoding
- **U-Net**: Spatial-temporal attention-based U-Net for diffusion
- **Diffusion Model**: DDPM-style denoising with configurable steps
- **Style Encoder**: Style embedding and transfer system
- **Lip-Sync Model**: Audio-driven lip synchronization

### Memory Optimization
- Gradient checkpointing
- Mixed precision training
- CPU offloading
- Configurable batch sizes
- Memory-efficient attention (with xformers)

### Safety Features
- Content moderation
- Age rating system (13+)
- Prompt filtering
- Video content checking

## Project Structure

```
Goldman ai/
├── goldman/                    # Source code
│   ├── __init__.py
│   ├── core.py                 # Main GoldmanAI class
│   ├── cli.py                  # Command-line interface
│   ├── config/                 # Configuration system
│   │   ├── __init__.py
│   │   └── config.py
│   ├── models/                 # Model architectures
│   │   ├── __init__.py
│   │   ├── vae.py             # Video VAE
│   │   ├── unet.py            # Video U-Net
│   │   ├── diffusion.py       # Diffusion model
│   │   ├── style_encoder.py   # Style system
│   │   └── lip_sync.py       # Lip-sync model
│   ├── data/                   # Dataset management
│   │   ├── __init__.py
│   │   ├── dataset.py         # Main dataset
│   │   ├── video_dataset.py   # Video dataset
│   │   ├── image_dataset.py   # Image dataset
│   │   ├── audio_dataset.py   # Audio dataset
│   │   └── prompt_dataset.py  # Prompt dataset
│   ├── training/               # Training pipeline
│   │   ├── __init__.py
│   │   └── trainer.py         # Trainer class
│   ├── inference/              # Inference system
│   │   ├── __init__.py
│   │   └── generator.py       # Video generator
│   ├── api/                    # API interface
│   │   ├── __init__.py
│   │   └── app.py            # FastAPI application
│   └── utils/                  # Utilities
│       ├── __init__.py
│       ├── audio_utils.py     # Audio processing
│       ├── safety.py          # Safety features
│       └── memory.py          # Memory optimization
├── Goldman/                    # Custom dataset folder
│   ├── videos/
│   ├── images/
│   ├── audio/
│   └── prompts/
├── examples/                   # Usage examples
│   ├── basic_generation.py
│   ├── training.py
│   ├── api_usage.py
│   ├── batch_processing.py
│   └── custom_styles.py
├── docs/                       # Documentation
│   ├── INSTALLATION.md
│   ├── USAGE.md
│   └── PROJECT_SUMMARY.md
├── tests/                      # Tests (to be added)
├── README.md                   # Main README
├── requirements.txt            # Dependencies
├── setup.py                    # Installation script
├── .gitignore
└── LICENSE

## Installation

```bash
pip install -r requirements.txt
```

## Quick Start

```python
from goldman import GoldmanAI

# Initialize model
model = GoldmanAI()

# Generate video from text
video = model.text_to_video(
    prompt="guy walking with dog",
    style="real_life",
    output_path="output.mp4"
)
```

## Training

```python
from goldman import GoldmanAI

model = GoldmanAI()
model.train(
    dataset_path="Goldman/",
    num_epochs=100,
    save_dir="checkpoints/"
)
```

## API Usage

```bash
python -m goldman.api.app
```

Or programmatically:

```python
from goldman.api import create_app
import uvicorn

app = create_app()
uvicorn.run(app, host="0.0.0.0", port=8000)
```

## Command-Line Interface

```bash
# Text-to-video
python -m goldman.cli text-to-video "guy walking with dog" --style real_life --output output.mp4

# Image-to-video
python -m goldman.cli image-to-video input.jpg --prompt "walking" --style 3d_cartoon

# Train
python -m goldman.cli train --dataset Goldman/ --epochs 100

# Start API
python -m goldman.cli api --host 0.0.0.0 --port 8000

# Model info
python -m goldman.cli info
```

## Configuration

Key configuration options:

```python
from goldman import GoldmanConfig

config = GoldmanConfig(
    image_size=256,
    num_frames=16,
    default_fps=16,
    num_inference_steps=25,
    enable_audio=True,
    enable_cpu_offload=True,
    use_gradient_checkpointing=True,
    use_mixed_precision=True,
    max_memory_gb=8.0,
)
```

## Dataset Format

Organize training data in the `Goldman/` folder:

```
Goldman/
├── videos/
│   ├── train/
│   ├── val/
│   └── test/
├── images/
│   ├── train/
│   ├── val/
│   └── test/
├── audio/
│   ├── train/
│   ├── val/
│   └── test/
└── prompts/
    ├── train/
    ├── val/
    └── test/
```

## Low VRAM Mode

For systems with limited GPU memory:

```python
model = GoldmanAI()
model.enable_low_vram_mode()
```

## Safety Features

Content moderation is enabled by default:

```python
# This will raise an error if content is inappropriate
video = model.text_to_video(
    prompt="inappropriate content",
    apply_safety=True
)

# Disable safety (not recommended)
video = model.text_to_video(
    prompt="content",
    apply_safety=False
)
```

## Performance Tips

1. **Use Mixed Precision**: Faster training and inference
2. **Gradient Checkpointing**: Reduces memory usage
3. **Low VRAM Mode**: Enable for limited GPU memory
4. **Batch Size**: Start with 1, increase if memory allows
5. **Inference Steps**: Lower steps = faster, higher steps = better quality

## API Endpoints

- `GET /` - Server information
- `GET /health` - Health check
- `GET /styles` - Available styles
- `POST /generate/text-to-video` - Text-to-video generation
- `POST /generate/image-to-video` - Image-to-video generation
- `POST /generate/motion-to-video` - Motion-to-video generation
- `POST /generate/lip-sync` - Lip-sync generation
- `GET /config` - Get configuration
- `POST /config` - Update configuration

## Model Information

- **Version**: 0.1.0
- **Build**: 1
- **Age Rating**: 13+
- **Framework**: PyTorch
- **Language**: Python 3.8+

## Dependencies

Key dependencies:
- torch >= 2.0.0
- diffusers >= 0.20.0
- transformers >= 4.30.0
- opencv-python >= 4.8.0
- moviepy >= 1.0.3
- fastapi >= 0.100.0

See `requirements.txt` for complete list.

## Future Enhancements

Potential improvements for future versions:
- Higher resolution support
- Longer video generation
- More style options
- Improved motion modeling
- Better audio synchronization
- Real-time generation
- Mobile optimization
- Cloud deployment support

## Contributing

This is a research/educational project. Contributions are welcome in the form of:
- Bug fixes
- Performance improvements
- Documentation improvements
- Additional features

## License

MIT License - See LICENSE file for details.

## Support

For issues, questions, or contributions, please refer to the project documentation.

## Acknowledgments

Inspired by:
- Stable Video Diffusion
- Kling AI
- Other video generation models

---

**Note**: This is version 0.1 build 1. The model is in active development and may undergo significant changes.
