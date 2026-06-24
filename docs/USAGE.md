# Usage Guide

## Quick Start

### Basic Text-to-Video Generation

```python
from goldman import GoldmanAI

# Initialize model
model = GoldmanAI()

# Generate video from text prompt
video = model.text_to_video(
    prompt="guy walking with dog",
    style="real_life",
    output_path="output.mp4"
)

print("Video generated successfully!")
```

### Image-to-Video Generation

```python
from goldman import GoldmanAI

model = GoldmanAI()

# Generate video from image
video = model.image_to_video(
    image_path="input.jpg",
    prompt="walking animation",
    style="3d_cartoon",
    motion_strength=1.5,
    output_path="output.mp4"
)
```

### Motion-to-Video Generation

```python
from goldman import GoldmanAI
import torch

model = GoldmanAI()

# Create motion data (example)
motion_data = torch.randn(16, 256, 256)  # (T, H, W)

# Generate video from motion
video = model.motion_to_video(
    motion_data=motion_data,
    prompt="dancing motion",
    style="2d_cartoon",
    output_path="output.mp4"
)
```

## Advanced Usage

### Custom Configuration

```python
from goldman import GoldmanAI, GoldmanConfig

# Create custom configuration
config = GoldmanConfig(
    image_size=512,
    num_frames=24,
    default_fps=24,
    num_inference_steps=50,
    enable_audio=True,
)

# Initialize with custom config
model = GoldmanAI(config=config)
```

### Style Options

Available styles:
- `real_life` - Realistic video style
- `3d_cartoon` - 3D cartoon animation
- `3d_stick_figure` - 3D stick figure animation
- `2d_cartoon` - 2D cartoon animation
- `2d_stick_figure` - 2D stick figure animation

```python
# Generate with different styles
styles = ["real_life", "3d_cartoon", "2d_cartoon"]

for style in styles:
    video = model.text_to_video(
        prompt="person dancing",
        style=style,
        output_path=f"output_{style}.mp4"
    )
```

### Low VRAM Mode

For systems with limited GPU memory:

```python
model = GoldmanAI()
model.enable_low_vram_mode()

# Check memory usage
memory_info = model.get_memory_info()
print(f"Memory usage: {memory_info['allocated_gb']:.2f} GB")

# Clear cache if needed
model.clear_memory_cache()
```

### Safety Features

```python
# Content moderation is enabled by default
try:
    video = model.text_to_video(
        prompt="person walking in park",
        apply_safety=True
    )
except ValueError as e:
    print(f"Content not allowed: {e}")

# Disable safety checks (not recommended)
video = model.text_to_video(
    prompt="person walking",
    apply_safety=False
)
```

## Training

### Prepare Dataset

Organize your data in the `Goldman/` folder:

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

### Train Model

```python
from goldman import GoldmanAI

model = GoldmanAI()

# Train with default settings
model.train(
    dataset_path="Goldman/",
    num_epochs=100,
    save_dir="checkpoints/",
    use_tensorboard=True,
)

# Train with custom settings
model.train(
    dataset_path="Goldman/",
    num_epochs=50,
    save_dir="checkpoints/",
    use_wandb=True,
    use_tensorboard=True,
)
```

### Load Checkpoint

```python
from goldman import GoldmanAI

model = GoldmanAI()
model.load_checkpoint("checkpoints/best_model.pt")
```

## API Usage

### Start API Server

```bash
python -m goldman.api.app
```

Or programmatically:

```python
from goldman.api import create_app
from goldman.config import GoldmanConfig
import uvicorn

config = GoldmanConfig()
app = create_app(config)

uvicorn.run(app, host="0.0.0.0", port=8000)
```

### API Endpoints

#### Text-to-Video

```bash
curl -X POST "http://localhost:8000/generate/text-to-video" \
  -F "prompt=guy walking with dog" \
  -F "style=real_life" \
  -F "num_frames=16" \
  -F "fps=16" \
  -o output.mp4
```

#### Image-to-Video

```bash
curl -X POST "http://localhost:8000/generate/image-to-video" \
  -F "image=@input.jpg" \
  -F "prompt=walking animation" \
  -F "style=3d_cartoon" \
  -o output.mp4
```

#### Get Available Styles

```bash
curl "http://localhost:8000/styles"
```

#### Get Configuration

```bash
curl "http://localhost:8000/config"
```

## Audio Support

### Add Audio to Video

```python
from goldman.utils import AudioProcessor

audio_processor = AudioProcessor()

# Add audio track to generated video
audio_processor.add_audio_to_video(
    video_path="output.mp4",
    audio_path="audio.wav",
    output_path="output_with_audio.mp4"
)
```

### Extract Audio from Video

```python
audio_processor.extract_audio_from_video(
    video_path="input.mp4",
    output_path="extracted_audio.wav"
)
```

## Lip-Sync

```python
from goldman.models import LipSyncModel, LipSyncGenerator
import torch

# Initialize lip-sync model
lip_sync_model = LipSyncModel()
lip_sync_generator = LipSyncGenerator(
    lip_sync_model,
    device=torch.device("cuda")
)

# Apply lip-sync to video
synced_video = lip_sync_generator.generate_lip_sync(
    video=video_tensor,
    audio=audio_tensor,
)
```

## Performance Tips

1. **Use Mixed Precision**: Enable for faster training and inference
2. **Gradient Checkpointing**: Reduces memory usage at cost of speed
3. **Batch Size**: Start with batch size 1 and increase if memory allows
4. **GPU Selection**: Use the best available GPU
5. **Memory Monitoring**: Regularly check memory usage

```python
# Monitor memory usage
memory_info = model.get_memory_info()
print(f"Allocated: {memory_info['allocated_gb']:.2f} GB")
print(f"Reserved: {memory_info['reserved_gb']:.2f} GB")
print(f"Free: {memory_info['free_memory_gb']:.2f} GB")
```

## Troubleshooting

### Out of Memory

```python
# Enable low VRAM mode
model.enable_low_vram_mode()

# Reduce batch size
model.config.batch_size = 1

# Clear cache
model.clear_memory_cache()
```

### Slow Generation

```python
# Reduce inference steps (faster but lower quality)
video = model.text_to_video(
    prompt="walking",
    num_inference_steps=15  # Default is 25
)

# Use smaller resolution
model.config.image_size = 256  # Default is 256
```

### Quality Issues

```python
# Increase inference steps (slower but higher quality)
video = model.text_to_video(
    prompt="walking",
    num_inference_steps=50
)

# Use higher resolution
model.config.image_size = 512
```

## Examples

See the `examples/` directory for complete example scripts:

- `basic_generation.py` - Basic video generation
- `training.py` - Training example
- `api_usage.py` - API usage example
- `custom_styles.py` - Custom style application
- `batch_processing.py` - Batch video generation
