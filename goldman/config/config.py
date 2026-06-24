"""
Configuration for Goldman AI Model
"""

import torch
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any


@dataclass
class GoldmanConfig:
    """Main configuration class for Goldman AI"""
    
    # Model Info
    version: str = "0.1.0"
    build: str = "1"
    age_rating: str = "13+"
    
    # Video Parameters
    video_length: int = 5  # seconds
    default_fps: int = 16
    max_fps: int = 24
    min_fps: int = 8
    
    # Model Architecture
    latent_dim: int = 4
    hidden_dim: int = 512
    num_layers: int = 8
    num_heads: int = 8
    attention_type: str = "spatial_temporal"
    
    # Diffusion Parameters
    num_inference_steps: int = 25
    num_train_steps: int = 1000
    beta_start: float = 0.00085
    beta_end: float = 0.012
    beta_schedule: str = "linear"
    
    # VAE Parameters
    vae_latent_channels: int = 4
    vae_resolution: int = 256
    
    # Memory Optimization
    use_gradient_checkpointing: bool = True
    use_mixed_precision: bool = True
    enable_cpu_offload: bool = True
    max_memory_gb: float = 8.0
    
    # Training Parameters
    batch_size: int = 1
    learning_rate: float = 1e-5
    num_epochs: int = 100
    warmup_steps: int = 500
    gradient_clip_val: float = 1.0
    
    # Data Parameters
    dataset_path: str = "Goldman/"
    image_size: int = 256
    num_frames: int = 16
    
    # Style Options
    available_styles: List[str] = field(default_factory=lambda: [
        "real_life",
        "3d_cartoon",
        "3d_stick_figure",
        "2d_cartoon",
        "2d_stick_figure"
    ])
    default_style: str = "real_life"
    
    # Audio Parameters
    enable_audio: bool = True
    audio_sample_rate: int = 16000
    enable_lip_sync: bool = True
    
    # Safety Parameters
    enable_safety_filter: bool = True
    content_threshold: float = 0.5
    
    # GPU Parameters
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    num_gpu_layers: int = -1  # -1 for all layers
    
    # API Parameters
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    
    # Output Parameters
    output_format: str = "mp4"
    output_codec: str = "libx264"
    output_bitrate: str = "5M"
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert config to dictionary"""
        return {
            k: v for k, v in self.__dict__.items() 
            if not k.startswith('_')
        }
    
    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> 'GoldmanConfig':
        """Create config from dictionary"""
        return cls(**config_dict)
    
    def save(self, path: str):
        """Save configuration to file"""
        import json
        with open(path, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)
    
    @classmethod
    def load(cls, path: str) -> 'GoldmanConfig':
        """Load configuration from file"""
        import json
        with open(path, 'r') as f:
            config_dict = json.load(f)
        return cls.from_dict(config_dict)
