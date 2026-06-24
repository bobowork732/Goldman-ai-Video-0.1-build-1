"""
Core Goldman AI class that integrates all components
"""

import torch
from pathlib import Path
from typing import Optional, Dict, Any, Union

from goldman.config import GoldmanConfig
from goldman.models import VideoVAE, VideoUNet, VideoDiffusion, StyleEncoder, LipSyncModel
from goldman.inference import VideoGenerator
from goldman.training import GoldmanTrainer
from goldman.data import GoldmanDataset
from goldman.utils import AudioProcessor, VideoAudioSync, ContentModerator, MemoryOptimizer


class GoldmanAI:
    """
    Main Goldman AI class for video generation
    """
    
    def __init__(
        self,
        config: Optional[GoldmanConfig] = None,
        checkpoint_path: Optional[str] = None,
    ):
        """
        Initialize Goldman AI
        Args:
            config: configuration object
            checkpoint_path: path to model checkpoint
        """
        # Configuration
        if config is None:
            config = GoldmanConfig()
        self.config = config
        
        # Device
        self.device = torch.device(config.device)
        
        # Initialize models
        self._initialize_models()
        
        # Initialize components
        self.generator = VideoGenerator(
            config=config,
            model=self.diffusion_model,
            vae=self.vae,
            unet=self.unet,
            style_encoder=self.style_encoder,
        )
        
        self.trainer = GoldmanTrainer(
            config=config,
            model=self.diffusion_model,
            vae=self.vae,
            unet=self.unet,
            style_encoder=self.style_encoder,
        )
        
        # Audio and safety utilities
        self.audio_processor = AudioProcessor(
            sample_rate=config.audio_sample_rate,
        )
        self.video_audio_sync = VideoAudioSync(
            sample_rate=config.audio_sample_rate,
            fps=config.default_fps,
        )
        self.content_moderator = ContentModerator(
            age_rating=config.age_rating,
            content_threshold=config.content_threshold,
        )
        
        # Memory optimizer
        self.memory_optimizer = MemoryOptimizer(
            max_memory_gb=config.max_memory_gb,
            enable_cpu_offload=config.enable_cpu_offload,
            enable_gradient_checkpointing=config.use_gradient_checkpointing,
            enable_mixed_precision=config.use_mixed_precision,
        )
        
        # Load checkpoint if provided
        if checkpoint_path:
            self.load_checkpoint(checkpoint_path)
    
    def _initialize_models(self):
        """Initialize all model components"""
        # VAE
        self.vae = VideoVAE(
            in_channels=3,
            latent_channels=self.config.vae_latent_channels,
            hidden_dim=self.config.hidden_dim,
            num_frames=self.config.num_frames,
            image_size=self.config.image_size,
        )
        
        # U-Net
        self.unet = VideoUNet(
            in_channels=self.config.latent_dim,
            out_channels=self.config.latent_dim,
            hidden_dim=self.config.hidden_dim,
            num_layers=self.config.num_layers,
            num_heads=self.config.num_heads,
            num_frames=self.config.num_frames,
            attention_type=self.config.attention_type,
        )
        
        # Diffusion model
        self.diffusion_model = VideoDiffusion(
            unet=self.unet,
            vae=self.vae,
            num_inference_steps=self.config.num_inference_steps,
            num_train_steps=self.config.num_train_steps,
            beta_start=self.config.beta_start,
            beta_end=self.config.beta_end,
            beta_schedule=self.config.beta_schedule,
        )
        
        # Style encoder
        self.style_encoder = StyleEncoder(
            style_dim=128,
            num_styles=len(self.config.available_styles),
            style_names=self.config.available_styles,
        )
        
        # Lip-sync model
        self.lip_sync_model = LipSyncModel(
            audio_dim=80,
            latent_dim=self.config.latent_dim,
            hidden_dim=self.config.hidden_dim,
            num_frames=self.config.num_frames,
        )
        
        # Move to device
        self.vae.to(self.device)
        self.unet.to(self.device)
        self.diffusion_model.to(self.device)
        self.style_encoder.to(self.device)
        self.lip_sync_model.to(self.device)
        
        # Set to eval mode for inference
        self.vae.eval()
        self.unet.eval()
        self.diffusion_model.eval()
        self.style_encoder.eval()
        self.lip_sync_model.eval()
    
    def text_to_video(
        self,
        prompt: str,
        style: str = "real_life",
        num_frames: Optional[int] = None,
        height: Optional[int] = None,
        width: Optional[int] = None,
        num_inference_steps: Optional[int] = None,
        fps: Optional[int] = None,
        output_path: Optional[str] = None,
        apply_safety: bool = True,
    ) -> torch.Tensor:
        """
        Generate video from text prompt
        Args:
            prompt: text description
            style: animation style
            num_frames: number of frames
            height: video height
            width: video width
            num_inference_steps: diffusion steps
            fps: frames per second
            output_path: path to save video
            apply_safety: whether to apply safety checks
        Returns:
            generated video tensor
        """
        # Safety check
        if apply_safety:
            moderation_result = self.content_moderator.moderate_content(prompt)
            if not moderation_result["allowed"]:
                raise ValueError(f"Content not allowed: {moderation_result['reason']}")
        
        # Set parameters
        if fps is None:
            fps = self.config.default_fps
        
        # Generate video
        video = self.generator.text_to_video(
            prompt=prompt,
            style=style,
            num_frames=num_frames,
            height=height,
            width=width,
            num_inference_steps=num_inference_steps,
        )
        
        # Save if path provided
        if output_path:
            self.generator.save_video(video, output_path, fps=fps)
        
        return video
    
    def image_to_video(
        self,
        image_path: str,
        prompt: str = "",
        style: str = "real_life",
        num_frames: Optional[int] = None,
        motion_strength: float = 1.0,
        fps: Optional[int] = None,
        output_path: Optional[str] = None,
        apply_safety: bool = True,
    ) -> torch.Tensor:
        """
        Generate video from image
        Args:
            image_path: path to input image
            prompt: optional motion description
            style: animation style
            num_frames: number of frames
            motion_strength: motion intensity
            fps: frames per second
            output_path: path to save video
            apply_safety: whether to apply safety checks
        Returns:
            generated video tensor
        """
        # Safety check
        if apply_safety and prompt:
            moderation_result = self.content_moderator.moderate_content(prompt)
            if not moderation_result["allowed"]:
                raise ValueError(f"Content not allowed: {moderation_result['reason']}")
        
        # Set parameters
        if fps is None:
            fps = self.config.default_fps
        
        # Generate video
        video = self.generator.image_to_video(
            image_path=image_path,
            prompt=prompt,
            style=style,
            num_frames=num_frames,
            motion_strength=motion_strength,
        )
        
        # Save if path provided
        if output_path:
            self.generator.save_video(video, output_path, fps=fps)
        
        return video
    
    def motion_to_video(
        self,
        motion_data: torch.Tensor,
        prompt: str = "",
        style: str = "real_life",
        num_frames: Optional[int] = None,
        fps: Optional[int] = None,
        output_path: Optional[str] = None,
        apply_safety: bool = True,
    ) -> torch.Tensor:
        """
        Generate video from motion data
        Args:
            motion_data: motion tensor
            prompt: optional description
            style: animation style
            num_frames: number of frames
            fps: frames per second
            output_path: path to save video
            apply_safety: whether to apply safety checks
        Returns:
            generated video tensor
        """
        # Safety check
        if apply_safety and prompt:
            moderation_result = self.content_moderator.moderate_content(prompt)
            if not moderation_result["allowed"]:
                raise ValueError(f"Content not allowed: {moderation_result['reason']}")
        
        # Set parameters
        if fps is None:
            fps = self.config.default_fps
        
        # Generate video
        video = self.generator.motion_to_video(
            motion_data=motion_data,
            prompt=prompt,
            style=style,
            num_frames=num_frames,
        )
        
        # Save if path provided
        if output_path:
            self.generator.save_video(video, output_path, fps=fps)
        
        return video
    
    def train(
        self,
        dataset_path: str = "Goldman/",
        num_epochs: Optional[int] = None,
        save_dir: str = "checkpoints",
        use_wandb: bool = False,
        use_tensorboard: bool = True,
    ):
        """
        Train the model
        Args:
            dataset_path: path to dataset
            num_epochs: number of training epochs
            save_dir: checkpoint save directory
            use_wandb: use Weights & Biases logging
            use_tensorboard: use TensorBoard logging
        """
        # Setup logging
        self.trainer.setup_logging(
            use_wandb=use_wandb,
            use_tensorboard=use_tensorboard,
        )
        
        # Load dataset
        train_dataset = GoldmanDataset(
            dataset_path=dataset_path,
            image_size=self.config.image_size,
            num_frames=self.config.num_frames,
            enable_audio=self.config.enable_audio,
            split="train",
        )
        
        val_dataset = GoldmanDataset(
            dataset_path=dataset_path,
            image_size=self.config.image_size,
            num_frames=self.config.num_frames,
            enable_audio=self.config.enable_audio,
            split="val",
        )
        
        # Enable optimization
        if self.config.use_gradient_checkpointing:
            self.trainer.enable_gradient_checkpointing()
        
        if self.config.use_mixed_precision:
            self.trainer.enable_mixed_precision()
        
        # Train
        self.trainer.train(
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            num_epochs=num_epochs,
            save_dir=save_dir,
        )
    
    def save_checkpoint(self, path: str):
        """
        Save model checkpoint
        Args:
            path: path to save checkpoint
        """
        checkpoint = {
            "config": self.config.to_dict(),
            "vae_state_dict": self.vae.state_dict(),
            "unet_state_dict": self.unet.state_dict(),
            "diffusion_state_dict": self.diffusion_model.state_dict(),
            "style_encoder_state_dict": self.style_encoder.state_dict(),
            "lip_sync_state_dict": self.lip_sync_model.state_dict(),
        }
        
        torch.save(checkpoint, path)
        print(f"Checkpoint saved to {path}")
    
    def load_checkpoint(self, path: str):
        """
        Load model checkpoint
        Args:
            path: path to checkpoint
        """
        checkpoint = torch.load(path, map_location=self.device)
        
        self.vae.load_state_dict(checkpoint["vae_state_dict"])
        self.unet.load_state_dict(checkpoint["unet_state_dict"])
        self.diffusion_model.load_state_dict(checkpoint["diffusion_state_dict"])
        self.style_encoder.load_state_dict(checkpoint["style_encoder_state_dict"])
        self.lip_sync_model.load_state_dict(checkpoint["lip_sync_state_dict"])
        
        print(f"Checkpoint loaded from {path}")
    
    def enable_low_vram_mode(self):
        """Enable low VRAM mode"""
        if self.config.enable_cpu_offload:
            # Optimize models
            self.vae = self.memory_optimizer.optimize_model(self.vae)
            self.unet = self.memory_optimizer.optimize_model(self.unet)
            self.diffusion_model = self.memory_optimizer.optimize_model(self.diffusion_model)
            self.style_encoder = self.memory_optimizer.optimize_model(self.style_encoder)
            self.lip_sync_model = self.memory_optimizer.optimize_model(self.lip_sync_model)
            
            # Update generator
            self.generator.vae = self.vae
            self.generator.unet = self.unet
            self.generator.model = self.diffusion_model
            self.generator.style_encoder = self.style_encoder
            
            # Update trainer
            self.trainer.vae = self.vae
            self.trainer.unet = self.unet
            self.trainer.model = self.diffusion_model
            self.trainer.style_encoder = self.style_encoder
            
            print("Low VRAM mode enabled")
    
    def get_memory_info(self) -> Dict[str, float]:
        """Get current memory usage information"""
        return self.memory_optimizer.get_memory_info()
    
    def clear_memory_cache(self):
        """Clear GPU memory cache"""
        self.memory_optimizer.clear_cache()
    
    def get_config(self) -> Dict[str, Any]:
        """Get current configuration"""
        return self.config.to_dict()
    
    def update_config(self, **kwargs):
        """
        Update configuration
        Args:
            **kwargs: configuration parameters to update
        """
        for key, value in kwargs.items():
            if hasattr(self.config, key):
                setattr(self.config, key, value)
            else:
                print(f"Warning: Unknown config parameter: {key}")
    
    def get_available_styles(self) -> list:
        """Get available animation styles"""
        return self.config.available_styles
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get model information"""
        return {
            "version": self.config.version,
            "build": self.config.build,
            "age_rating": self.config.age_rating,
            "device": str(self.device),
            "config": self.config.to_dict(),
        }
