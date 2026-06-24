"""
Video generator for Goldman AI inference
"""

import torch
import torch.nn as nn
from typing import Optional, Union, Dict, Any
from pathlib import Path
import numpy as np
from PIL import Image
import cv2
from tqdm import tqdm

from goldman.config import GoldmanConfig
from goldman.models import VideoVAE, VideoUNet, VideoDiffusion, StyleEncoder, StyleTransfer
from goldman.data import VideoDataset, ImageDataset


class VideoGenerator:
    """Video generator for Goldman AI"""
    
    def __init__(
        self,
        config: GoldmanConfig,
        model: Optional[VideoDiffusion] = None,
        vae: Optional[VideoVAE] = None,
        unet: Optional[VideoUNet] = None,
        style_encoder: Optional[StyleEncoder] = None,
    ):
        self.config = config
        
        # Initialize models
        if model is None:
            vae = VideoVAE(
                in_channels=3,
                latent_channels=config.vae_latent_channels,
                hidden_dim=config.hidden_dim,
                num_frames=config.num_frames,
                image_size=config.image_size,
            )
            
            unet = VideoUNet(
                in_channels=config.latent_dim,
                out_channels=config.latent_dim,
                hidden_dim=config.hidden_dim,
                num_layers=config.num_layers,
                num_heads=config.num_heads,
                num_frames=config.num_frames,
                attention_type=config.attention_type,
            )
            
            model = VideoDiffusion(
                unet=unet,
                vae=vae,
                num_inference_steps=config.num_inference_steps,
                num_train_steps=config.num_train_steps,
                beta_start=config.beta_start,
                beta_end=config.beta_end,
                beta_schedule=config.beta_schedule,
            )
        
        self.model = model
        self.vae = vae if vae is not None else model.vae
        self.unet = unet if unet is not None else model.unet
        
        # Style encoder and transfer
        if style_encoder is None:
            style_encoder = StyleEncoder(
                style_dim=128,
                num_styles=len(config.available_styles),
                style_names=config.available_styles,
            )
        
        self.style_encoder = style_encoder
        self.style_transfer = StyleTransfer(
            latent_dim=config.latent_dim,
            style_dim=128,
        )
        
        # Move to device
        self.device = torch.device(config.device)
        self.model.to(self.device)
        self.style_encoder.to(self.device)
        self.style_transfer.to(self.device)
        
        # Set to eval mode
        self.model.eval()
        self.style_encoder.eval()
        self.style_transfer.eval()
    
    def text_to_video(
        self,
        prompt: str,
        style: str = "real_life",
        num_frames: Optional[int] = None,
        height: Optional[int] = None,
        width: Optional[int] = None,
        num_inference_steps: Optional[int] = None,
        guidance_scale: float = 7.5,
        generator: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        """
        Generate video from text prompt
        Args:
            prompt: text description of video
            style: animation style
            num_frames: number of frames
            height: video height
            width: video width
            num_inference_steps: number of diffusion steps
            guidance_scale: classifier-free guidance scale
            generator: random generator
        Returns:
            (B, C, T, H, W) generated video tensor
        """
        if num_frames is None:
            num_frames = self.config.num_frames
        if height is None:
            height = self.config.image_size
        if width is None:
            width = self.config.image_size
        if num_inference_steps is None:
            num_inference_steps = self.config.num_inference_steps
        
        # Get style embedding
        style_embedding = self.style_encoder(style_name=style)
        
        # Generate video
        with torch.no_grad():
            video = self.model(
                prompt=prompt,
                num_frames=num_frames,
                height=height,
                width=width,
                num_inference_steps=num_inference_steps,
                generator=generator,
            )
            
            # Apply style transfer
            latent = self.vae.get_latent(video)
            styled_latent = self.style_transfer(latent, style_embedding)
            styled_video = self.vae.decode(styled_latent)
        
        return styled_video
    
    def image_to_video(
        self,
        image_path: str,
        prompt: str = "",
        style: str = "real_life",
        num_frames: Optional[int] = None,
        num_inference_steps: Optional[int] = None,
        motion_strength: float = 1.0,
        generator: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        """
        Generate video from image
        Args:
            image_path: path to input image
            prompt: optional motion description
            style: animation style
            num_frames: number of frames
            num_inference_steps: number of diffusion steps
            motion_strength: strength of motion
            generator: random generator
        Returns:
            (B, C, T, H, W) generated video tensor
        """
        if num_frames is None:
            num_frames = self.config.num_frames
        if num_inference_steps is None:
            num_inference_steps = self.config.num_inference_steps
        
        # Load image
        image = self._load_image(image_path)
        image = image.unsqueeze(0).to(self.device)  # (1, C, H, W)
        
        # Get style embedding
        style_embedding = self.style_encoder(style_name=style)
        
        # Encode image to latent
        with torch.no_grad():
            image_latent = self.vae.encode(image.unsqueeze(2))[0]  # Add temporal dimension
            
            # Replicate latent across frames
            image_latent = image_latent.repeat(1, 1, num_frames, 1, 1)
            
            # Add motion by adding noise
            noise = torch.randn_like(image_latent) * motion_strength * 0.1
            
            # Denoise with motion
            device = image_latent.device
            timesteps = self.model.get_timesteps(num_inference_steps, device)
            
            for i, t in enumerate(timesteps):
                t_batch = t.expand(1)
                noise_pred = self.unet(image_latent, t_batch)
                image_latent = self.model.ddpm_step(image_latent, noise_pred, t_batch, generator)
            
            # Apply style transfer
            styled_latent = self.style_transfer(image_latent, style_embedding)
            
            # Decode to video
            video = self.vae.decode(styled_latent)
        
        return video
    
    def motion_to_video(
        self,
        motion_data: torch.Tensor,
        prompt: str = "",
        style: str = "real_life",
        num_frames: Optional[int] = None,
        num_inference_steps: Optional[int] = None,
        generator: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        """
        Generate video from motion data
        Args:
            motion_data: motion tensor (e.g., keypoints, optical flow)
            prompt: optional description
            style: animation style
            num_frames: number of frames
            num_inference_steps: number of diffusion steps
            generator: random generator
        Returns:
            (B, C, T, H, W) generated video tensor
        """
        if num_frames is None:
            num_frames = self.config.num_frames
        if num_inference_steps is None:
            num_inference_steps = self.config.num_inference_steps
        
        # Get style embedding
        style_embedding = self.style_encoder(style_name=style)
        
        # Initialize latent from motion data
        with torch.no_grad():
            # Convert motion data to latent space
            B, T, H, W = motion_data.shape
            motion_latent = motion_data.unsqueeze(1).repeat(1, self.config.latent_dim, 1, 1, 1)
            
            # Denoise
            device = motion_latent.device
            timesteps = self.model.get_timesteps(num_inference_steps, device)
            
            for i, t in enumerate(timesteps):
                t_batch = t.expand(B)
                noise_pred = self.unet(motion_latent, t_batch)
                motion_latent = self.model.ddpm_step(motion_latent, noise_pred, t_batch, generator)
            
            # Apply style transfer
            styled_latent = self.style_transfer(motion_latent, style_embedding)
            
            # Decode to video
            video = self.vae.decode(styled_latent)
        
        return video
    
    def image_motion_to_video(
        self,
        image_path: str,
        motion_data: torch.Tensor,
        prompt: str = "",
        style: str = "real_life",
        num_inference_steps: Optional[int] = None,
        generator: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        """
        Generate video from image with motion
        Args:
            image_path: path to input image
            motion_data: motion tensor
            prompt: optional description
            style: animation style
            num_inference_steps: number of diffusion steps
            generator: random generator
        Returns:
            (B, C, T, H, W) generated video tensor
        """
        if num_inference_steps is None:
            num_inference_steps = self.config.num_inference_steps
        
        # Load image
        image = self._load_image(image_path)
        image = image.unsqueeze(0).to(self.device)
        
        # Get style embedding
        style_embedding = self.style_encoder(style_name=style)
        
        # Encode image
        with torch.no_grad():
            image_latent = self.vae.encode(image.unsqueeze(2))[0]
            
            # Apply motion to latent
            motion_latent = image_latent + motion_data.unsqueeze(0).unsqueeze(0)
            
            # Denoise
            device = motion_latent.device
            timesteps = self.model.get_timesteps(num_inference_steps, device)
            
            for i, t in enumerate(timesteps):
                t_batch = t.expand(1)
                noise_pred = self.unet(motion_latent, t_batch)
                motion_latent = self.model.ddpm_step(motion_latent, noise_pred, t_batch, generator)
            
            # Apply style transfer
            styled_latent = self.style_transfer(motion_latent, style_embedding)
            
            # Decode to video
            video = self.vae.decode(styled_latent)
        
        return video
    
    def _load_image(self, image_path: str) -> torch.Tensor:
        """Load and preprocess image"""
        image = Image.open(image_path).convert('RGB')
        image = image.resize((self.config.image_size, self.config.image_size))
        image = np.array(image).astype(np.float32) / 255.0
        image = torch.from_numpy(image).permute(2, 0, 1)  # (C, H, W)
        return image
    
    def save_video(
        self,
        video: torch.Tensor,
        output_path: str,
        fps: int = 16,
    ):
        """
        Save video to file
        Args:
            video: (B, C, T, H, W) video tensor
            output_path: path to save video
            fps: frames per second
        """
        # Remove batch dimension
        video = video.squeeze(0)  # (C, T, H, W)
        
        # Convert to numpy
        video = video.permute(1, 2, 3, 0).cpu().numpy()  # (T, H, W, C)
        video = (video * 255).astype(np.uint8)
        
        # Save video
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        T, H, W, C = video.shape
        
        out = cv2.VideoWriter(output_path, fourcc, fps, (W, H))
        
        for frame in video:
            frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            out.write(frame)
        
        out.release()
        print(f"Video saved to {output_path}")
    
    def load_model(self, checkpoint_path: str):
        """Load model from checkpoint"""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint["model_state_dict"])
        
        if "style_encoder_state_dict" in checkpoint:
            self.style_encoder.load_state_dict(checkpoint["style_encoder_state_dict"])
        
        print(f"Model loaded from {checkpoint_path}")
    
    def enable_low_vram_mode(self):
        """Enable low VRAM mode"""
        if self.config.enable_cpu_offload:
            self.model = self.model.to('cpu')
            self.vae = self.vae.to('cpu')
            self.unet = self.unet.to('cpu')
