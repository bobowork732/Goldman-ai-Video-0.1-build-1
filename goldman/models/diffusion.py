"""
Video Diffusion Model for Goldman AI
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Union
import numpy as np


class VideoDiffusion(nn.Module):
    """Video diffusion model with scheduler"""
    
    def __init__(
        self,
        unet: nn.Module,
        vae: nn.Module,
        num_inference_steps: int = 25,
        num_train_steps: int = 1000,
        beta_start: float = 0.00085,
        beta_end: float = 0.012,
        beta_schedule: str = "linear",
    ):
        super().__init__()
        
        self.unet = unet
        self.vae = vae
        self.num_inference_steps = num_inference_steps
        self.num_train_steps = num_train_steps
        
        # Noise scheduler
        self.register_buffer(
            'betas',
            self.get_betas(beta_schedule, num_train_steps, beta_start, beta_end)
        )
        self.register_buffer(
            'alphas',
            1.0 - self.betas
        )
        self.register_buffer(
            'alphas_cumprod',
            torch.cumprod(self.alphas, dim=0)
        )
        self.register_buffer(
            'alphas_cumprod_prev',
            F.pad(self.alphas_cumprod[:-1], (1, 0), value=1.0)
        )
        
        # Posterior variance
        self.register_buffer(
            'posterior_variance',
            self.betas * (1.0 - self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)
        )
        
    def get_betas(
        self,
        schedule: str,
        num_steps: int,
        beta_start: float,
        beta_end: float
    ) -> torch.Tensor:
        """Get beta schedule"""
        if schedule == "linear":
            return torch.linspace(beta_start, beta_end, num_steps)
        elif schedule == "scaled_linear":
            return torch.linspace(beta_start ** 0.5, beta_end ** 0.5, num_steps) ** 2
        elif schedule == "sigmoid":
            betas = torch.linspace(-6, 6, num_steps)
            return torch.sigmoid(betas) * (beta_end - beta_start) + beta_start
        else:
            raise ValueError(f"Unknown schedule: {schedule}")
    
    def get_timesteps(
        self,
        num_inference_steps: int,
        device: torch.device
    ) -> torch.Tensor:
        """Get timesteps for inference"""
        timesteps = np.linspace(0, self.num_train_steps - 1, num_inference_steps)
        timesteps = timesteps[::-1].copy()
        return torch.tensor(timesteps, dtype=torch.long, device=device)
    
    def add_noise(
        self,
        original_samples: torch.Tensor,
        noise: torch.Tensor,
        timesteps: torch.Tensor
    ) -> torch.Tensor:
        """
        Add noise to samples according to noise schedule
        Args:
            original_samples: (B, C, T, H, W) original samples
            noise: (B, C, T, H, W) noise to add
            timesteps: (B,) timesteps
        Returns:
            noisy samples
        """
        alphas_cumprod = self.alphas_cumprod[timesteps]
        alphas_cumprod = alphas_cumprod[:, None, None, None, None]
        
        noisy_samples = alphas_cumprod.sqrt() * original_samples + (1.0 - alphas_cumprod).sqrt() * noise
        
        return noisy_samples
    
    def get_velocity(
        self,
        sample: torch.Tensor,
        noise: torch.Tensor,
        timesteps: torch.Tensor
    ) -> torch.Tensor:
        """Get velocity for v-prediction"""
        alphas_cumprod = self.alphas_cumprod[timesteps]
        alphas_cumprod = alphas_cumprod[:, None, None, None, None]
        
        sigma = (1.0 - alphas_cumprod).sqrt()
        alpha = alphas_cumprod.sqrt()
        
        velocity = sigma * noise - alpha * sample
        
        return velocity
    
    def predict_start_from_noise(
        self,
        noisy_samples: torch.Tensor,
        noise: torch.Tensor,
        timesteps: torch.Tensor
    ) -> torch.Tensor:
        """Predict original sample from noise"""
        alphas_cumprod = self.alphas_cumprod[timesteps]
        alphas_cumprod = alphas_cumprod[:, None, None, None, None]
        
        pred_original_sample = (noisy_samples - (1.0 - alphas_cumprod).sqrt() * noise) / alphas_cumprod.sqrt()
        
        return pred_original_sample
    
    def q_posterior(
        self,
        current_sample: torch.Tensor,
        noise: torch.Tensor,
        timesteps: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute posterior mean and variance"""
        alphas_cumprod = self.alphas_cumprod[timesteps]
        alphas_cumprod = alphas_cumprod[:, None, None, None, None]
        alphas_cumprod_prev = self.alphas_cumprod_prev[timesteps]
        alphas_cumprod_prev = alphas_cumprod_prev[:, None, None, None, None]
        
        # Predict original sample
        pred_original_sample = self.predict_start_from_noise(current_sample, noise, timesteps)
        
        # Compute posterior mean
        posterior_mean = (
            alphas_cumprod_prev.sqrt() * self.betas[timesteps][:, None, None, None, None] * current_sample +
            (1.0 - alphas_cumprod).sqrt() * alphas_cumprod_prev.sqrt() * noise
        ) / (1.0 - alphas_cumprod)
        
        # Compute posterior variance
        posterior_variance = self.posterior_variance[timesteps][:, None, None, None, None]
        
        return posterior_mean, posterior_variance
    
    def ddpm_step(
        self,
        current_sample: torch.Tensor,
        noise: torch.Tensor,
        timesteps: torch.Tensor,
        generator: Optional[torch.Generator] = None
    ) -> torch.Tensor:
        """DDPM sampling step"""
        posterior_mean, posterior_variance = self.q_posterior(current_sample, noise, timesteps)
        
        # Add noise
        noise = torch.randn_like(current_sample, generator=generator)
        nonzero_mask = (timesteps != 0).float()[:, None, None, None, None]
        
        current_sample = posterior_mean + nonzero_mask * posterior_variance.sqrt() * noise
        
        return current_sample
    
    @torch.no_grad()
    def forward(
        self,
        prompt: str,
        num_frames: int = 16,
        height: int = 256,
        width: int = 256,
        num_inference_steps: Optional[int] = None,
        generator: Optional[torch.Generator] = None,
        context: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Generate video from text prompt
        Args:
            prompt: text prompt
            num_frames: number of frames
            height: video height
            width: video width
            num_inference_steps: number of inference steps
            generator: random generator
            context: text context tensor
        Returns:
            generated video (B, C, T, H, W)
        """
        if num_inference_steps is None:
            num_inference_steps = self.num_inference_steps
        
        device = next(self.unet.parameters()).device
        batch_size = 1
        
        # Get timesteps
        timesteps = self.get_timesteps(num_inference_steps, device)
        
        # Initialize latent
        latents = torch.randn(
            batch_size,
            self.unet.in_channels,
            num_frames,
            height // 8,
            width // 8,
            device=device,
            generator=generator
        )
        
        # Denoising loop
        for i, t in enumerate(timesteps):
            # Expand timesteps for batch
            t_batch = t.expand(batch_size)
            
            # Predict noise
            noise_pred = self.unet(latents, t_batch, context)
            
            # DDPM step
            latents = self.ddpm_step(latents, noise_pred, t_batch, generator)
        
        # Decode latents
        video = self.vae.decode(latents)
        
        return video
    
    def training_step(
        self,
        videos: torch.Tensor,
        prompts: list[str],
        context: Optional[torch.Tensor] = None,
    ) -> dict:
        """
        Training step
        Args:
            videos: (B, C, T, H, W) video tensor
            prompts: list of text prompts
            context: text context tensor
        Returns:
            loss dictionary
        """
        batch_size = videos.shape[0]
        device = videos.device
        
        # Sample random timesteps
        timesteps = torch.randint(
            0,
            self.num_train_steps,
            (batch_size,),
            device=device
        ).long()
        
        # Encode videos to latents
        with torch.no_grad():
            latents = self.vae.get_latent(videos)
        
        # Sample noise
        noise = torch.randn_like(latents)
        
        # Add noise to latents
        noisy_latents = self.add_noise(latents, noise, timesteps)
        
        # Predict noise
        noise_pred = self.unet(noisy_latents, timesteps, context)
        
        # Compute loss
        loss = F.mse_loss(noise_pred, noise)
        
        return {"loss": loss}
