"""
Video VAE (Variational Autoencoder) for Goldman AI
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


class VideoVAE(nn.Module):
    """Video Variational Autoencoder for efficient video encoding/decoding"""
    
    def __init__(
        self,
        in_channels: int = 3,
        latent_channels: int = 4,
        hidden_dim: int = 128,
        num_frames: int = 16,
        image_size: int = 256,
    ):
        super().__init__()
        
        self.in_channels = in_channels
        self.latent_channels = latent_channels
        self.hidden_dim = hidden_dim
        self.num_frames = num_frames
        self.image_size = image_size
        
        # Encoder
        self.encoder = nn.Sequential(
            nn.Conv3d(in_channels, hidden_dim // 4, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, hidden_dim // 4),
            nn.SiLU(),
            
            nn.Conv3d(hidden_dim // 4, hidden_dim // 2, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, hidden_dim // 2),
            nn.SiLU(),
            
            nn.Conv3d(hidden_dim // 2, hidden_dim, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, hidden_dim),
            nn.SiLU(),
            
            nn.Conv3d(hidden_dim, hidden_dim, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, hidden_dim),
            nn.SiLU(),
        )
        
        # Latent space
        self.to_mean = nn.Conv3d(hidden_dim, latent_channels, kernel_size=1)
        self.to_logvar = nn.Conv3d(hidden_dim, latent_channels, kernel_size=1)
        
        # Decoder
        self.decoder = nn.Sequential(
            nn.ConvTranspose3d(latent_channels, hidden_dim, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.GroupNorm(8, hidden_dim),
            nn.SiLU(),
            
            nn.ConvTranspose3d(hidden_dim, hidden_dim, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.GroupNorm(8, hidden_dim),
            nn.SiLU(),
            
            nn.ConvTranspose3d(hidden_dim, hidden_dim // 2, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.GroupNorm(8, hidden_dim // 2),
            nn.SiLU(),
            
            nn.ConvTranspose3d(hidden_dim // 2, hidden_dim // 4, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.GroupNorm(8, hidden_dim // 4),
            nn.SiLU(),
            
            nn.Conv3d(hidden_dim // 4, in_channels, kernel_size=3, padding=1),
        )
        
        # Temporal attention for better video coherence
        self.temporal_attention = TemporalAttention(hidden_dim)
        
    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Encode video to latent distribution
        Args:
            x: (B, C, T, H, W) video tensor
        Returns:
            mean, logvar: latent distribution parameters
        """
        B, C, T, H, W = x.shape
        
        # Encoder
        h = self.encoder(x)
        
        # Apply temporal attention
        h = rearrange(h, 'b c t h w -> (b h w) t c')
        h = self.temporal_attention(h)
        h = rearrange(h, '(b h w) t c -> b c t h w', b=B, h=H//16, w=W//16)
        
        # Get distribution parameters
        mean = self.to_mean(h)
        logvar = self.to_logvar(h)
        
        return mean, logvar
    
    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """
        Decode latent to video
        Args:
            z: (B, C, T, H, W) latent tensor
        Returns:
            reconstructed video
        """
        # Decoder
        h = self.decoder(z)
        
        # Tanh activation for normalized output
        h = torch.tanh(h)
        
        return h
    
    def reparameterize(self, mean: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """Reparameterization trick for sampling"""
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mean + eps * std
    
    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass
        Args:
            x: (B, C, T, H, W) video tensor
        Returns:
            reconstruction, mean, logvar
        """
        mean, logvar = self.encode(x)
        z = self.reparameterize(mean, logvar)
        reconstruction = self.decode(z)
        
        return reconstruction, mean, logvar
    
    def get_latent(self, x: torch.Tensor) -> torch.Tensor:
        """Get latent representation without decoding"""
        mean, logvar = self.encode(x)
        z = self.reparameterize(mean, logvar)
        return z


class TemporalAttention(nn.Module):
    """Temporal attention mechanism for video coherence"""
    
    def __init__(self, dim: int, num_heads: int = 8):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.scale = self.head_dim ** -0.5
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, T, C) tensor
        Returns:
            (B, T, C) tensor with temporal attention
        """
        B, T, C = x.shape
        
        qkv = self.qkv(x).reshape(B, T, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        
        # Attention
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = F.softmax(attn, dim=-1)
        
        out = (attn @ v).transpose(1, 2).reshape(B, T, C)
        out = self.proj(out)
        
        return out
