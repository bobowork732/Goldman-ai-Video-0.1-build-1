"""
Style Encoder for Goldman AI
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, List


class StyleEncoder(nn.Module):
    """Style encoder for different animation styles"""
    
    def __init__(
        self,
        style_dim: int = 128,
        num_styles: int = 5,
        style_names: Optional[List[str]] = None,
    ):
        super().__init__()
        
        self.style_dim = style_dim
        self.num_styles = num_styles
        
        if style_names is None:
            style_names = ["real_life", "3d_cartoon", "3d_stick_figure", "2d_cartoon", "2d_stick_figure"]
        
        self.style_names = style_names
        self.style_to_idx = {name: idx for idx, name in enumerate(style_names)}
        
        # Style embeddings
        self.style_embeddings = nn.Parameter(torch.randn(num_styles, style_dim))
        
        # Style encoder network
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3),
            nn.GroupNorm(8, 64),
            nn.SiLU(),
            
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, 128),
            nn.SiLU(),
            
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, 256),
            nn.SiLU(),
            
            nn.Conv2d(256, 512, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, 512),
            nn.SiLU(),
            
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(512, style_dim),
        )
        
        # Style classification head
        self.style_classifier = nn.Sequential(
            nn.Linear(style_dim, style_dim // 2),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(style_dim // 2, num_styles),
        )
        
    def get_style_embedding(self, style_name: str) -> torch.Tensor:
        """Get style embedding by name"""
        if style_name not in self.style_to_idx:
            raise ValueError(f"Unknown style: {style_name}. Available styles: {list(self.style_to_idx.keys())}")
        
        idx = self.style_to_idx[style_name]
        return self.style_embeddings[idx]
    
    def encode_style(self, image: torch.Tensor) -> torch.Tensor:
        """
        Encode style from reference image
        Args:
            image: (B, C, H, W) reference image
        Returns:
            style embedding (B, style_dim)
        """
        return self.encoder(image)
    
    def classify_style(self, image: torch.Tensor) -> torch.Tensor:
        """
        Classify style from image
        Args:
            image: (B, C, H, W) image
        Returns:
            style logits (B, num_styles)
        """
        style_emb = self.encode_style(image)
        return self.style_classifier(style_emb)
    
    def forward(
        self,
        style_name: Optional[str] = None,
        reference_image: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Get style embedding
        Args:
            style_name: name of predefined style
            reference_image: reference image for style extraction
        Returns:
            style embedding
        """
        if style_name is not None:
            return self.get_style_embedding(style_name)
        elif reference_image is not None:
            return self.encode_style(reference_image)
        else:
            # Default to real_life style
            return self.get_style_embedding("real_life")


class StyleTransfer(nn.Module):
    """Style transfer module for applying styles to videos"""
    
    def __init__(
        self,
        latent_dim: int = 4,
        style_dim: int = 128,
    ):
        super().__init__()
        
        self.latent_dim = latent_dim
        self.style_dim = style_dim
        
        # Style modulation network
        self.style_modulation = nn.Sequential(
            nn.Linear(style_dim, style_dim),
            nn.SiLU(),
            nn.Linear(style_dim, latent_dim * 2),  # scale and shift
        )
        
        # Style attention
        self.style_attention = StyleAttention(latent_dim, style_dim)
        
    def apply_style(
        self,
        latent: torch.Tensor,
        style_embedding: torch.Tensor,
    ) -> torch.Tensor:
        """
        Apply style to latent representation
        Args:
            latent: (B, C, T, H, W) latent tensor
            style_embedding: (B, style_dim) style embedding
        Returns:
            style-modified latent
        """
        B, C, T, H, W = latent.shape
        
        # Get scale and shift
        scale_shift = self.style_modulation(style_embedding)
        scale = scale_shift[:, :C].view(B, C, 1, 1, 1)
        shift = scale_shift[:, C:].view(B, C, 1, 1, 1)
        
        # Apply modulation
        latent = latent * scale + shift
        
        # Apply style attention
        latent = self.style_attention(latent, style_embedding)
        
        return latent
    
    def forward(
        self,
        latent: torch.Tensor,
        style_embedding: torch.Tensor,
    ) -> torch.Tensor:
        """Forward pass"""
        return self.apply_style(latent, style_embedding)


class StyleAttention(nn.Module):
    """Style-based attention mechanism"""
    
    def __init__(self, latent_dim: int, style_dim: int):
        super().__init__()
        
        self.latent_dim = latent_dim
        self.style_dim = style_dim
        
        self.to_q = nn.Conv3d(latent_dim, latent_dim, kernel_size=1)
        self.to_k = nn.Linear(style_dim, latent_dim)
        self.to_v = nn.Linear(style_dim, latent_dim)
        self.to_out = nn.Conv3d(latent_dim, latent_dim, kernel_size=1)
        
        self.scale = latent_dim ** -0.5
    
    def forward(
        self,
        latent: torch.Tensor,
        style_embedding: torch.Tensor,
    ) -> torch.Tensor:
        """
        Apply style attention to latent
        Args:
            latent: (B, C, T, H, W) latent tensor
            style_embedding: (B, style_dim) style embedding
        Returns:
            style-attended latent
        """
        B, C, T, H, W = latent.shape
        
        # Query from latent
        q = self.to_q(latent)  # (B, C, T, H, W)
        q = rearrange(q, 'b c t h w -> b (t h w) c')
        
        # Key and value from style
        k = self.to_k(style_embedding)  # (B, C)
        k = k.unsqueeze(1)  # (B, 1, C)
        
        v = self.to_v(style_embedding)  # (B, C)
        v = v.unsqueeze(1)  # (B, 1, C)
        
        # Attention
        attn = (q @ k.transpose(-2, -1)) * self.scale  # (B, THW, 1)
        attn = F.softmax(attn, dim=-1)
        
        out = attn @ v  # (B, THW, C)
        out = rearrange(out, 'b (t h w) c -> b c t h w', t=T, h=H, w=W)
        
        out = self.to_out(out)
        
        return out + latent  # Residual connection


def get_style_params(style_name: str) -> dict:
    """Get style-specific parameters"""
    style_params = {
        "real_life": {
            "color_saturation": 1.0,
            "edge_sharpness": 1.0,
            "motion_intensity": 1.0,
            "texture_detail": 1.0,
        },
        "3d_cartoon": {
            "color_saturation": 1.3,
            "edge_sharpness": 0.8,
            "motion_intensity": 0.9,
            "texture_detail": 0.7,
        },
        "3d_stick_figure": {
            "color_saturation": 1.2,
            "edge_sharpness": 1.5,
            "motion_intensity": 1.1,
            "texture_detail": 0.3,
        },
        "2d_cartoon": {
            "color_saturation": 1.4,
            "edge_sharpness": 1.2,
            "motion_intensity": 0.8,
            "texture_detail": 0.5,
        },
        "2d_stick_figure": {
            "color_saturation": 1.1,
            "edge_sharpness": 1.8,
            "motion_intensity": 1.2,
            "texture_detail": 0.2,
        },
    }
    
    return style_params.get(style_name, style_params["real_life"])
