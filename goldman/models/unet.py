"""
Video U-Net for Goldman AI Diffusion Model
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from typing import Optional


class VideoUNet(nn.Module):
    """Video U-Net architecture for diffusion model"""
    
    def __init__(
        self,
        in_channels: int = 4,
        out_channels: int = 4,
        hidden_dim: int = 128,
        num_layers: int = 4,
        num_heads: int = 8,
        num_frames: int = 16,
        attention_type: str = "spatial_temporal",
    ):
        super().__init__()
        
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.num_frames = num_frames
        self.attention_type = attention_type
        
        # Time embedding
        self.time_embed = TimeEmbedding(hidden_dim)
        
        # Initial convolution
        self.conv_in = nn.Conv3d(in_channels, hidden_dim, kernel_size=3, padding=1)
        
        # Encoder (downsampling)
        self.down_blocks = nn.ModuleList()
        dim_mults = [1, 2, 4, 8]
        current_dim = hidden_dim
        
        for i, mult in enumerate(dim_mults):
            down_block = DownBlock(
                current_dim,
                current_dim * mult,
                num_heads,
                num_frames,
                attention_type,
                has_downsample=i < len(dim_mults) - 1
            )
            self.down_blocks.append(down_block)
            current_dim = current_dim * mult
        
        # Middle block
        self.middle_block = MiddleBlock(current_dim, num_heads, num_frames, attention_type)
        
        # Decoder (upsampling)
        self.up_blocks = nn.ModuleList()
        for i, mult in enumerate(reversed(dim_mults)):
            up_block = UpBlock(
                current_dim,
                hidden_dim * mult,
                num_heads,
                num_frames,
                attention_type,
                has_upsample=i < len(dim_mults) - 1
            )
            self.up_blocks.append(up_block)
            current_dim = hidden_dim * mult
        
        # Output convolution
        self.conv_out = nn.Conv3d(hidden_dim, out_channels, kernel_size=3, padding=1)
        
    def forward(
        self,
        x: torch.Tensor,
        timestep: torch.Tensor,
        context: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Forward pass
        Args:
            x: (B, C, T, H, W) latent tensor
            timestep: (B,) timestep tensor
            context: (B, seq_len, dim) text context tensor
        Returns:
            noise prediction
        """
        B, C, T, H, W = x.shape
        
        # Time embedding
        t_emb = self.time_embed(timestep)
        
        # Initial convolution
        h = self.conv_in(x)
        
        # Encoder
        skip_connections = []
        for down_block in self.down_blocks:
            h, skip = down_block(h, t_emb, context)
            skip_connections.append(skip)
        
        # Middle
        h = self.middle_block(h, t_emb, context)
        
        # Decoder
        for up_block in self.up_blocks:
            skip = skip_connections.pop()
            h = up_block(h, skip, t_emb, context)
        
        # Output
        h = self.conv_out(h)
        
        return h


class TimeEmbedding(nn.Module):
    """Sinusoidal time embedding"""
    
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.SiLU(),
            nn.Linear(dim * 4, dim)
        )
    
    def forward(self, timestep: torch.Tensor) -> torch.Tensor:
        """
        Args:
            timestep: (B,) tensor
        Returns:
            (B, dim) time embedding
        """
        half_dim = self.dim // 2
        embeddings = torch.log(torch.tensor(10000.0)) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=timestep.device) * -embeddings)
        embeddings = timestep[:, None] * embeddings[None, :]
        embeddings = torch.cat([embeddings.sin(), embeddings.cos()], dim=-1)
        
        return self.mlp(embeddings)


class DownBlock(nn.Module):
    """Downsampling block with attention"""
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        num_heads: int,
        num_frames: int,
        attention_type: str,
        has_downsample: bool = True,
    ):
        super().__init__()
        
        self.resnet1 = ResidualBlock3D(in_channels, out_channels)
        self.resnet2 = ResidualBlock3D(out_channels, out_channels)
        
        self.attention = VideoAttention(
            out_channels,
            num_heads,
            num_frames,
            attention_type
        )
        
        self.has_downsample = has_downsample
        if has_downsample:
            self.downsample = nn.Conv3d(out_channels, out_channels, kernel_size=3, stride=2, padding=1)
    
    def forward(
        self,
        x: torch.Tensor,
        t_emb: torch.Tensor,
        context: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.resnet1(x, t_emb)
        h = self.attention(h, context)
        h = self.resnet2(h, t_emb)
        
        if self.has_downsample:
            return self.downsample(h), h
        return h, h


class UpBlock(nn.Module):
    """Upsampling block with attention"""
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        num_heads: int,
        num_frames: int,
        attention_type: str,
        has_upsample: bool = True,
    ):
        super().__init__()
        
        self.resnet1 = ResidualBlock3D(in_channels + out_channels, out_channels)
        self.resnet2 = ResidualBlock3D(out_channels, out_channels)
        
        self.attention = VideoAttention(
            out_channels,
            num_heads,
            num_frames,
            attention_type
        )
        
        self.has_upsample = has_upsample
        if has_upsample:
            self.upsample = nn.ConvTranspose3d(out_channels, out_channels, kernel_size=3, stride=2, padding=1, output_padding=1)
    
    def forward(
        self,
        x: torch.Tensor,
        skip: torch.Tensor,
        t_emb: torch.Tensor,
        context: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        x = torch.cat([x, skip], dim=1)
        h = self.resnet1(x, t_emb)
        h = self.attention(h, context)
        h = self.resnet2(h, t_emb)
        
        if self.has_upsample:
            h = self.upsample(h)
        
        return h


class MiddleBlock(nn.Module):
    """Middle block with attention"""
    
    def __init__(self, channels: int, num_heads: int, num_frames: int, attention_type: str):
        super().__init__()
        
        self.resnet1 = ResidualBlock3D(channels, channels)
        self.attention = VideoAttention(channels, num_heads, num_frames, attention_type)
        self.resnet2 = ResidualBlock3D(channels, channels)
    
    def forward(
        self,
        x: torch.Tensor,
        t_emb: torch.Tensor,
        context: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        h = self.resnet1(x, t_emb)
        h = self.attention(h, context)
        h = self.resnet2(h, t_emb)
        return h


class ResidualBlock3D(nn.Module):
    """Residual block for 3D convolutions"""
    
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        
        self.conv1 = nn.Conv3d(in_channels, out_channels, kernel_size=3, padding=1)
        self.norm1 = nn.GroupNorm(8, out_channels)
        self.act1 = nn.SiLU()
        
        self.conv2 = nn.Conv3d(out_channels, out_channels, kernel_size=3, padding=1)
        self.norm2 = nn.GroupNorm(8, out_channels)
        self.act2 = nn.SiLU()
        
        # Skip connection
        if in_channels != out_channels:
            self.skip = nn.Conv3d(in_channels, out_channels, kernel_size=1)
        else:
            self.skip = nn.Identity()
    
    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        h = self.conv1(x)
        h = self.norm1(h)
        h = self.act1(h)
        
        h = self.conv2(h)
        h = self.norm2(h)
        h = h + self.skip(x)
        h = self.act2(h)
        
        return h


class VideoAttention(nn.Module):
    """Combined spatial and temporal attention"""
    
    def __init__(
        self,
        channels: int,
        num_heads: int,
        num_frames: int,
        attention_type: str = "spatial_temporal"
    ):
        super().__init__()
        
        self.channels = channels
        self.num_heads = num_heads
        self.attention_type = attention_type
        
        if attention_type == "spatial_temporal":
            self.spatial_attn = SpatialAttention(channels, num_heads)
            self.temporal_attn = TemporalAttention3D(channels, num_heads, num_frames)
        elif attention_type == "spatial":
            self.spatial_attn = SpatialAttention(channels, num_heads)
        elif attention_type == "temporal":
            self.temporal_attn = TemporalAttention3D(channels, num_heads, num_frames)
    
    def forward(self, x: torch.Tensor, context: Optional[torch.Tensor] = None) -> torch.Tensor:
        if self.attention_type == "spatial_temporal":
            x = self.spatial_attn(x, context)
            x = self.temporal_attn(x, context)
        elif self.attention_type == "spatial":
            x = self.spatial_attn(x, context)
        elif self.attention_type == "temporal":
            x = self.temporal_attn(x, context)
        
        return x


class SpatialAttention(nn.Module):
    """Spatial attention for each frame"""
    
    def __init__(self, channels: int, num_heads: int):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = channels // num_heads
        
        self.qkv = nn.Conv3d(channels, channels * 3, kernel_size=1)
        self.proj = nn.Conv3d(channels, channels, kernel_size=1)
        self.scale = self.head_dim ** -0.5
    
    def forward(self, x: torch.Tensor, context: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, C, T, H, W = x.shape
        
        qkv = self.qkv(x).reshape(B, 3, self.num_heads, self.head_dim, T, H, W)
        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]
        
        # Reshape for attention
        q = rearrange(q, 'b h d t h w -> (b t) h (h w) d')
        k = rearrange(k, 'b h d t h w -> (b t) h (h w) d')
        v = rearrange(v, 'b h d t h w -> (b t) h (h w) d')
        
        # Attention
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = F.softmax(attn, dim=-1)
        
        out = (attn @ v)
        out = rearrange(out, '(b t) h (h w) d -> b h d t h w', b=B, t=T, h=H, w=W)
        out = rearrange(out, 'b h d t h w -> b (h d) t h w')
        
        out = self.proj(out)
        
        return out


class TemporalAttention3D(nn.Module):
    """Temporal attention across frames"""
    
    def __init__(self, channels: int, num_heads: int, num_frames: int):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = channels // num_heads
        
        self.qkv = nn.Conv3d(channels, channels * 3, kernel_size=1)
        self.proj = nn.Conv3d(channels, channels, kernel_size=1)
        self.scale = self.head_dim ** -0.5
    
    def forward(self, x: torch.Tensor, context: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, C, T, H, W = x.shape
        
        qkv = self.qkv(x).reshape(B, 3, self.num_heads, self.head_dim, T, H, W)
        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]
        
        # Reshape for temporal attention
        q = rearrange(q, 'b h d t h w -> (b h w) h t d')
        k = rearrange(k, 'b h d t h w -> (b h w) h t d')
        v = rearrange(v, 'b h d t h w -> (b h w) h t d')
        
        # Attention
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = F.softmax(attn, dim=-1)
        
        out = (attn @ v)
        out = rearrange(out, '(b h w) h t d -> b h d t h w', b=B, h=H, w=W)
        out = rearrange(out, 'b h d t h w -> b (h d) t h w')
        
        out = self.proj(out)
        
        return out
