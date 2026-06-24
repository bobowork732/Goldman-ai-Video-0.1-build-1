"""
Video dataset for Goldman AI
"""

import os
import torch
from torch.utils.data import Dataset
from pathlib import Path
from typing import Optional, List, Tuple
import cv2
import numpy as np
from PIL import Image


class VideoDataset(Dataset):
    """Dataset for loading video files (MP4, GIF)"""
    
    def __init__(
        self,
        data_path: str,
        image_size: int = 256,
        num_frames: int = 16,
        split: str = "train",
    ):
        self.data_path = Path(data_path) / split
        self.image_size = image_size
        self.num_frames = num_frames
        self.split = split
        
        # Collect video files
        self.video_files = self._collect_video_files()
        
    def _collect_video_files(self) -> List[Path]:
        """Collect all video files from the dataset path"""
        video_extensions = ['.mp4', '.gif', '.avi', '.mov', '.webm']
        video_files = []
        
        if self.data_path.exists():
            for ext in video_extensions:
                video_files.extend(self.data_path.glob(f"*{ext}"))
                video_files.extend(self.data_path.glob(f"*{ext.upper()}"))
        
        return sorted(video_files)
    
    def load_video(self, video_path: Path) -> torch.Tensor:
        """
        Load video file and extract frames
        Args:
            video_path: path to video file
        Returns:
            (T, C, H, W) tensor of frames
        """
        cap = cv2.VideoCapture(str(video_path))
        
        frames = []
        frame_count = 0
        
        while frame_count < self.num_frames:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Convert BGR to RGB
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Resize
            frame = cv2.resize(frame, (self.image_size, self.image_size))
            
            # Normalize to [0, 1]
            frame = frame.astype(np.float32) / 255.0
            
            frames.append(frame)
            frame_count += 1
        
        cap.release()
        
        # Pad or truncate to num_frames
        if len(frames) < self.num_frames:
            # Repeat last frame
            while len(frames) < self.num_frames:
                frames.append(frames[-1])
        else:
            frames = frames[:self.num_frames]
        
        # Convert to tensor
        frames = np.array(frames)  # (T, H, W, C)
        frames = torch.from_numpy(frames).permute(0, 3, 1, 2)  # (T, C, H, W)
        
        return frames
    
    def load_gif(self, gif_path: Path) -> torch.Tensor:
        """
        Load GIF file and extract frames
        Args:
            gif_path: path to GIF file
        Returns:
            (T, C, H, W) tensor of frames
        """
        from PIL import Image as PILImage
        
        gif = PILImage.open(gif_path)
        frames = []
        
        try:
            while True:
                frame = gif.copy()
                frame = frame.convert('RGB')
                frame = frame.resize((self.image_size, self.image_size))
                frame = np.array(frame).astype(np.float32) / 255.0
                frames.append(frame)
                gif.seek(len(frames))
        except EOFError:
            pass
        
        # Pad or truncate to num_frames
        if len(frames) < self.num_frames:
            while len(frames) < self.num_frames:
                frames.append(frames[-1])
        else:
            frames = frames[:self.num_frames]
        
        # Convert to tensor
        frames = np.array(frames)
        frames = torch.from_numpy(frames).permute(0, 3, 1, 2)
        
        return frames
    
    def __len__(self) -> int:
        return len(self.video_files)
    
    def __getitem__(self, idx: int) -> torch.Tensor:
        """Get video sample"""
        video_path = self.video_files[idx]
        
        # Load based on file extension
        if video_path.suffix.lower() == '.gif':
            video = self.load_gif(video_path)
        else:
            video = self.load_video(video_path)
        
        return video  # (T, C, H, W)
