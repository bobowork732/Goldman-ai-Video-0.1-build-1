"""
Image dataset for Goldman AI
"""

import torch
from torch.utils.data import Dataset
from pathlib import Path
from typing import List
from PIL import Image
import numpy as np


class ImageDataset(Dataset):
    """Dataset for loading image files"""
    
    def __init__(
        self,
        data_path: str,
        image_size: int = 256,
        split: str = "train",
    ):
        self.data_path = Path(data_path) / split
        self.image_size = image_size
        self.split = split
        
        # Collect image files
        self.image_files = self._collect_image_files()
        
    def _collect_image_files(self) -> List[Path]:
        """Collect all image files from the dataset path"""
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp']
        image_files = []
        
        if self.data_path.exists():
            for ext in image_extensions:
                image_files.extend(self.data_path.glob(f"*{ext}"))
                image_files.extend(self.data_path.glob(f"*{ext.upper()}"))
        
        return sorted(image_files)
    
    def load_image(self, image_path: Path) -> torch.Tensor:
        """
        Load and preprocess image
        Args:
            image_path: path to image file
        Returns:
            (C, H, W) tensor
        """
        image = Image.open(image_path).convert('RGB')
        image = image.resize((self.image_size, self.image_size))
        image = np.array(image).astype(np.float32) / 255.0
        image = torch.from_numpy(image).permute(2, 0, 1)  # (C, H, W)
        
        return image
    
    def __len__(self) -> int:
        return len(self.image_files)
    
    def __getitem__(self, idx: int) -> torch.Tensor:
        """Get image sample"""
        image_path = self.image_files[idx]
        image = self.load_image(image_path)
        return image  # (C, H, W)
