"""
Main dataset class for Goldman AI
"""

import os
import torch
from torch.utils.data import Dataset, DataLoader
from typing import Optional, List, Dict, Any, Union
from pathlib import Path
import json

from goldman.data.video_dataset import VideoDataset
from goldman.data.image_dataset import ImageDataset
from goldman.data.audio_dataset import AudioDataset
from goldman.data.prompt_dataset import PromptDataset


class GoldmanDataset(Dataset):
    """
    Main dataset class that combines video, image, audio, and prompt data
    """
    
    def __init__(
        self,
        dataset_path: str = "Goldman/",
        image_size: int = 256,
        num_frames: int = 16,
        enable_audio: bool = True,
        split: str = "train",
    ):
        self.dataset_path = Path(dataset_path)
        self.image_size = image_size
        self.num_frames = num_frames
        self.enable_audio = enable_audio
        self.split = split
        
        # Create dataset folders if they don't exist
        self._create_dataset_structure()
        
        # Initialize sub-datasets
        self.video_dataset = VideoDataset(
            str(self.dataset_path / "videos"),
            image_size=image_size,
            num_frames=num_frames,
            split=split
        )
        
        self.image_dataset = ImageDataset(
            str(self.dataset_path / "images"),
            image_size=image_size,
            split=split
        )
        
        if enable_audio:
            self.audio_dataset = AudioDataset(
                str(self.dataset_path / "audio"),
                sample_rate=16000,
                split=split
            )
        else:
            self.audio_dataset = None
        
        self.prompt_dataset = PromptDataset(
            str(self.dataset_path / "prompts"),
            split=split
        )
        
        # Load metadata
        self.metadata = self._load_metadata()
        
    def _create_dataset_structure(self):
        """Create dataset folder structure"""
        folders = [
            "videos",
            "images", 
            "audio",
            "prompts",
            "metadata"
        ]
        
        for folder in folders:
            folder_path = self.dataset_path / folder
            folder_path.mkdir(parents=True, exist_ok=True)
            
            # Create train/val/test splits
            for split in ["train", "val", "test"]:
                (folder_path / split).mkdir(parents=True, exist_ok=True)
    
    def _load_metadata(self) -> Dict[str, Any]:
        """Load dataset metadata"""
        metadata_path = self.dataset_path / "metadata" / f"{self.split}.json"
        
        if metadata_path.exists():
            with open(metadata_path, 'r') as f:
                return json.load(f)
        else:
            # Create default metadata
            metadata = {
                "total_samples": 0,
                "video_samples": len(self.video_dataset),
                "image_samples": len(self.image_dataset),
                "audio_samples": len(self.audio_dataset) if self.audio_dataset else 0,
                "prompt_samples": len(self.prompt_dataset),
                "samples": []
            }
            return metadata
    
    def _save_metadata(self):
        """Save dataset metadata"""
        metadata_path = self.dataset_path / "metadata" / f"{self.split}.json"
        with open(metadata_path, 'w') as f:
            json.dump(self.metadata, f, indent=2)
    
    def add_sample(
        self,
        video_path: Optional[str] = None,
        image_path: Optional[str] = None,
        audio_path: Optional[str] = None,
        prompt: Optional[str] = None,
        style: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ):
        """Add a new sample to the dataset"""
        sample = {
            "video_path": video_path,
            "image_path": image_path,
            "audio_path": audio_path,
            "prompt": prompt,
            "style": style,
            "metadata": metadata or {}
        }
        
        self.metadata["samples"].append(sample)
        self.metadata["total_samples"] += 1
        self._save_metadata()
    
    def __len__(self) -> int:
        return max(
            len(self.video_dataset),
            len(self.image_dataset),
            len(self.prompt_dataset)
        )
    
    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """Get a sample from the dataset"""
        sample = {}
        
        # Get video data
        if idx < len(self.video_dataset):
            sample["video"] = self.video_dataset[idx]
        
        # Get image data
        if idx < len(self.image_dataset):
            sample["image"] = self.image_dataset[idx]
        
        # Get audio data
        if self.audio_dataset and idx < len(self.audio_dataset):
            sample["audio"] = self.audio_dataset[idx]
        
        # Get prompt data
        if idx < len(self.prompt_dataset):
            sample["prompt"] = self.prompt_dataset[idx]
        
        return sample
    
    def get_dataloader(
        self,
        batch_size: int = 1,
        num_workers: int = 4,
        shuffle: bool = True,
    ) -> DataLoader:
        """Get a DataLoader for this dataset"""
        return DataLoader(
            self,
            batch_size=batch_size,
            num_workers=num_workers,
            shuffle=shuffle,
            collate_fn=self._collate_fn
        )
    
    def _collate_fn(self, batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Custom collate function for batching"""
        collated = {}
        
        # Collect videos
        videos = [item.get("video") for item in batch if item.get("video") is not None]
        if videos:
            collated["video"] = torch.stack(videos)
        
        # Collect images
        images = [item.get("image") for item in batch if item.get("image") is not None]
        if images:
            collated["image"] = torch.stack(images)
        
        # Collect audio
        audios = [item.get("audio") for item in batch if item.get("audio") is not None]
        if audios:
            # Pad audio to same length
            max_len = max(audio.shape[0] for audio in audios)
            padded_audios = []
            for audio in audios:
                if audio.shape[0] < max_len:
                    padding = torch.zeros(max_len - audio.shape[0])
                    audio = torch.cat([audio, padding])
                padded_audios.append(audio)
            collated["audio"] = torch.stack(padded_audios)
        
        # Collect prompts
        prompts = [item.get("prompt", "") for item in batch]
        collated["prompt"] = prompts
        
        return collated
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get dataset statistics"""
        return {
            "total_samples": self.__len__(),
            "video_samples": len(self.video_dataset),
            "image_samples": len(self.image_dataset),
            "audio_samples": len(self.audio_dataset) if self.audio_dataset else 0,
            "prompt_samples": len(self.prompt_dataset),
            "image_size": self.image_size,
            "num_frames": self.num_frames,
            "enable_audio": self.enable_audio,
            "split": self.split
        }
