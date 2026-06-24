"""
Prompt dataset for Goldman AI
"""

import torch
from torch.utils.data import Dataset
from pathlib import Path
from typing import List, Dict, Any
import json


class PromptDataset(Dataset):
    """Dataset for loading text prompts"""
    
    def __init__(
        self,
        data_path: str,
        split: str = "train",
    ):
        self.data_path = Path(data_path) / split
        self.split = split
        
        # Load prompts
        self.prompts = self._load_prompts()
        
    def _load_prompts(self) -> List[Dict[str, Any]]:
        """Load prompts from JSON file or text files"""
        prompts = []
        
        # Try to load from JSON file first
        json_path = self.data_path / "prompts.json"
        if json_path.exists():
            with open(json_path, 'r') as f:
                data = json.load(f)
                if isinstance(data, list):
                    prompts = data
                elif isinstance(data, dict):
                    prompts = data.get("prompts", [])
        
        # If no JSON, try to load from individual text files
        if not prompts and self.data_path.exists():
            for txt_file in self.data_path.glob("*.txt"):
                with open(txt_file, 'r') as f:
                    content = f.read().strip()
                    if content:
                        prompts.append({
                            "text": content,
                            "file": txt_file.name
                        })
        
        # If no prompts found, use default prompts
        if not prompts:
            prompts = self._get_default_prompts()
        
        return prompts
    
    def _get_default_prompts(self) -> List[Dict[str, Any]]:
        """Get default prompts for training"""
        default_prompts = [
            {"text": "A person walking down the street", "style": "real_life"},
            {"text": "A dog running in the park", "style": "real_life"},
            {"text": "A bird flying in the sky", "style": "real_life"},
            {"text": "A car driving on the road", "style": "real_life"},
            {"text": "A person dancing to music", "style": "real_life"},
            {"text": "A cat jumping over a fence", "style": "real_life"},
            {"text": "A horse galloping across a field", "style": "real_life"},
            {"text": "A person swimming in a pool", "style": "real_life"},
            {"text": "A tree swaying in the wind", "style": "real_life"},
            {"text": "A boat sailing on the ocean", "style": "real_life"},
        ]
        return default_prompts
    
    def __len__(self) -> int:
        return len(self.prompts)
    
    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """Get prompt sample"""
        return self.prompts[idx]
    
    def add_prompt(self, text: str, style: str = "real_life", metadata: Dict[str, Any] = None):
        """Add a new prompt to the dataset"""
        prompt = {
            "text": text,
            "style": style,
            "metadata": metadata or {}
        }
        self.prompts.append(prompt)
        
        # Save to JSON file
        json_path = self.data_path / "prompts.json"
        json_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(json_path, 'w') as f:
            json.dump(self.prompts, f, indent=2)
