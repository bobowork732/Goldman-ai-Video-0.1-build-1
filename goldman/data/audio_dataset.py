"""
Audio dataset for Goldman AI
"""

import torch
from torch.utils.data import Dataset
from pathlib import Path
from typing import List
import numpy as np
import soundfile as sf
import librosa


class AudioDataset(Dataset):
    """Dataset for loading audio files"""
    
    def __init__(
        self,
        data_path: str,
        sample_rate: int = 16000,
        duration: float = 5.0,
        split: str = "train",
    ):
        self.data_path = Path(data_path) / split
        self.sample_rate = sample_rate
        self.duration = duration
        self.target_length = int(sample_rate * duration)
        self.split = split
        
        # Collect audio files
        self.audio_files = self._collect_audio_files()
        
    def _collect_audio_files(self) -> List[Path]:
        """Collect all audio files from the dataset path"""
        audio_extensions = ['.wav', '.mp3', '.flac', '.ogg', '.m4a']
        audio_files = []
        
        if self.data_path.exists():
            for ext in audio_extensions:
                audio_files.extend(self.data_path.glob(f"*{ext}"))
                audio_files.extend(self.data_path.glob(f"*{ext.upper()}"))
        
        return sorted(audio_files)
    
    def load_audio(self, audio_path: Path) -> torch.Tensor:
        """
        Load and preprocess audio
        Args:
            audio_path: path to audio file
        Returns:
            (T,) tensor of audio samples
        """
        # Load audio
        audio, sr = sf.read(str(audio_path))
        
        # Convert to mono if stereo
        if len(audio.shape) > 1:
            audio = np.mean(audio, axis=1)
        
        # Resample if necessary
        if sr != self.sample_rate:
            audio = librosa.resample(audio, orig_sr=sr, target_sr=self.sample_rate)
        
        # Normalize
        audio = audio.astype(np.float32)
        if np.max(np.abs(audio)) > 0:
            audio = audio / np.max(np.abs(audio))
        
        # Pad or truncate to target length
        if len(audio) < self.target_length:
            # Pad with zeros
            padding = np.zeros(self.target_length - len(audio))
            audio = np.concatenate([audio, padding])
        else:
            # Truncate
            audio = audio[:self.target_length]
        
        # Convert to tensor
        audio = torch.from_numpy(audio)
        
        return audio
    
    def get_mel_spectrogram(self, audio: torch.Tensor) -> torch.Tensor:
        """
        Convert audio to mel spectrogram
        Args:
            audio: (T,) audio tensor
        Returns:
            (n_mels, T) mel spectrogram tensor
        """
        import torchaudio.transforms as T
        
        mel_transform = T.MelSpectrogram(
            sample_rate=self.sample_rate,
            n_fft=1024,
            hop_length=512,
            n_mels=80
        )
        
        mel = mel_transform(audio.unsqueeze(0))  # (1, n_mels, T)
        return mel.squeeze(0)  # (n_mels, T)
    
    def __len__(self) -> int:
        return len(self.audio_files)
    
    def __getitem__(self, idx: int) -> torch.Tensor:
        """Get audio sample"""
        audio_path = self.audio_files[idx]
        audio = self.load_audio(audio_path)
        return audio  # (T,)
