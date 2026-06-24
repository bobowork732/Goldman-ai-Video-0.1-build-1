"""
Audio utilities for Goldman AI
"""

import torch
import torch.nn as nn
import numpy as np
import soundfile as sf
import librosa
from typing import Optional, Tuple
from pathlib import Path


class AudioProcessor:
    """Audio processing utilities"""
    
    def __init__(
        self,
        sample_rate: int = 16000,
        n_fft: int = 1024,
        hop_length: int = 512,
        n_mels: int = 80,
    ):
        self.sample_rate = sample_rate
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.n_mels = n_mels
        
        # Mel spectrogram transform
        self.mel_transform = None
        self._setup_transforms()
    
    def _setup_transforms(self):
        """Setup audio transforms"""
        try:
            import torchaudio.transforms as T
            self.mel_transform = T.MelSpectrogram(
                sample_rate=self.sample_rate,
                n_fft=self.n_fft,
                hop_length=self.hop_length,
                n_mels=self.n_mels,
            )
        except ImportError:
            print("torchaudio not available, using librosa for mel spectrogram")
    
    def load_audio(self, audio_path: str) -> Tuple[np.ndarray, int]:
        """
        Load audio file
        Args:
            audio_path: path to audio file
        Returns:
            (audio, sample_rate) tuple
        """
        audio, sr = sf.read(audio_path)
        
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
        
        return audio, self.sample_rate
    
    def get_mel_spectrogram(self, audio: np.ndarray) -> np.ndarray:
        """
        Convert audio to mel spectrogram
        Args:
            audio: (T,) audio array
        Returns:
            (n_mels, T) mel spectrogram
        """
        if self.mel_transform is not None:
            # Use torchaudio
            audio_tensor = torch.from_numpy(audio).unsqueeze(0)
            mel = self.mel_transform(audio_tensor)
            mel = mel.squeeze(0).numpy()
        else:
            # Use librosa
            mel = librosa.feature.melspectrogram(
                y=audio,
                sr=self.sample_rate,
                n_fft=self.n_fft,
                hop_length=self.hop_length,
                n_mels=self.n_mels,
            )
            mel = librosa.power_to_db(mel, ref=np.max)
        
        return mel
    
    def get_audio_features(self, audio: np.ndarray) -> torch.Tensor:
        """
        Get audio features for model input
        Args:
            audio: (T,) audio array
        Returns:
            (T, n_mels) audio features tensor
        """
        mel = self.get_mel_spectrogram(audio)
        mel_tensor = torch.from_numpy(mel).float()
        
        # Transpose to (T, n_mels)
        mel_tensor = mel_tensor.transpose(0, 1)
        
        return mel_tensor
    
    def pad_or_truncate(self, audio: np.ndarray, target_length: int) -> np.ndarray:
        """
        Pad or truncate audio to target length
        Args:
            audio: (T,) audio array
            target_length: target length in samples
        Returns:
            (target_length,) audio array
        """
        current_length = len(audio)
        
        if current_length < target_length:
            # Pad with zeros
            padding = np.zeros(target_length - current_length)
            audio = np.concatenate([audio, padding])
        elif current_length > target_length:
            # Truncate
            audio = audio[:target_length]
        
        return audio
    
    def add_audio_to_video(
        self,
        video_path: str,
        audio_path: str,
        output_path: str,
    ):
        """
        Add audio track to video
        Args:
            video_path: path to video file
            audio_path: path to audio file
            output_path: path to output video file
        """
        try:
            from moviepy.editor import VideoFileClip, AudioFileClip
            
            # Load video and audio
            video = VideoFileClip(video_path)
            audio = AudioFileClip(audio_path)
            
            # Set audio duration to match video
            audio = audio.set_duration(video.duration)
            
            # Add audio to video
            final_video = video.set_audio(audio)
            
            # Write output
            final_video.write_videofile(
                output_path,
                codec='libx264',
                audio_codec='aac',
                fps=video.fps,
            )
            
            # Close clips
            video.close()
            audio.close()
            final_video.close()
            
        except ImportError:
            print("moviepy not available, cannot add audio to video")
    
    def extract_audio_from_video(
        self,
        video_path: str,
        output_path: str,
    ):
        """
        Extract audio from video
        Args:
            video_path: path to video file
            output_path: path to output audio file
        """
        try:
            from moviepy.editor import VideoFileClip
            
            # Load video
            video = VideoFileClip(video_path)
            
            # Extract audio
            audio = video.audio
            audio.write_audiofile(output_path)
            
            # Close
            video.close()
            audio.close()
            
        except ImportError:
            print("moviepy not available, cannot extract audio from video")


class VideoAudioSync:
    """Video and audio synchronization utilities"""
    
    def __init__(
        self,
        sample_rate: int = 16000,
        fps: int = 16,
    ):
        self.sample_rate = sample_rate
        self.fps = fps
        self.samples_per_frame = sample_rate // fps
    
    def sync_audio_to_video(
        self,
        audio: np.ndarray,
        num_frames: int,
    ) -> np.ndarray:
        """
        Synchronize audio to video frames
        Args:
            audio: (T,) audio array
            num_frames: number of video frames
        Returns:
            (num_frames, samples_per_frame) synchronized audio
        """
        target_length = num_frames * self.samples_per_frame
        
        # Pad or truncate audio
        audio = self._pad_or_truncate(audio, target_length)
        
        # Reshape to frames
        audio_frames = audio.reshape(num_frames, self.samples_per_frame)
        
        return audio_frames
    
    def _pad_or_truncate(self, audio: np.ndarray, target_length: int) -> np.ndarray:
        """Pad or truncate audio to target length"""
        current_length = len(audio)
        
        if current_length < target_length:
            # Loop audio
            repeats = (target_length // current_length) + 1
            audio = np.tile(audio, repeats)[:target_length]
        elif current_length > target_length:
            # Truncate
            audio = audio[:target_length]
        
        return audio
    
    def detect_audio_peaks(
        self,
        audio: np.ndarray,
        threshold: float = 0.5,
    ) -> np.ndarray:
        """
        Detect audio peaks for motion synchronization
        Args:
            audio: (T,) audio array
            threshold: peak detection threshold
        Returns:
            (T,) boolean array of peak locations
        """
        # Compute RMS energy
        frame_length = self.samples_per_frame
        num_frames = len(audio) // frame_length
        
        rms = []
        for i in range(num_frames):
            frame = audio[i * frame_length:(i + 1) * frame_length]
            rms_energy = np.sqrt(np.mean(frame ** 2))
            rms.append(rms_energy)
        
        rms = np.array(rms)
        
        # Detect peaks
        peaks = rms > (np.mean(rms) + threshold * np.std(rms))
        
        return peaks
    
    def generate_motion_from_audio(
        self,
        audio: np.ndarray,
        motion_intensity: float = 1.0,
    ) -> torch.Tensor:
        """
        Generate motion parameters from audio
        Args:
            audio: (T,) audio array
            motion_intensity: intensity of motion
        Returns:
            (num_frames, motion_dim) motion tensor
        """
        # Detect peaks
        peaks = self.detect_audio_peaks(audio)
        
        # Generate motion parameters
        num_frames = len(peaks)
        motion_dim = 4  # scale, shift, rotation, deformation
        
        motion = np.zeros((num_frames, motion_dim))
        
        # Set motion based on peaks
        motion[peaks, 0] = 1.0 + motion_intensity * 0.1  # scale
        motion[peaks, 1] = motion_intensity * 0.05  # shift
        motion[peaks, 2] = motion_intensity * 0.02  # rotation
        motion[peaks, 3] = motion_intensity * 0.03  # deformation
        
        # Smooth motion
        from scipy.ndimage import gaussian_filter1d
        for i in range(motion_dim):
            motion[:, i] = gaussian_filter1d(motion[:, i], sigma=1.0)
        
        motion_tensor = torch.from_numpy(motion).float()
        
        return motion_tensor
    
    def align_audio_with_video_motion(
        self,
        audio: np.ndarray,
        video_motion: torch.Tensor,
    ) -> np.ndarray:
        """
        Align audio with video motion
        Args:
            audio: (T,) audio array
            video_motion: (num_frames, motion_dim) motion tensor
        Returns:
            aligned audio
        """
        num_frames = video_motion.shape[0]
        target_length = num_frames * self.samples_per_frame
        
        # Sync audio to video
        aligned_audio = self.sync_audio_to_video(audio, num_frames)
        
        return aligned_audio
    
    def calculate_sync_score(
        self,
        audio: np.ndarray,
        video_motion: torch.Tensor,
    ) -> float:
        """
        Calculate synchronization score between audio and video motion
        Args:
            audio: (T,) audio array
            video_motion: (num_frames, motion_dim) motion tensor
        Returns:
            sync score (0-1)
        """
        # Detect audio peaks
        audio_peaks = self.detect_audio_peaks(audio)
        
        # Detect motion peaks
        motion_magnitude = torch.norm(video_motion, dim=1).numpy()
        motion_threshold = np.mean(motion_magnitude) + 0.5 * np.std(motion_magnitude)
        motion_peaks = motion_magnitude > motion_threshold
        
        # Calculate correlation
        min_length = min(len(audio_peaks), len(motion_peaks))
        correlation = np.corrcoef(
            audio_peaks[:min_length],
            motion_peaks[:min_length]
        )[0, 1]
        
        # Normalize to 0-1
        sync_score = (correlation + 1) / 2
        
        return sync_score
