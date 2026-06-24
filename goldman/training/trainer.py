"""
Training pipeline for Goldman AI
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from pathlib import Path
from typing import Optional, Dict, Any, Callable
from tqdm import tqdm
import wandb
from tensorboardX import SummaryWriter

from goldman.config import GoldmanConfig
from goldman.models import VideoVAE, VideoUNet, VideoDiffusion, StyleEncoder
from goldman.data import GoldmanDataset


class GoldmanTrainer:
    """Trainer for Goldman AI model"""
    
    def __init__(
        self,
        config: GoldmanConfig,
        model: Optional[VideoDiffusion] = None,
        vae: Optional[VideoVAE] = None,
        unet: Optional[VideoUNet] = None,
        style_encoder: Optional[StyleEncoder] = None,
    ):
        self.config = config
        
        # Initialize models
        if model is None:
            vae = VideoVAE(
                in_channels=3,
                latent_channels=config.vae_latent_channels,
                hidden_dim=config.hidden_dim,
                num_frames=config.num_frames,
                image_size=config.image_size,
            )
            
            unet = VideoUNet(
                in_channels=config.latent_dim,
                out_channels=config.latent_dim,
                hidden_dim=config.hidden_dim,
                num_layers=config.num_layers,
                num_heads=config.num_heads,
                num_frames=config.num_frames,
                attention_type=config.attention_type,
            )
            
            model = VideoDiffusion(
                unet=unet,
                vae=vae,
                num_inference_steps=config.num_inference_steps,
                num_train_steps=config.num_train_steps,
                beta_start=config.beta_start,
                beta_end=config.beta_end,
                beta_schedule=config.beta_schedule,
            )
        
        self.model = model
        self.vae = vae if vae is not None else model.vae
        self.unet = unet if unet is not None else model.unet
        self.style_encoder = style_encoder
        
        # Move to device
        self.device = torch.device(config.device)
        self.model.to(self.device)
        if self.style_encoder:
            self.style_encoder.to(self.device)
        
        # Optimizer
        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=config.learning_rate,
            betas=(0.9, 0.999),
            weight_decay=0.01,
        )
        
        # Scheduler
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=config.num_epochs,
            eta_min=1e-7,
        )
        
        # Training state
        self.current_epoch = 0
        self.global_step = 0
        self.best_loss = float('inf')
        
        # Logging
        self.use_wandb = False
        self.use_tensorboard = False
        self.writer = None
        
    def setup_logging(
        self,
        use_wandb: bool = False,
        use_tensorboard: bool = True,
        log_dir: str = "logs",
        project_name: str = "goldman-ai",
    ):
        """Setup logging"""
        self.use_wandb = use_wandb
        self.use_tensorboard = use_tensorboard
        
        if use_wandb:
            wandb.init(project=project_name, config=self.config.to_dict())
        
        if use_tensorboard:
            log_path = Path(log_dir)
            log_path.mkdir(parents=True, exist_ok=True)
            self.writer = SummaryWriter(str(log_path))
    
    def train(
        self,
        train_dataset: GoldmanDataset,
        val_dataset: Optional[GoldmanDataset] = None,
        num_epochs: Optional[int] = None,
        save_dir: str = "checkpoints",
        save_interval: int = 5,
    ):
        """
        Train the model
        Args:
            train_dataset: training dataset
            val_dataset: validation dataset
            num_epochs: number of epochs to train
            save_dir: directory to save checkpoints
            save_interval: save checkpoint every N epochs
        """
        if num_epochs is None:
            num_epochs = self.config.num_epochs
        
        # Create dataloaders
        train_loader = train_dataset.get_dataloader(
            batch_size=self.config.batch_size,
            num_workers=4,
            shuffle=True,
        )
        
        val_loader = None
        if val_dataset:
            val_loader = val_dataset.get_dataloader(
                batch_size=self.config.batch_size,
                num_workers=4,
                shuffle=False,
            )
        
        # Create save directory
        save_path = Path(save_dir)
        save_path.mkdir(parents=True, exist_ok=True)
        
        # Training loop
        for epoch in range(num_epochs):
            self.current_epoch = epoch
            
            # Train epoch
            train_loss = self._train_epoch(train_loader)
            
            # Log training loss
            self._log_metrics({"train_loss": train_loss}, step=self.global_step)
            
            # Validation
            if val_loader:
                val_loss = self._validate(val_loader)
                self._log_metrics({"val_loss": val_loss}, step=self.global_step)
                
                # Save best model
                if val_loss < self.best_loss:
                    self.best_loss = val_loss
                    self._save_checkpoint(save_path / "best_model.pt")
            
            # Save checkpoint
            if (epoch + 1) % save_interval == 0:
                self._save_checkpoint(save_path / f"checkpoint_epoch_{epoch + 1}.pt")
            
            # Update scheduler
            self.scheduler.step()
            
            print(f"Epoch {epoch + 1}/{num_epochs}, Train Loss: {train_loss:.4f}")
    
    def _train_epoch(self, train_loader: DataLoader) -> float:
        """Train for one epoch"""
        self.model.train()
        total_loss = 0.0
        num_batches = 0
        
        progress_bar = tqdm(train_loader, desc=f"Epoch {self.current_epoch + 1}")
        
        for batch in progress_bar:
            # Move batch to device
            videos = batch.get("video")
            if videos is not None:
                videos = videos.to(self.device)
                
                # Training step
                loss_dict = self.model.training_step(
                    videos=videos,
                    prompts=batch.get("prompt", []),
                )
                
                loss = loss_dict["loss"]
                
                # Backward pass
                self.optimizer.zero_grad()
                loss.backward()
                
                # Gradient clipping
                if self.config.gradient_clip_val > 0:
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(),
                        self.config.gradient_clip_val
                    )
                
                self.optimizer.step()
                
                total_loss += loss.item()
                num_batches += 1
                self.global_step += 1
                
                # Update progress bar
                progress_bar.set_postfix({"loss": loss.item()})
        
        return total_loss / num_batches if num_batches > 0 else 0.0
    
    def _validate(self, val_loader: DataLoader) -> float:
        """Validate the model"""
        self.model.eval()
        total_loss = 0.0
        num_batches = 0
        
        with torch.no_grad():
            for batch in tqdm(val_loader, desc="Validation"):
                videos = batch.get("video")
                if videos is not None:
                    videos = videos.to(self.device)
                    
                    loss_dict = self.model.training_step(
                        videos=videos,
                        prompts=batch.get("prompt", []),
                    )
                    
                    total_loss += loss_dict["loss"].item()
                    num_batches += 1
        
        return total_loss / num_batches if num_batches > 0 else 0.0
    
    def _log_metrics(self, metrics: Dict[str, float], step: int):
        """Log metrics"""
        if self.use_wandb:
            wandb.log(metrics, step=step)
        
        if self.use_tensorboard and self.writer:
            for key, value in metrics.items():
                self.writer.add_scalar(key, value, step)
    
    def _save_checkpoint(self, path: Path):
        """Save model checkpoint"""
        checkpoint = {
            "epoch": self.current_epoch,
            "global_step": self.global_step,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "best_loss": self.best_loss,
            "config": self.config.to_dict(),
        }
        
        if self.style_encoder:
            checkpoint["style_encoder_state_dict"] = self.style_encoder.state_dict()
        
        torch.save(checkpoint, path)
        print(f"Checkpoint saved to {path}")
    
    def load_checkpoint(self, path: str):
        """Load model checkpoint"""
        checkpoint = torch.load(path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        self.current_epoch = checkpoint["epoch"]
        self.global_step = checkpoint["global_step"]
        self.best_loss = checkpoint["best_loss"]
        
        if self.style_encoder and "style_encoder_state_dict" in checkpoint:
            self.style_encoder.load_state_dict(checkpoint["style_encoder_state_dict"])
        
        print(f"Checkpoint loaded from {path}")
    
    def enable_gradient_checkpointing(self):
        """Enable gradient checkpointing for memory efficiency"""
        if self.config.use_gradient_checkpointing:
            self.unet.enable_gradient_checkpointing()
    
    def enable_mixed_precision(self):
        """Enable mixed precision training"""
        if self.config.use_mixed_precision:
            self.scaler = torch.cuda.amp.GradScaler()
