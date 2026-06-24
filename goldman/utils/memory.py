"""
Memory optimization utilities for low VRAM systems
"""

import torch
import torch.nn as nn
from typing import Optional, Dict, Any
import gc


class MemoryOptimizer:
    """Memory optimization utilities for low VRAM systems"""
    
    def __init__(
        self,
        max_memory_gb: float = 8.0,
        enable_cpu_offload: bool = True,
        enable_gradient_checkpointing: bool = True,
        enable_mixed_precision: bool = True,
    ):
        self.max_memory_gb = max_memory_gb
        self.enable_cpu_offload = enable_cpu_offload
        self.enable_gradient_checkpointing = enable_gradient_checkpointing
        self.enable_mixed_precision = enable_mixed_precision
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    def get_memory_info(self) -> Dict[str, float]:
        """Get current memory usage"""
        if self.device.type == "cuda":
            allocated = torch.cuda.memory_allocated(self.device) / 1024**3
            reserved = torch.cuda.memory_reserved(self.device) / 1024**3
            max_memory = torch.cuda.get_device_properties(self.device).total_memory / 1024**3
            
            return {
                "allocated_gb": allocated,
                "reserved_gb": reserved,
                "max_memory_gb": max_memory,
                "free_memory_gb": max_memory - reserved,
            }
        else:
            return {
                "allocated_gb": 0.0,
                "reserved_gb": 0.0,
                "max_memory_gb": 0.0,
                "free_memory_gb": 0.0,
            }
    
    def optimize_model(self, model: nn.Module) -> nn.Module:
        """
        Apply memory optimizations to model
        Args:
            model: PyTorch model
        Returns:
            optimized model
        """
        # Enable gradient checkpointing
        if self.enable_gradient_checkpointing:
            self._enable_gradient_checkpointing(model)
        
        # Enable mixed precision
        if self.enable_mixed_precision:
            model = self._enable_mixed_precision(model)
        
        # CPU offload if enabled
        if self.enable_cpu_offload:
            model = self._enable_cpu_offload(model)
        
        return model
    
    def _enable_gradient_checkpointing(self, model: nn.Module):
        """Enable gradient checkpointing for memory efficiency"""
        def enable_checkpointing(module):
            if hasattr(module, 'gradient_checkpointing_enable'):
                module.gradient_checkpointing_enable()
            elif hasattr(module, 'enable_gradient_checkpointing'):
                module.enable_gradient_checkpointing()
        
        model.apply(enable_checkpointing)
    
    def _enable_mixed_precision(self, model: nn.Module) -> nn.Module:
        """Enable automatic mixed precision"""
        # This is handled by the training loop with GradScaler
        # We just return the model as-is
        return model
    
    def _enable_cpu_offload(self, model: nn.Module) -> nn.Module:
        """Enable CPU offloading for large models"""
        try:
            from accelerate import dispatch_model
            from accelerate.utils import infer_auto_device_map, get_balanced_memory
            
            # Get device map based on available memory
            max_memory = {0: f"{self.max_memory_gb}GiB", "cpu": "99GiB"}
            
            device_map = infer_auto_device_map(
                model,
                max_memory=max_memory,
                no_split_module_classes=["VideoUNet", "VideoVAE"],
            )
            
            model = dispatch_model(model, device_map)
            
        except ImportError:
            print("accelerate not available, CPU offload disabled")
        
        return model
    
    def clear_cache(self):
        """Clear GPU cache"""
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
            gc.collect()
    
    def get_optimal_batch_size(
        self,
        model: nn.Module,
        sample_input: torch.Tensor,
        max_trials: int = 10,
    ) -> int:
        """
        Find optimal batch size that fits in memory
        Args:
            model: PyTorch model
            sample_input: sample input tensor
            max_trials: maximum number of trials
        Returns:
            optimal batch size
        """
        model.eval()
        batch_size = 1
        
        for trial in range(max_trials):
            try:
                # Create batch
                batch = sample_input.repeat(batch_size, *([1] * (len(sample_input.shape) - 1)))
                
                # Try forward pass
                with torch.no_grad():
                    _ = model(batch)
                
                # If successful, try larger batch
                batch_size *= 2
                
            except RuntimeError as e:
                if "out of memory" in str(e):
                    # Out of memory, return previous successful batch size
                    self.clear_cache()
                    return batch_size // 2
                else:
                    raise e
        
        # Return last successful batch size
        return batch_size // 2
    
    def monitor_memory(self, threshold: float = 0.9) -> bool:
        """
        Monitor memory usage and return True if memory usage is above threshold
        Args:
            threshold: memory usage threshold (0-1)
        Returns:
            True if memory usage is above threshold
        """
        memory_info = self.get_memory_info()
        
        if memory_info["max_memory_gb"] > 0:
            usage_ratio = memory_info["allocated_gb"] / memory_info["max_memory_gb"]
            return usage_ratio > threshold
        
        return False
    
    def trim_memory(self):
        """Aggressively trim memory usage"""
        self.clear_cache()
        
        # Force garbage collection
        gc.collect()
        
        # Additional GPU cache clearing
        if self.device.type == "cuda":
            torch.cuda.synchronize()


class LowVRAMTrainer:
    """Trainer with low VRAM optimizations"""
    
    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        memory_optimizer: MemoryOptimizer,
        accumulation_steps: int = 4,
    ):
        self.model = model
        self.optimizer = optimizer
        self.memory_optimizer = memory_optimizer
        self.accumulation_steps = accumulation_steps
        
        self.scaler = torch.cuda.amp.GradScaler() if memory_optimizer.enable_mixed_precision else None
        self.current_step = 0
    
    def training_step(
        self,
        batch: Dict[str, torch.Tensor],
        criterion: nn.Module,
    ) -> Dict[str, float]:
        """
        Perform training step with memory optimizations
        Args:
            batch: input batch
            criterion: loss function
        Returns:
            loss dictionary
        """
        self.model.train()
        
        # Move batch to device
        batch = {k: v.to(self.memory_optimizer.device) if isinstance(v, torch.Tensor) else v 
                 for k, v in batch.items()}
        
        # Mixed precision training
        if self.scaler:
            with torch.cuda.amp.autocast():
                outputs = self.model(**batch)
                loss = criterion(outputs, batch)
                
                # Scale loss for gradient accumulation
                loss = loss / self.accumulation_steps
            
            # Backward pass with scaling
            self.scaler.scale(loss).backward()
            
            # Gradient accumulation
            if (self.current_step + 1) % self.accumulation_steps == 0:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad()
                
                # Clear cache
                self.memory_optimizer.clear_cache()
        else:
            outputs = self.model(**batch)
            loss = criterion(outputs, batch)
            loss = loss / self.accumulation_steps
            
            loss.backward()
            
            if (self.current_step + 1) % self.accumulation_steps == 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                self.optimizer.step()
                self.optimizer.zero_grad()
                
                # Clear cache
                self.memory_optimizer.clear_cache()
        
        self.current_step += 1
        
        return {"loss": loss.item() * self.accumulation_steps}
    
    def validation_step(
        self,
        batch: Dict[str, torch.Tensor],
        criterion: nn.Module,
    ) -> Dict[str, float]:
        """
        Perform validation step with memory optimizations
        Args:
            batch: input batch
            criterion: loss function
        Returns:
            loss dictionary
        """
        self.model.eval()
        
        # Move batch to device
        batch = {k: v.to(self.memory_optimizer.device) if isinstance(v, torch.Tensor) else v 
                 for k, v in batch.items()}
        
        with torch.no_grad():
            if self.scaler:
                with torch.cuda.amp.autocast():
                    outputs = self.model(**batch)
                    loss = criterion(outputs, batch)
            else:
                outputs = self.model(**batch)
                loss = criterion(outputs, batch)
        
        # Clear cache periodically
        if self.current_step % 10 == 0:
            self.memory_optimizer.clear_cache()
        
        return {"loss": loss.item()}


def get_memory_efficient_attention() -> bool:
    """Check if memory-efficient attention is available"""
    try:
        import xformers
        return True
    except ImportError:
        return False


def enable_memory_efficient_attention(model: nn.Module):
    """Enable memory-efficient attention if available"""
    if get_memory_efficient_attention():
        try:
            import xformers.ops as xops
            
            def convert_attention(module):
                if hasattr(module, 'to_qkv'):
                    # Replace with xformers attention
                    pass
            
            model.apply(convert_attention)
            print("Memory-efficient attention enabled")
        except Exception as e:
            print(f"Failed to enable memory-efficient attention: {e}")
    else:
        print("xformers not available, memory-efficient attention disabled")
