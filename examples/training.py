"""
Training example for Goldman AI
"""

from goldman import GoldmanAI, GoldmanConfig
from goldman.data import GoldmanDataset

def main():
    # Create custom configuration for training
    config = GoldmanConfig(
        batch_size=1,  # Start with small batch size
        learning_rate=1e-5,
        num_epochs=10,  # Reduce for quick testing
        use_gradient_checkpointing=True,
        use_mixed_precision=True,
        enable_cpu_offload=True,
    )
    
    # Initialize model
    print("Initializing Goldman AI for training...")
    model = GoldmanAI(config=config)
    
    # Enable low VRAM mode if needed
    memory_info = model.get_memory_info()
    print(f"Memory info: {memory_info}")
    
    if memory_info.get("free_memory_gb", 0) < 6.0:
        print("Enabling low VRAM mode for training...")
        model.enable_low_vram_mode()
    
    # Setup dataset
    print("\nSetting up dataset...")
    dataset_path = "Goldman/"
    
    # Check if dataset exists
    import os
    if not os.path.exists(dataset_path):
        print(f"Dataset path {dataset_path} does not exist.")
        print("Creating dataset structure...")
        dataset = GoldmanDataset(dataset_path=dataset_path)
        print("Dataset structure created.")
        print("Please add your training data to the appropriate folders:")
        print(f"  {dataset_path}/videos/train/")
        print(f"  {dataset_path}/images/train/")
        print(f"  {dataset_path}/audio/train/")
        print(f"  {dataset_path}/prompts/train/")
        return
    
    # Load dataset
    train_dataset = GoldmanDataset(
        dataset_path=dataset_path,
        image_size=config.image_size,
        num_frames=config.num_frames,
        enable_audio=config.enable_audio,
        split="train",
    )
    
    val_dataset = GoldmanDataset(
        dataset_path=dataset_path,
        image_size=config.image_size,
        num_frames=config.num_frames,
        enable_audio=config.enable_audio,
        split="val",
    )
    
    print(f"Training dataset size: {len(train_dataset)}")
    print(f"Validation dataset size: {len(val_dataset)}")
    
    if len(train_dataset) == 0:
        print("Warning: Training dataset is empty!")
        print("Please add training data before training.")
        return
    
    # Start training
    print("\nStarting training...")
    model.train(
        dataset_path=dataset_path,
        num_epochs=config.num_epochs,
        save_dir="checkpoints/",
        use_wandb=False,  # Set to True to use Weights & Biases
        use_tensorboard=True,  # Set to True to use TensorBoard
    )
    
    print("\nTraining complete!")
    print("Checkpoints saved to 'checkpoints/' directory.")
    
    # Save final model
    print("\nSaving final model...")
    model.save_checkpoint("checkpoints/final_model.pt")
    print("Model saved successfully!")

if __name__ == "__main__":
    main()
