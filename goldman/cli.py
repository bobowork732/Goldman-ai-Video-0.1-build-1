"""
Command-line interface for Goldman AI
"""

import argparse
import sys
from pathlib import Path
from goldman import GoldmanAI, GoldmanConfig


def main():
    parser = argparse.ArgumentParser(description="Goldman AI - Video Generation CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")
    
    # Text-to-video command
    text_parser = subparsers.add_parser("text-to-video", help="Generate video from text")
    text_parser.add_argument("prompt", help="Text prompt for video generation")
    text_parser.add_argument("--style", default="real_life", help="Animation style")
    text_parser.add_argument("--output", default="output.mp4", help="Output video path")
    text_parser.add_argument("--frames", type=int, default=16, help="Number of frames")
    text_parser.add_argument("--fps", type=int, default=16, help="Frames per second")
    text_parser.add_argument("--steps", type=int, default=25, help="Inference steps")
    text_parser.add_argument("--low-vram", action="store_true", help="Enable low VRAM mode")
    
    # Image-to-video command
    image_parser = subparsers.add_parser("image-to-video", help="Generate video from image")
    image_parser.add_argument("image", help="Input image path")
    image_parser.add_argument("--prompt", default="", help="Optional motion description")
    image_parser.add_argument("--style", default="real_life", help="Animation style")
    image_parser.add_argument("--output", default="output.mp4", help="Output video path")
    image_parser.add_argument("--motion", type=float, default=1.0, help="Motion strength")
    image_parser.add_argument("--low-vram", action="store_true", help="Enable low VRAM mode")
    
    # Train command
    train_parser = subparsers.add_parser("train", help="Train the model")
    train_parser.add_argument("--dataset", default="Goldman/", help="Dataset path")
    train_parser.add_argument("--epochs", type=int, default=100, help="Number of epochs")
    train_parser.add_argument("--checkpoint-dir", default="checkpoints/", help="Checkpoint directory")
    train_parser.add_argument("--low-vram", action="store_true", help="Enable low VRAM mode")
    
    # API command
    api_parser = subparsers.add_parser("api", help="Start API server")
    api_parser.add_argument("--host", default="0.0.0.0", help="API host")
    api_parser.add_argument("--port", type=int, default=8000, help="API port")
    
    # Info command
    info_parser = subparsers.add_parser("info", help="Show model information")
    
    args = parser.parse_args()
    
    if args.command is None:
        parser.print_help()
        sys.exit(1)
    
    # Initialize model
    print("Initializing Goldman AI...")
    config = GoldmanConfig()
    model = GoldmanAI(config=config)
    
    if args.low_vram or config.enable_cpu_offload:
        print("Enabling low VRAM mode...")
        model.enable_low_vram_mode()
    
    # Execute command
    if args.command == "text-to-video":
        print(f"Generating video from prompt: {args.prompt}")
        video = model.text_to_video(
            prompt=args.prompt,
            style=args.style,
            num_frames=args.frames,
            fps=args.fps,
            num_inference_steps=args.steps,
            output_path=args.output,
        )
        print(f"Video saved to {args.output}")
    
    elif args.command == "image-to-video":
        print(f"Generating video from image: {args.image}")
        video = model.image_to_video(
            image_path=args.image,
            prompt=args.prompt,
            style=args.style,
            motion_strength=args.motion,
            output_path=args.output,
        )
        print(f"Video saved to {args.output}")
    
    elif args.command == "train":
        print(f"Starting training with dataset: {args.dataset}")
        model.train(
            dataset_path=args.dataset,
            num_epochs=args.epochs,
            save_dir=args.checkpoint_dir,
        )
        print("Training complete!")
    
    elif args.command == "api":
        from goldman.api import create_app
        import uvicorn
        
        print(f"Starting API server on {args.host}:{args.port}")
        app = create_app(config)
        uvicorn.run(app, host=args.host, port=args.port)
    
    elif args.command == "info":
        info = model.get_model_info()
        print("\n=== Goldman AI Information ===")
        print(f"Version: {info['version']}")
        print(f"Build: {info['build']}")
        print(f"Age Rating: {info['age_rating']}")
        print(f"Device: {info['device']}")
        print(f"\nAvailable styles: {model.get_available_styles()}")
        
        memory_info = model.get_memory_info()
        print(f"\nMemory Usage:")
        print(f"  Allocated: {memory_info['allocated_gb']:.2f} GB")
        print(f"  Reserved: {memory_info['reserved_gb']:.2f} GB")
        print(f"  Free: {memory_info['free_memory_gb']:.2f} GB")


if __name__ == "__main__":
    main()
