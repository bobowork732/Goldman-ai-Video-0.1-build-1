"""
Basic video generation example for Goldman AI
"""

from goldman import GoldmanAI
import torch

def main():
    # Initialize model
    print("Initializing Goldman AI...")
    model = GoldmanAI()
    
    # Check if low VRAM mode is needed
    memory_info = model.get_memory_info()
    print(f"Memory info: {memory_info}")
    
    if memory_info.get("free_memory_gb", 0) < 4.0:
        print("Low memory detected, enabling low VRAM mode...")
        model.enable_low_vram_mode()
    
    # Example 1: Text-to-video
    print("\n1. Generating video from text prompt...")
    video = model.text_to_video(
        prompt="guy walking with dog in the park",
        style="real_life",
        num_frames=16,
        fps=16,
        output_path="outputs/text_to_video.mp4"
    )
    print("Text-to-video generation complete!")
    
    # Example 2: Image-to-video (if you have an image)
    # print("\n2. Generating video from image...")
    # video = model.image_to_video(
    #     image_path="input.jpg",
    #     prompt="walking animation",
    #     style="3d_cartoon",
    #     motion_strength=1.0,
    #     output_path="outputs/image_to_video.mp4"
    # )
    # print("Image-to-video generation complete!")
    
    # Example 3: Different styles
    print("\n3. Generating videos with different styles...")
    styles = ["real_life", "3d_cartoon", "2d_cartoon"]
    
    for style in styles:
        print(f"   Generating with style: {style}")
        video = model.text_to_video(
            prompt="person dancing",
            style=style,
            num_frames=16,
            fps=16,
            output_path=f"outputs/dancing_{style}.mp4"
        )
    
    print("Style generation complete!")
    
    # Example 4: Motion-to-video
    print("\n4. Generating video from motion data...")
    motion_data = torch.randn(16, 256, 256)  # Example motion data
    video = model.motion_to_video(
        motion_data=motion_data,
        prompt="dancing motion",
        style="2d_stick_figure",
        output_path="outputs/motion_to_video.mp4"
    )
    print("Motion-to-video generation complete!")
    
    print("\nAll examples completed successfully!")
    print("Check the 'outputs/' directory for generated videos.")

if __name__ == "__main__":
    # Create outputs directory
    import os
    os.makedirs("outputs", exist_ok=True)
    
    main()
