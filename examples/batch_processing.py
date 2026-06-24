"""
Batch video generation example for Goldman AI
"""

from goldman import GoldmanAI
import os
from pathlib import Path

def batch_text_to_video(model, prompts, output_dir, style="real_life"):
    """Generate videos from multiple text prompts"""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    results = []
    for i, prompt in enumerate(prompts):
        try:
            filename = f"video_{i:03d}.mp4"
            output_file = output_path / filename
            
            print(f"Generating video {i+1}/{len(prompts)}: {prompt[:50]}...")
            
            video = model.text_to_video(
                prompt=prompt,
                style=style,
                output_path=str(output_file)
            )
            
            results.append({
                "prompt": prompt,
                "status": "success",
                "output": str(output_file)
            })
            
        except Exception as e:
            print(f"Error generating video {i+1}: {e}")
            results.append({
                "prompt": prompt,
                "status": "error",
                "error": str(e)
            })
    
    return results

def batch_image_to_video(model, image_dir, output_dir, prompts=None, style="real_life"):
    """Generate videos from multiple images"""
    image_path = Path(image_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Get all image files
    image_files = list(image_path.glob("*.jpg")) + list(image_path.glob("*.png"))
    
    results = []
    for i, image_file in enumerate(image_files):
        try:
            filename = f"video_{i:03d}.mp4"
            output_file = output_path / filename
            
            prompt = prompts[i] if prompts and i < len(prompts) else ""
            
            print(f"Generating video {i+1}/{len(image_files)} from {image_file.name}...")
            
            video = model.image_to_video(
                image_path=str(image_file),
                prompt=prompt,
                style=style,
                output_path=str(output_file)
            )
            
            results.append({
                "image": str(image_file),
                "prompt": prompt,
                "status": "success",
                "output": str(output_file)
            })
            
        except Exception as e:
            print(f"Error generating video from {image_file.name}: {e}")
            results.append({
                "image": str(image_file),
                "status": "error",
                "error": str(e)
            })
    
    return results

def main():
    # Initialize model
    print("Initializing Goldman AI...")
    model = GoldmanAI()
    
    # Enable low VRAM mode if needed
    memory_info = model.get_memory_info()
    if memory_info.get("free_memory_gb", 0) < 4.0:
        print("Enabling low VRAM mode...")
        model.enable_low_vram_mode()
    
    # Example 1: Batch text-to-video
    print("\n=== Batch Text-to-Video ===")
    prompts = [
        "person walking in the park",
        "dog running in the field",
        "bird flying in the sky",
        "car driving on the road",
        "person dancing to music",
    ]
    
    results = batch_text_to_video(
        model=model,
        prompts=prompts,
        output_dir="outputs/batch_text_to_video",
        style="real_life"
    )
    
    print(f"\nBatch text-to-video complete: {len([r for r in results if r['status'] == 'success'])}/{len(results)} successful")
    
    # Example 2: Batch with different styles
    print("\n=== Batch with Different Styles ===")
    styles = ["real_life", "3d_cartoon", "2d_cartoon"]
    
    for style in styles:
        print(f"\nProcessing style: {style}")
        results = batch_text_to_video(
            model=model,
            prompts=prompts[:2],  # Use fewer prompts for style demo
            output_dir=f"outputs/batch_style_{style}",
            style=style
        )
        print(f"Style {style}: {len([r for r in results if r['status'] == 'success'])}/{len(results)} successful")
    
    # Example 3: Batch image-to-video (if images exist)
    image_dir = Path("input_images")
    if image_dir.exists() and any(image_dir.glob("*.jpg")):
        print("\n=== Batch Image-to-Video ===")
        results = batch_image_to_video(
            model=model,
            image_dir=str(image_dir),
            output_dir="outputs/batch_image_to_video",
            style="3d_cartoon"
        )
        print(f"Batch image-to-video complete: {len([r for r in results if r['status'] == 'success'])}/{len(results)} successful")
    else:
        print("\nSkipping batch image-to-video (no input images found)")
        print("To test this feature, create an 'input_images' folder with some images")
    
    print("\n=== Batch Processing Complete ===")
    print("Check the 'outputs/' directory for generated videos")

if __name__ == "__main__":
    main()
