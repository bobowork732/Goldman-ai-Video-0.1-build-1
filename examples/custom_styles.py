"""
Custom style application example for Goldman AI
"""

from goldman import GoldmanAI
from goldman.models import StyleEncoder, get_style_params
import torch
from PIL import Image
import numpy as np

def main():
    # Initialize model
    print("Initializing Goldman AI...")
    model = GoldmanAI()
    
    # Example 1: Using predefined styles
    print("\n=== Predefined Styles ===")
    available_styles = model.get_available_styles()
    print(f"Available styles: {available_styles}")
    
    prompt = "person dancing in the street"
    
    for style in available_styles:
        print(f"\nGenerating with style: {style}")
        
        # Get style parameters
        style_params = get_style_params(style)
        print(f"Style parameters: {style_params}")
        
        # Generate video
        video = model.text_to_video(
            prompt=prompt,
            style=style,
            output_path=f"outputs/style_{style}.mp4"
        )
        
        print(f"Generated: outputs/style_{style}.mp4")
    
    # Example 2: Style transfer from reference image
    print("\n=== Style Transfer from Reference Image ===")
    
    # Create a simple reference image (in practice, load from file)
    reference_image = Image.new('RGB', (256, 256), color='blue')
    reference_image.save("reference_image.png")
    
    # Encode style from reference image
    style_embedding = model.style_encoder.encode_style(
        torch.from_numpy(np.array(reference_image)).permute(2, 0, 1).unsqueeze(0).float() / 255.0
    )
    
    print(f"Style embedding shape: {style_embedding.shape}")
    
    # Generate video with custom style
    video = model.text_to_video(
        prompt="person walking",
        style="real_life",  # Base style
        output_path="outputs/custom_style.mp4"
    )
    
    print("Generated video with custom style: outputs/custom_style.mp4")
    
    # Example 3: Style parameters adjustment
    print("\n=== Style Parameters Adjustment ===")
    
    for style_name in available_styles:
        params = get_style_params(style_name)
        print(f"\n{style_name}:")
        print(f"  Color saturation: {params['color_saturation']}")
        print(f"  Edge sharpness: {params['edge_sharpness']}")
        print(f"  Motion intensity: {params['motion_intensity']}")
        print(f"  Texture detail: {params['texture_detail']}")
    
    # Example 4: Custom style blending
    print("\n=== Custom Style Blending ===")
    
    # You can blend styles by averaging their embeddings
    style1_embedding = model.style_encoder.get_style_embedding("real_life")
    style2_embedding = model.style_encoder.get_style_embedding("3d_cartoon")
    
    # Blend styles (50% each)
    blended_embedding = (style1_embedding + style2_embedding) / 2
    
    print(f"Blended style embedding shape: {blended_embedding.shape}")
    print("Note: This is an advanced feature that requires modifying the generator")
    
    # Example 5: Style classification
    print("\n=== Style Classification ===")
    
    # Classify the style of a reference image
    test_image = Image.new('RGB', (256, 256), color='red')
    test_tensor = torch.from_numpy(np.array(test_image)).permute(2, 0, 1).unsqueeze(0).float() / 255.0
    
    style_logits = model.style_encoder.classify_style(test_tensor)
    predicted_style_idx = style_logits.argmax(dim=1).item()
    predicted_style = available_styles[predicted_style_idx]
    
    print(f"Predicted style for test image: {predicted_style}")
    print(f"Style logits: {style_logits}")
    
    print("\n=== Custom Styles Demo Complete ===")
    print("Check the 'outputs/' directory for generated videos")

if __name__ == "__main__":
    import os
    os.makedirs("outputs", exist_ok=True)
    
    main()
