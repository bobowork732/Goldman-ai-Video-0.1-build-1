"""
FastAPI application for Goldman AI
"""

from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from typing import Optional
import torch
import io
import uuid
from pathlib import Path

from goldman.config import GoldmanConfig
from goldman.inference import VideoGenerator
from goldman.models import LipSyncModel, LipSyncGenerator


def create_app(config: Optional[GoldmanConfig] = None) -> FastAPI:
    """Create FastAPI application"""
    
    if config is None:
        config = GoldmanConfig()
    
    # Initialize models
    generator = VideoGenerator(config=config)
    lip_sync_model = LipSyncModel()
    lip_sync_generator = LipSyncGenerator(lip_sync_model, torch.device(config.device))
    
    # Create FastAPI app
    app = FastAPI(
        title="Goldman AI",
        description="Video generation API",
        version=config.version,
    )
    
    # Add CORS middleware
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    
    # Create output directory
    output_dir = Path("outputs")
    output_dir.mkdir(exist_ok=True)
    
    @app.get("/")
    async def root():
        """Root endpoint"""
        return {
            "name": "Goldman AI",
            "version": config.version,
            "build": config.build,
            "status": "running"
        }
    
    @app.get("/health")
    async def health():
        """Health check endpoint"""
        return {"status": "healthy"}
    
    @app.get("/styles")
    async def get_styles():
        """Get available styles"""
        return {
            "styles": config.available_styles,
            "default": config.default_style
        }
    
    @app.post("/generate/text-to-video")
    async def text_to_video(
        prompt: str = Form(...),
        style: str = Form(config.default_style),
        num_frames: Optional[int] = Form(None),
        fps: Optional[int] = Form(None),
        num_inference_steps: Optional[int] = Form(None),
    ):
        """
        Generate video from text prompt
        """
        try:
            # Validate style
            if style not in config.available_styles:
                raise HTTPException(
                    status_code=400,
                    detail=f"Invalid style. Available styles: {config.available_styles}"
                )
            
            # Set parameters
            if fps is None:
                fps = config.default_fps
            
            # Generate video
            video = generator.text_to_video(
                prompt=prompt,
                style=style,
                num_frames=num_frames,
                num_inference_steps=num_inference_steps,
            )
            
            # Save video
            output_path = output_dir / f"{uuid.uuid4()}.mp4"
            generator.save_video(video, str(output_path), fps=fps)
            
            return FileResponse(
                output_path,
                media_type="video/mp4",
                filename=f"{prompt[:20].replace(' ', '_')}.mp4"
            )
            
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))
    
    @app.post("/generate/image-to-video")
    async def image_to_video(
        image: UploadFile = File(...),
        prompt: str = Form(""),
        style: str = Form(config.default_style),
        num_frames: Optional[int] = Form(None),
        motion_strength: float = Form(1.0),
        fps: Optional[int] = Form(None),
    ):
        """
        Generate video from image
        """
        try:
            # Validate style
            if style not in config.available_styles:
                raise HTTPException(
                    status_code=400,
                    detail=f"Invalid style. Available styles: {config.available_styles}"
                )
            
            # Read image
            image_bytes = await image.read()
            image_path = output_dir / f"temp_{uuid.uuid4()}.png"
            
            with open(image_path, "wb") as f:
                f.write(image_bytes)
            
            # Set parameters
            if fps is None:
                fps = config.default_fps
            
            # Generate video
            video = generator.image_to_video(
                image_path=str(image_path),
                prompt=prompt,
                style=style,
                num_frames=num_frames,
                motion_strength=motion_strength,
            )
            
            # Clean up temp image
            image_path.unlink()
            
            # Save video
            output_path = output_dir / f"{uuid.uuid4()}.mp4"
            generator.save_video(video, str(output_path), fps=fps)
            
            return FileResponse(
                output_path,
                media_type="video/mp4",
                filename="generated_video.mp4"
            )
            
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))
    
    @app.post("/generate/motion-to-video")
    async def motion_to_video(
        motion_data: UploadFile = File(...),
        prompt: str = Form(""),
        style: str = Form(config.default_style),
        num_frames: Optional[int] = Form(None),
        fps: Optional[int] = Form(None),
    ):
        """
        Generate video from motion data
        """
        try:
            # Validate style
            if style not in config.available_styles:
                raise HTTPException(
                    status_code=400,
                    detail=f"Invalid style. Available styles: {config.available_styles}"
                )
            
            # Read motion data (assuming numpy array)
            motion_bytes = await motion_data.read()
            motion_tensor = torch.load(io.BytesIO(motion_bytes))
            
            # Set parameters
            if fps is None:
                fps = config.default_fps
            
            # Generate video
            video = generator.motion_to_video(
                motion_data=motion_tensor,
                prompt=prompt,
                style=style,
                num_frames=num_frames,
            )
            
            # Save video
            output_path = output_dir / f"{uuid.uuid4()}.mp4"
            generator.save_video(video, str(output_path), fps=fps)
            
            return FileResponse(
                output_path,
                media_type="video/mp4",
                filename="motion_video.mp4"
            )
            
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))
    
    @app.post("/generate/lip-sync")
    async def lip_sync(
        video: UploadFile = File(...),
        audio: UploadFile = File(...),
    ):
        """
        Apply lip-sync to video
        """
        try:
            # Read video
            video_bytes = await video.read()
            video_path = output_dir / f"temp_video_{uuid.uuid4()}.mp4"
            
            with open(video_path, "wb") as f:
                f.write(video_bytes)
            
            # Read audio
            audio_bytes = await audio.read()
            audio_path = output_dir / f"temp_audio_{uuid.uuid4()}.wav"
            
            with open(audio_path, "wb") as f:
                f.write(audio_bytes)
            
            # Load video tensor (simplified - in practice, use proper video loading)
            # This is a placeholder - actual implementation would load video properly
            video_tensor = torch.randn(1, 3, 16, 256, 256)
            
            # Load audio tensor
            import soundfile as sf
            audio, sr = sf.read(str(audio_path))
            audio_tensor = torch.from_numpy(audio).unsqueeze(0)
            
            # Apply lip-sync
            synced_video = lip_sync_generator.generate_lip_sync(
                video=video_tensor,
                audio=audio_tensor,
            )
            
            # Clean up temp files
            video_path.unlink()
            audio_path.unlink()
            
            # Save video
            output_path = output_dir / f"{uuid.uuid4()}.mp4"
            generator.save_video(synced_video, str(output_path))
            
            return FileResponse(
                output_path,
                media_type="video/mp4",
                filename="lip_synced_video.mp4"
            )
            
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))
    
    @app.get("/config")
    async def get_config():
        """Get current configuration"""
        return config.to_dict()
    
    @app.post("/config")
    async def update_config(new_config: dict):
        """Update configuration"""
        try:
            # Update config
            for key, value in new_config.items():
                if hasattr(config, key):
                    setattr(config, key, value)
            
            return {"status": "success", "config": config.to_dict()}
            
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))
    
    return app


if __name__ == "__main__":
    import uvicorn
    
    config = GoldmanConfig()
    app = create_app(config)
    
    uvicorn.run(
        app,
        host=config.api_host,
        port=config.api_port,
    )
