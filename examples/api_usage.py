"""
API usage example for Goldman AI
"""

from goldman.api import create_app
from goldman.config import GoldmanConfig
import uvicorn

def main():
    # Create configuration
    config = GoldmanConfig()
    
    # Create FastAPI app
    app = create_app(config)
    
    # Run API server
    print("Starting Goldman AI API server...")
    print(f"Server running on http://{config.api_host}:{config.api_port}")
    print("\nAvailable endpoints:")
    print("  GET  /                 - Server info")
    print("  GET  /health           - Health check")
    print("  GET  /styles           - Available styles")
    print("  POST /generate/text-to-video")
    print("  POST /generate/image-to-video")
    print("  POST /generate/motion-to-video")
    print("  POST /generate/lip-sync")
    print("  GET  /config           - Get configuration")
    print("  POST /config           - Update configuration")
    
    uvicorn.run(
        app,
        host=config.api_host,
        port=config.api_port,
        log_level="info"
    )

if __name__ == "__main__":
    main()
