"""
Demo script for SceneManager

This script demonstrates how to use the SceneManager to create and visualize
a 3D Gaussian splatting scene.

Usage:
    python demo_scene_manager.py

Controls:
    - Mouse drag: Rotate camera
    - Mouse scroll: Zoom in/out
    - Arrow keys: Pan camera
    - 'r' key: Reset camera to default position
    - 's' key: Save screenshot
"""

from scene_manager import SceneManager


def main():
    """Main function to run the demo."""
    print("3D Gaussian Splatting Visualization Demo")
    print("=" * 50)
    print("\nInitializing scene manager...")
    
    # Create scene manager
    manager = SceneManager()
    
    # Initialize components
    print("Initializing components...")
    manager.initialize()
    
    # Create demo scene
    print("Creating demo scene...")
    manager.create_demo_scene()
    
    print(f"Created {manager.point_cloud.num_points} Gaussian points")
    print("\nScene contains:")
    print("  - Red sphere (left)")
    print("  - Blue cube (right)")
    print("  - Green sphere (top)")
    print("  - Yellow sphere (bottom)")
    
    print("\nControls:")
    print("  - Mouse drag: Rotate camera")
    print("  - Mouse scroll: Zoom in/out")
    print("  - Arrow keys: Pan camera")
    print("  - 'r' key: Reset camera")
    print("  - 's' key: Save screenshot")
    print("\nStarting visualization...")
    print("Close the window to exit.")
    
    # Run visualization (this will block until window is closed)
    manager.run()
    
    print("\nVisualization closed. Goodbye!")


if __name__ == "__main__":
    main()
