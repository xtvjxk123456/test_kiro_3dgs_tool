"""
Demo script for the 3D Gaussian Splatting Visualization system.

This script demonstrates the complete visualization engine with:
- Point cloud creation
- Camera control
- Interactive visualization
- Event handling
"""

import numpy as np
import matplotlib
# Use TkAgg backend for interactive display (comment out for non-interactive)
# matplotlib.use('TkAgg')
matplotlib.use('Agg')  # Non-interactive for testing

from visualizer import Visualizer
from point_cloud import GaussianPointCloud
from camera import Camera


def create_demo_scene():
    """Create a demo scene with multiple geometric shapes."""
    pc = GaussianPointCloud()
    
    # Create a red sphere
    pc.create_sphere(center=[-2, 0, 0], radius=1.0, num_points=50, color=[1, 0, 0])
    
    # Create a green cube
    pc.create_cube(center=[2, 0, 0], size=2.0, num_points=50, color=[0, 1, 0])
    
    # Create a blue sphere
    pc.create_sphere(center=[0, 2, 0], radius=0.8, num_points=30, color=[0, 0, 1])
    
    return pc


def main():
    """Main demo function."""
    print("3D Gaussian Splatting Visualization Demo")
    print("=" * 50)
    
    # Create visualizer
    print("Initializing visualizer...")
    viz = Visualizer()
    viz.initialize_plot()
    
    # Create camera
    print("Setting up camera...")
    camera = Camera(position=[5, 5, 5], target=[0, 0, 0])
    
    # Create demo scene
    print("Creating demo scene...")
    point_cloud = create_demo_scene()
    print(f"  - Created {point_cloud.num_points} Gaussian points")
    
    # Update display
    print("Updating display...")
    viz.update_display(point_cloud)
    
    # Setup event handlers
    print("Setting up event handlers...")
    viz.setup_event_handlers(camera)
    
    # Save a screenshot
    print("Saving screenshot...")
    viz.save_screenshot('demo_scene.png')
    
    print("\n" + "=" * 50)
    print("Demo completed successfully!")
    print("\nControls (when running interactively):")
    print("  - Mouse drag: Rotate camera")
    print("  - Mouse wheel: Zoom in/out")
    print("  - Arrow keys: Pan camera")
    print("  - 'r' key: Reset camera")
    print("  - 's' key: Save screenshot")
    print("=" * 50)
    
    # For interactive mode, uncomment the following line:
    # viz.animate()


if __name__ == '__main__':
    main()
