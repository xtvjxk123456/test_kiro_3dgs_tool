"""
Demo: Tile-Based Renderer

This demo shows the tile-based renderer in action with a simple scene.
It creates a few colored Gaussians and renders them to an image.
"""

import numpy as np
import matplotlib.pyplot as plt
from tile_renderer import TileBasedRenderer
from gaussian_model import Gaussian3D
from camera import Camera


def create_demo_scene():
    """Create a simple demo scene with colored Gaussians."""
    gaussians = []
    
    # Create a grid of Gaussians with different colors
    colors = [
        [1.0, 0.0, 0.0],  # Red
        [0.0, 1.0, 0.0],  # Green
        [0.0, 0.0, 1.0],  # Blue
        [1.0, 1.0, 0.0],  # Yellow
        [1.0, 0.0, 1.0],  # Magenta
        [0.0, 1.0, 1.0],  # Cyan
    ]
    
    # Create Gaussians in a circle
    n_gaussians = len(colors)
    radius = 3.0
    z_depth = -10.0
    
    for i, color in enumerate(colors):
        angle = 2 * np.pi * i / n_gaussians
        x = radius * np.cos(angle)
        y = radius * np.sin(angle)
        
        gaussian = Gaussian3D(
            position=[x, y, z_depth],
            scale=[1.0, 1.0, 1.0],
            color=color,
            opacity=0.8
        )
        gaussians.append(gaussian)
    
    # Add a central white Gaussian
    gaussians.append(Gaussian3D(
        position=[0, 0, z_depth],
        scale=[1.5, 1.5, 1.5],
        color=[1.0, 1.0, 1.0],
        opacity=0.6
    ))
    
    return gaussians


def main():
    """Run the tile renderer demo."""
    print("=" * 60)
    print("Tile-Based Renderer Demo")
    print("=" * 60)
    print()
    
    # Create scene
    print("Creating demo scene...")
    gaussians = create_demo_scene()
    print(f"  Created {len(gaussians)} Gaussians")
    print()
    
    # Create camera
    print("Setting up camera...")
    camera = Camera(
        position=[0, 0, 5],
        target=[0, 0, 0],
        fov=60
    )
    print(f"  Camera position: {camera.position}")
    print(f"  Camera target: {camera.target}")
    print(f"  FOV: {camera.fov}°")
    print()
    
    # Create renderer
    print("Creating tile-based renderer...")
    image_width = 400
    image_height = 300
    tile_size = 16
    renderer = TileBasedRenderer(image_width, image_height, tile_size=tile_size)
    print(f"  Image size: {image_width}x{image_height}")
    print(f"  Tile size: {tile_size}x{tile_size}")
    print(f"  Tile grid: {renderer.grid_width}x{renderer.grid_height}")
    print()
    
    # Render with culling enabled
    print("Rendering with culling enabled...")
    print("-" * 60)
    image_culled = renderer.render(gaussians, camera, enable_culling=True)
    print()
    
    # Render with culling disabled (for comparison)
    print("Rendering with culling disabled...")
    print("-" * 60)
    image_no_culling = renderer.render(gaussians, camera, enable_culling=False)
    print()
    
    # Display results
    print("Displaying results...")
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    axes[0].imshow(image_culled)
    axes[0].set_title("With Culling")
    axes[0].axis('off')
    
    axes[1].imshow(image_no_culling)
    axes[1].set_title("Without Culling")
    axes[1].axis('off')
    
    plt.suptitle("Tile-Based Renderer Demo", fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    # Save image
    output_file = "demo_tile_renderer_output.png"
    plt.savefig(output_file, dpi=150, bbox_inches='tight')
    print(f"  Saved output to: {output_file}")
    
    plt.show()
    
    print()
    print("=" * 60)
    print("Demo complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
