"""
Demo: Realistic 3D Gaussian Splatting Rendering

This script demonstrates the realistic rendering pipeline. It showcases:

1. Loading PLY files
2. Realistic rendering with tile-based rasterization
3. Saving rendered outputs
4. Performance metrics

Usage:
    # Run with default example scene
    python demo_realistic_rendering.py
    
    # Run with custom PLY file
    python demo_realistic_rendering.py --ply-file your_scene.ply
    
    # Run with custom resolution
    python demo_realistic_rendering.py --width 1920 --height 1080
    
    # Save outputs without displaying
    python demo_realistic_rendering.py --no-display --output-dir renders/
"""

import argparse
import time
import numpy as np
import os
import sys

# Import rendering components
from ply_loader import PLYLoader
from tile_renderer import TileBasedRenderer
from camera import Camera
from scene_manager import SceneManager
from gaussian_model import Gaussian3D


def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description='Demo: Realistic 3D Gaussian Splatting Rendering',
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    parser.add_argument(
        '--ply-file',
        type=str,
        default='example_scene.ply',
        help='PLY file to load (default: example_scene.ply)'
    )
    
    parser.add_argument(
        '--width',
        type=int,
        default=800,
        help='Image width in pixels (default: 800)'
    )
    
    parser.add_argument(
        '--height',
        type=int,
        default=600,
        help='Image height in pixels (default: 600)'
    )
    
    parser.add_argument(
        '--tile-size',
        type=int,
        default=16,
        help='Tile size for rendering (default: 16)'
    )
    
    parser.add_argument(
        '--no-display',
        action='store_true',
        help='Do not display images (only save to files)'
    )
    
    parser.add_argument(
        '--output-dir',
        type=str,
        default='demo_outputs',
        help='Directory to save output images (default: demo_outputs)'
    )
    
    return parser.parse_args()


def print_header(title):
    """Print a formatted header."""
    print()
    print("=" * 70)
    print(title.center(70))
    print("=" * 70)
    print()


def print_section(title):
    """Print a formatted section header."""
    print()
    print(f"{'─' * 70}")
    print(f"  {title}")
    print(f"{'─' * 70}")


def load_scene(ply_file):
    """
    Load scene from PLY file.
    
    Args:
        ply_file: Path to PLY file
        
    Returns:
        List of Gaussian3D objects
    """
    print_section("Loading Scene")
    
    if not os.path.exists(ply_file):
        print(f"Error: PLY file not found: {ply_file}")
        print()
        print("Available example files:")
        for f in ['example_sphere.ply', 'example_cube.ply', 'example_scene.ply', 'example_scene_full.ply']:
            if os.path.exists(f):
                print(f"  - {f}")
        print()
        print("Generate examples with: python generate_example_ply.py")
        sys.exit(1)
    
    print(f"Loading: {ply_file}")
    
    # Load PLY file
    loader = PLYLoader()
    ply_data = loader.load(ply_file)
    
    # Print loaded data info
    print(f"  Points loaded: {len(ply_data['positions'])}")
    
    if 'colors' in ply_data:
        print(f"  ✓ RGB colors")
    if 'sh_coeffs' in ply_data:
        print(f"  ✓ Spherical harmonics (shape: {ply_data['sh_coeffs'].shape})")
    if 'scales' in ply_data:
        print(f"  ✓ Scale parameters")
    if 'rotations' in ply_data:
        print(f"  ✓ Rotation parameters")
    if 'opacities' in ply_data:
        print(f"  ✓ Opacity parameters")
    
    # Initialize Gaussians
    if 'scales' in ply_data and 'rotations' in ply_data:
        print()
        print("Initializing Gaussians with full parameters...")
        
        positions = ply_data['positions']
        scales = ply_data['scales']
        rotations = ply_data['rotations']
        opacities = ply_data.get('opacities', np.full(len(positions), 0.9))
        
        if 'sh_coeffs' in ply_data:
            sh_coeffs = ply_data['sh_coeffs']
            colors = None
        else:
            colors = ply_data.get('colors', np.ones((len(positions), 3)))
            sh_coeffs = None
        
        gaussians = []
        for i in range(len(positions)):
            gaussian = Gaussian3D(
                position=positions[i],
                scale=scales[i],
                rotation=rotations[i],
                color=colors[i] if colors is not None else np.array([1.0, 1.0, 1.0]),
                opacity=opacities[i]
            )
            
            if sh_coeffs is not None:
                gaussian.sh_coeffs = sh_coeffs[i]
                gaussian.sh_degree = sh_coeffs.shape[1] - 1
            
            gaussians.append(gaussian)
    else:
        print()
        print("Initializing Gaussians from point cloud...")
        gaussians = loader.initialize_gaussians_from_point_cloud(
            positions=ply_data['positions'],
            colors=ply_data.get('colors')
        )
    
    print(f"  Created {len(gaussians)} Gaussian primitives")
    
    return gaussians


def setup_camera(gaussians, width, height):
    """
    Setup camera to view the scene.
    
    Args:
        gaussians: List of Gaussian3D objects
        width: Image width
        height: Image height
        
    Returns:
        Camera object
    """
    print_section("Setting Up Camera")
    
    # Compute scene bounds
    positions = np.array([g.position for g in gaussians])
    scene_center = np.mean(positions, axis=0)
    scene_size = np.max(np.ptp(positions, axis=0))
    
    # Position camera to view entire scene
    camera_distance = scene_size * 2.5
    camera_position = scene_center + np.array([0.0, 0.0, camera_distance])
    
    print(f"  Scene center: [{scene_center[0]:.2f}, {scene_center[1]:.2f}, {scene_center[2]:.2f}]")
    print(f"  Scene size: {scene_size:.2f}")
    print(f"  Camera position: [{camera_position[0]:.2f}, {camera_position[1]:.2f}, {camera_position[2]:.2f}]")
    print(f"  Camera distance: {camera_distance:.2f}")
    
    camera = Camera(
        position=camera_position,
        target=scene_center,
        up=np.array([0.0, 1.0, 0.0]),
        fov=60.0,
        aspect_ratio=width / height
    )
    
    print(f"  FOV: {camera.fov}°")
    print(f"  Aspect ratio: {camera.aspect_ratio:.2f}")
    
    return camera


def render_realistic(gaussians, camera, width, height, tile_size):
    """
    Render using realistic pipeline.
    
    Args:
        gaussians: List of Gaussian3D objects
        camera: Camera object
        width: Image width
        height: Image height
        tile_size: Tile size
        
    Returns:
        Tuple of (rendered_image, render_time, stats)
    """
    print_section("Realistic Rendering")
    
    print(f"  Resolution: {width}x{height}")
    print(f"  Tile size: {tile_size}x{tile_size}")
    print(f"  Gaussians: {len(gaussians)}")
    
    # Create renderer
    renderer = TileBasedRenderer(width, height, tile_size)
    
    print(f"  Tile grid: {renderer.grid_width}x{renderer.grid_height}")
    print(f"  Total tiles: {renderer.grid_width * renderer.grid_height}")
    
    # Render
    print()
    print("  Rendering...")
    start_time = time.time()
    
    image = renderer.render(gaussians, camera, enable_culling=True)
    
    end_time = time.time()
    render_time = end_time - start_time
    
    # Compute statistics
    stats = {
        'render_time': render_time,
        'num_gaussians': len(gaussians),
        'num_pixels': width * height,
        'gaussians_per_second': len(gaussians) / render_time,
        'pixels_per_second': (width * height) / render_time,
        'megapixels_per_second': (width * height) / render_time / 1e6
    }
    
    print(f"  ✓ Rendering complete in {render_time:.3f} seconds")
    print(f"  Performance: {stats['megapixels_per_second']:.2f} MP/s")
    
    return image, render_time, stats


def save_image(image, filepath):
    """
    Save image to file.
    
    Args:
        image: NumPy array (H, W, 3) in [0, 1]
        filepath: Output file path
    """
    try:
        from PIL import Image
        
        # Convert to uint8
        image_uint8 = (np.clip(image, 0.0, 1.0) * 255).astype(np.uint8)
        
        # Save
        pil_image = Image.fromarray(image_uint8, mode='RGB')
        pil_image.save(filepath)
        
        print(f"  Saved: {filepath}")
        
    except ImportError:
        print(f"  Warning: PIL not available, cannot save {filepath}")
    except Exception as e:
        print(f"  Error saving {filepath}: {e}")


def display_image(image):
    """
    Display rendered image.
    
    Args:
        image: Rendered image (H, W, 3) in [0, 1]
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("  Warning: matplotlib not available, cannot display image")
        return
    
    print_section("Displaying Results")
    
    fig, ax = plt.subplots(1, 1, figsize=(12, 9))
    
    ax.imshow(image)
    ax.set_title('Realistic Mode: 3D Gaussian Splatting', fontsize=14)
    ax.axis('off')
    
    plt.tight_layout()
    
    print("  Displaying image...")
    print("  Close the window to continue.")
    plt.show()


def print_performance_report(stats):
    """Print performance metrics."""
    print_section("Performance Report")
    
    print(f"  Rendering Time: {stats['render_time']:.3f} seconds")
    print(f"  Gaussians: {stats['num_gaussians']:,}")
    print(f"  Pixels: {stats['num_pixels']:,}")
    print()
    print(f"  Throughput:")
    print(f"    Gaussians/second: {stats['gaussians_per_second']:,.0f}")
    print(f"    Pixels/second: {stats['pixels_per_second']:,.0f}")
    print(f"    Megapixels/second: {stats['megapixels_per_second']:.2f} MP/s")


def main():
    """Main demo function."""
    args = parse_arguments()
    
    print_header("3D Gaussian Splatting - Realistic Rendering Demo")
    
    print("This demo showcases the realistic rendering pipeline:")
    print("  1. Load PLY file with point cloud data")
    print("  2. Initialize 3D Gaussian primitives")
    print("  3. Render using tile-based rasterization")
    print("  4. Save and display results")
    
    # Create output directory
    if not os.path.exists(args.output_dir):
        os.makedirs(args.output_dir)
        print(f"\nCreated output directory: {args.output_dir}")
    
    # Load scene
    gaussians = load_scene(args.ply_file)
    
    # Setup camera
    camera = setup_camera(gaussians, args.width, args.height)
    
    # Render realistic
    realistic_image, render_time, stats = render_realistic(
        gaussians, camera, args.width, args.height, args.tile_size
    )
    
    # Save realistic rendering
    realistic_path = os.path.join(args.output_dir, 'realistic_render.png')
    save_image(realistic_image, realistic_path)
    
    # Print performance report
    print_performance_report(stats)
    
    # Display results
    if not args.no_display:
        display_image(realistic_image)
    
    # Summary
    print_header("Demo Complete")
    
    print("Output files saved to:", args.output_dir)
    print(f"  - realistic_render.png: Realistic rendering ({args.width}x{args.height})")
    
    print()
    print("Realistic Mode Features:")
    print("  - Full 3D Gaussian Splatting")
    print("  - Proper 2D projection with covariance")
    print("  - Alpha blending with depth sorting")
    print("  - Photorealistic rendering")
    print()
    print("Next Steps:")
    print("  - Try different PLY files: --ply-file your_scene.ply")
    print("  - Adjust resolution: --width 1920 --height 1080")
    print("  - Experiment with tile size: --tile-size 32")
    print("  - Run performance benchmarks: python demo_performance_benchmark.py")
    print()


if __name__ == "__main__":
    main()
