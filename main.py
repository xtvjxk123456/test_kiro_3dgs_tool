"""
3D Gaussian Splatting Visualization - Main Entry Point

This is the main entry point for the 3D Gaussian Splatting visualization system.
It supports two rendering modes:
1. Legacy Mode: Simple Matplotlib 3D scatter plot visualization (original implementation)
2. Realistic Mode: Full 3D Gaussian Splatting rendering with tile-based rasterization

The realistic mode implements the complete rendering pipeline:
- 3D to 2D Gaussian projection with covariance transformation
- EWA (Elliptical Weighted Average) splatting
- Tile-based rendering for efficiency
- View frustum culling
- Alpha blending with early termination
- Spherical harmonics for view-dependent colors

Usage Examples:
--------------
# Legacy mode (default for backward compatibility)
python main.py --render-mode legacy

# Realistic mode with default settings
python main.py --render-mode realistic

# Realistic mode with custom resolution
python main.py --render-mode realistic --width 1920 --height 1080

# Load from PLY file
python main.py --render-mode realistic --ply-file scene.ply

# Custom tile size and culling
python main.py --render-mode realistic --tile-size 32 --enable-culling

# Performance benchmarking
python main.py --render-mode realistic --benchmark
"""

import argparse
import sys
import time
import numpy as np
from scene_manager import SceneManager
from tile_renderer import TileBasedRenderer
from ply_loader import PLYLoader
from camera import Camera


def parse_arguments():
    """
    Parse command line arguments.
    
    Supports both legacy and realistic rendering modes with various configuration options.
    
    Returns:
        argparse.Namespace: Parsed arguments
    """
    parser = argparse.ArgumentParser(
        description='3D Gaussian Splatting Visualization - Interactive demonstration of 3D Gaussian splatting technique',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Legacy mode (original Matplotlib visualization)
  %(prog)s --render-mode legacy
  %(prog)s --render-mode legacy --num-points 100
  
  # Realistic mode (full Gaussian Splatting rendering)
  %(prog)s --render-mode realistic
  %(prog)s --render-mode realistic --width 1920 --height 1080
  
  # Load from PLY file
  %(prog)s --render-mode realistic --ply-file scene.ply
  
  # Custom rendering configuration
  %(prog)s --render-mode realistic --tile-size 32 --enable-culling
  %(prog)s --render-mode realistic --sh-degree 1
  
  # Performance benchmarking
  %(prog)s --render-mode realistic --benchmark
  
  # Save output
  %(prog)s --render-mode realistic --output rendered_scene.png
        """
    )
    
    # ===================================================================
    # Rendering Mode Selection
    # ===================================================================
    parser.add_argument(
        '--render-mode',
        type=str,
        choices=['legacy', 'realistic'],
        default='legacy',
        metavar='MODE',
        help='''Rendering mode to use:
  legacy    - Original Matplotlib 3D scatter plot (fast, simple)
  realistic - Full Gaussian Splatting rendering (high quality, slower)
Default: legacy (for backward compatibility)'''
    )
    
    # ===================================================================
    # Scene Generation Options (for legacy mode or when no PLY file)
    # ===================================================================
    parser.add_argument(
        '--num-points',
        type=int,
        default=50,
        metavar='N',
        help='Number of Gaussian points per shape (default: 50). Used when generating demo scenes.'
    )
    
    parser.add_argument(
        '--shape',
        type=str,
        choices=['sphere', 'cube', 'demo'],
        default='demo',
        metavar='SHAPE',
        help='''Geometric shape to display: sphere, cube, or demo (default: demo).
  sphere - Single sphere in center
  cube   - Single cube in center
  demo   - Multiple shapes (spheres and cube)
Used when no PLY file is specified.'''
    )
    
    # ===================================================================
    # PLY File Loading (for realistic mode)
    # ===================================================================
    parser.add_argument(
        '--ply-file',
        type=str,
        default=None,
        metavar='FILE',
        help='''Path to PLY file to load (e.g., scene.ply).
If specified, loads Gaussians from PLY file instead of generating demo scene.
Supports standard point cloud PLY and 3D Gaussian Splatting PLY formats.
PLY file should contain positions (x, y, z) and optionally:
  - Colors (red, green, blue) or spherical harmonics (f_dc_*, f_rest_*)
  - Scales (scale_0, scale_1, scale_2)
  - Rotations (rot_0, rot_1, rot_2, rot_3)
  - Opacity (opacity)'''
    )
    
    # ===================================================================
    # Image Resolution (for realistic mode)
    # ===================================================================
    parser.add_argument(
        '--width',
        type=int,
        default=800,
        metavar='W',
        help='Output image width in pixels (default: 800). Used in realistic mode.'
    )
    
    parser.add_argument(
        '--height',
        type=int,
        default=600,
        metavar='H',
        help='Output image height in pixels (default: 600). Used in realistic mode.'
    )
    
    # ===================================================================
    # Rendering Configuration (for realistic mode)
    # ===================================================================
    parser.add_argument(
        '--tile-size',
        type=int,
        default=16,
        metavar='SIZE',
        help='''Tile size for tile-based rendering (default: 16).
Larger tiles: faster but less parallelizable
Smaller tiles: more parallelizable but more overhead
Common values: 8, 16, 32
Used in realistic mode.'''
    )
    
    parser.add_argument(
        '--enable-culling',
        action='store_true',
        default=True,
        help='''Enable view frustum culling (default: enabled).
Culling removes Gaussians outside the view frustum, significantly improving performance.
Disable with --no-culling for debugging.
Used in realistic mode.'''
    )
    
    parser.add_argument(
        '--no-culling',
        action='store_false',
        dest='enable_culling',
        help='Disable view frustum culling. Useful for debugging but slower.'
    )
    
    parser.add_argument(
        '--sh-degree',
        type=int,
        default=0,
        choices=[0, 1],
        metavar='DEGREE',
        help='''Spherical harmonics degree for view-dependent colors (default: 0).
  0 - Constant color (no view dependence)
  1 - Linear view dependence (simple lighting effects)
Higher degrees provide more realistic lighting but require SH coefficients in PLY file.
Used in realistic mode.'''
    )
    
    # ===================================================================
    # Performance Monitoring
    # ===================================================================
    parser.add_argument(
        '--benchmark',
        action='store_true',
        default=False,
        help='''Enable performance benchmarking mode.
Measures and reports rendering time and performance metrics.
Useful for performance analysis and optimization.'''
    )
    
    # ===================================================================
    # Output Options
    # ===================================================================
    parser.add_argument(
        '--output',
        type=str,
        default=None,
        metavar='FILE',
        help='''Save rendered image to specified file path (e.g., output.png).
Supports PNG, JPG, and other formats supported by PIL.
In legacy mode: saves screenshot of Matplotlib window.
In realistic mode: saves rendered image directly.'''
    )
    
    return parser.parse_args()


def create_custom_scene(scene_manager, shape, num_points):
    """
    Create a custom scene based on command line arguments.
    
    This function generates procedural Gaussian scenes for demonstration purposes.
    Used in legacy mode or when no PLY file is specified in realistic mode.
    
    Args:
        scene_manager: SceneManager instance
        shape: Shape type ('sphere', 'cube', or 'demo')
        num_points: Number of points to generate per shape
    """
    # Clear any existing Gaussians
    scene_manager.point_cloud.gaussians.clear()
    
    if shape == 'sphere':
        # Create a single sphere in the center
        scene_manager.point_cloud.create_sphere(
            center=[0.0, 0.0, 0.0],
            radius=1.0,
            num_points=num_points,
            color=[0.0, 0.5, 1.0]  # Light blue
        )
    elif shape == 'cube':
        # Create a single cube in the center
        scene_manager.point_cloud.create_cube(
            center=[0.0, 0.0, 0.0],
            size=2.0,
            num_points=num_points,
            color=[1.0, 0.5, 0.0]  # Orange
        )
    elif shape == 'demo':
        # Create the default demo scene with custom point count
        scene_manager.point_cloud.create_sphere(
            center=[-2.0, 0.0, 0.0],
            radius=0.8,
            num_points=num_points,
            color=[1.0, 0.0, 0.0]  # Red
        )
        
        scene_manager.point_cloud.create_cube(
            center=[2.0, 0.0, 0.0],
            size=1.5,
            num_points=num_points,
            color=[0.0, 0.0, 1.0]  # Blue
        )
        
        scene_manager.point_cloud.create_sphere(
            center=[0.0, 1.5, 0.0],
            radius=0.6,
            num_points=max(30, int(num_points * 0.6)),
            color=[0.0, 1.0, 0.0]  # Green
        )
        
        scene_manager.point_cloud.create_sphere(
            center=[0.0, -1.5, 0.0],
            radius=0.5,
            num_points=max(20, int(num_points * 0.4)),
            color=[1.0, 1.0, 0.0]  # Yellow
        )


def load_gaussians_from_ply(ply_file):
    """
    Load Gaussian primitives from a PLY file.
    
    Supports both standard point cloud PLY files and 3D Gaussian Splatting PLY files
    with additional parameters (scales, rotations, spherical harmonics, etc.).
    
    Args:
        ply_file: Path to PLY file
        
    Returns:
        List of Gaussian3D objects
        
    Raises:
        FileNotFoundError: If PLY file doesn't exist
        ValueError: If PLY file format is invalid
        IOError: If file cannot be read
    """
    print(f"\nLoading PLY file: {ply_file}")
    
    try:
        # Create PLY loader
        loader = PLYLoader()
        
        # Load PLY file
        ply_data = loader.load(ply_file)
        
        # Check what data was loaded
        print(f"  Loaded {len(ply_data['positions'])} points")
        if 'colors' in ply_data:
            print(f"  Found RGB colors")
        if 'sh_coeffs' in ply_data:
            sh_shape = ply_data['sh_coeffs'].shape
            print(f"  Found spherical harmonics coefficients: {sh_shape}")
        if 'scales' in ply_data:
            print(f"  Found scale parameters")
        if 'rotations' in ply_data:
            print(f"  Found rotation parameters")
        if 'opacities' in ply_data:
            print(f"  Found opacity parameters")
        
        # Initialize Gaussians from PLY data
        # If PLY has full Gaussian parameters, use them directly
        if 'scales' in ply_data and 'rotations' in ply_data:
            print("  Initializing Gaussians with full parameters from PLY...")
            gaussians = []
            
            positions = ply_data['positions']
            scales = ply_data['scales']
            rotations = ply_data['rotations']
            opacities = ply_data.get('opacities', np.full(len(positions), 0.9))
            
            # Handle colors or spherical harmonics
            if 'sh_coeffs' in ply_data:
                sh_coeffs = ply_data['sh_coeffs']
                colors = None
            else:
                colors = ply_data.get('colors', np.ones((len(positions), 3)))
                sh_coeffs = None
            
            # Create Gaussian objects
            from gaussian_model import Gaussian3D
            for i in range(len(positions)):
                gaussian = Gaussian3D(
                    position=positions[i],
                    scale=scales[i],
                    rotation=rotations[i],
                    color=colors[i] if colors is not None else np.array([1.0, 1.0, 1.0]),
                    opacity=opacities[i]
                )
                
                # Add spherical harmonics if available
                if sh_coeffs is not None:
                    gaussian.sh_coeffs = sh_coeffs[i]
                    gaussian.sh_degree = sh_coeffs.shape[1] - 1  # Degree = num_coeffs - 1
                
                gaussians.append(gaussian)
        else:
            # Initialize from basic point cloud data
            print("  Initializing Gaussians from point cloud...")
            gaussians = loader.initialize_gaussians_from_point_cloud(
                positions=ply_data['positions'],
                colors=ply_data.get('colors'),
                normals=ply_data.get('normals')
            )
        
        print(f"  Successfully created {len(gaussians)} Gaussian primitives")
        return gaussians
        
    except FileNotFoundError as e:
        print(f"\nError: PLY file not found: {ply_file}", file=sys.stderr)
        print(f"Please check that the file path is correct.", file=sys.stderr)
        raise
    except ValueError as e:
        print(f"\nError: Invalid PLY file format: {e}", file=sys.stderr)
        print(f"Please ensure the PLY file contains valid point cloud data.", file=sys.stderr)
        raise
    except Exception as e:
        print(f"\nError loading PLY file: {e}", file=sys.stderr)
        raise


def render_realistic_mode(gaussians, args):
    """
    Render using realistic 3D Gaussian Splatting pipeline.
    
    Implements the full rendering pipeline:
    1. Create camera
    2. Initialize tile-based renderer
    3. Render image
    4. Save or display result
    
    Args:
        gaussians: List of Gaussian3D objects to render
        args: Parsed command line arguments
        
    Returns:
        np.ndarray: Rendered image (H, W, 3) with RGB values in [0, 1]
    """
    print(f"\n{'='*70}")
    print("REALISTIC RENDERING MODE")
    print(f"{'='*70}")
    
    # ===================================================================
    # Step 1: Create Camera
    # ===================================================================
    print("\nStep 1: Setting up camera...")
    
    # Compute scene bounds to position camera appropriately
    positions = np.array([g.position for g in gaussians])
    scene_center = np.mean(positions, axis=0)
    scene_size = np.max(np.ptp(positions, axis=0))  # Range in each dimension
    
    # Position camera to view entire scene
    # Place camera at distance proportional to scene size
    camera_distance = scene_size * 2.5
    camera_position = scene_center + np.array([0.0, 0.0, camera_distance])
    
    print(f"  Scene center: {scene_center}")
    print(f"  Scene size: {scene_size:.2f}")
    print(f"  Camera position: {camera_position}")
    print(f"  Camera distance: {camera_distance:.2f}")
    
    # Create camera
    camera = Camera(
        position=camera_position,
        target=scene_center,
        up=np.array([0.0, 1.0, 0.0]),
        fov=60.0,  # Field of view in degrees
        aspect_ratio=args.width / args.height
    )
    
    print(f"  FOV: {camera.fov}°")
    print(f"  Aspect ratio: {camera.aspect_ratio:.2f}")
    
    # ===================================================================
    # Step 2: Initialize Tile-Based Renderer
    # ===================================================================
    print("\nStep 2: Initializing tile-based renderer...")
    print(f"  Image resolution: {args.width}x{args.height}")
    print(f"  Tile size: {args.tile_size}x{args.tile_size}")
    
    renderer = TileBasedRenderer(
        image_width=args.width,
        image_height=args.height,
        tile_size=args.tile_size
    )
    
    print(f"  Tile grid: {renderer.grid_width}x{renderer.grid_height} tiles")
    print(f"  Total tiles: {renderer.grid_width * renderer.grid_height}")
    print(f"  Culling: {'enabled' if args.enable_culling else 'disabled'}")
    
    # ===================================================================
    # Step 3: Render Image
    # ===================================================================
    print(f"\nStep 3: Rendering image...")
    print(f"  Number of Gaussians: {len(gaussians)}")
    
    # Start timing if benchmarking
    if args.benchmark:
        start_time = time.time()
    
    # Render the scene
    rendered_image = renderer.render(
        gaussians=gaussians,
        camera=camera,
        enable_culling=args.enable_culling
    )
    
    # End timing if benchmarking
    if args.benchmark:
        end_time = time.time()
        render_time = end_time - start_time
        
        print(f"\n{'='*70}")
        print("PERFORMANCE METRICS")
        print(f"{'='*70}")
        print(f"  Total rendering time: {render_time:.3f} seconds")
        print(f"  Gaussians per second: {len(gaussians)/render_time:.0f}")
        print(f"  Pixels rendered: {args.width * args.height:,}")
        print(f"  Pixels per second: {(args.width * args.height)/render_time:.0f}")
        print(f"  Megapixels per second: {(args.width * args.height)/render_time/1e6:.2f}")
    
    print(f"\nRendering complete!")
    print(f"  Output shape: {rendered_image.shape}")
    print(f"  Value range: [{rendered_image.min():.3f}, {rendered_image.max():.3f}]")
    
    return rendered_image


def save_rendered_image(image, output_path):
    """
    Save rendered image to file.
    
    Converts floating-point image [0, 1] to 8-bit RGB and saves using PIL.
    
    Args:
        image: NumPy array (H, W, 3) with values in [0, 1]
        output_path: Path to save image (e.g., "output.png")
    """
    try:
        from PIL import Image
        
        # Convert from float [0, 1] to uint8 [0, 255]
        image_uint8 = (np.clip(image, 0.0, 1.0) * 255).astype(np.uint8)
        
        # Create PIL Image and save
        pil_image = Image.fromarray(image_uint8, mode='RGB')
        pil_image.save(output_path)
        
        print(f"\nImage saved to: {output_path}")
        
    except ImportError:
        print("\nWarning: PIL/Pillow not available, cannot save image", file=sys.stderr)
        print("Install with: pip install Pillow", file=sys.stderr)
    except Exception as e:
        print(f"\nError saving image: {e}", file=sys.stderr)


def display_rendered_image(image, title="Rendered Image"):
    """
    Display rendered image using matplotlib.
    
    Args:
        image: NumPy array (H, W, 3) with values in [0, 1]
        title: Window title
    """
    try:
        import matplotlib.pyplot as plt
        
        plt.figure(figsize=(12, 9))
        plt.imshow(image)
        plt.title(title)
        plt.axis('off')
        plt.tight_layout()
        plt.show()
        
    except ImportError:
        print("\nWarning: matplotlib not available, cannot display image", file=sys.stderr)
    except Exception as e:
        print(f"\nError displaying image: {e}", file=sys.stderr)


def run_legacy_mode(args):
    """
    Run in legacy mode using original Matplotlib visualization.
    
    This mode uses the SceneManager and Visualizer classes to create
    an interactive 3D scatter plot visualization.
    
    Args:
        args: Parsed command line arguments
    """
    print(f"\n{'='*70}")
    print("LEGACY RENDERING MODE")
    print(f"{'='*70}")
    print("\nUsing original Matplotlib 3D scatter plot visualization")
    
    # Validate num_points
    if args.num_points <= 0:
        print(f"Error: --num-points must be positive, got {args.num_points}", file=sys.stderr)
        sys.exit(1)
    
    # Create the scene manager
    scene_manager = SceneManager()
    
    # Initialize all components
    scene_manager.initialize()
    
    # Create scene based on arguments
    print(f"\nCreating {args.shape} scene with {args.num_points} points per shape...")
    create_custom_scene(scene_manager, args.shape, args.num_points)
    
    print(f"Total Gaussians in scene: {scene_manager.point_cloud.num_points}")
    
    # Update the display
    scene_manager.visualizer.update_display(scene_manager.point_cloud)
    
    # Save screenshot if requested
    if args.output:
        try:
            print(f"\nSaving screenshot to {args.output}...")
            scene_manager.visualizer.save_screenshot(args.output)
            print(f"Screenshot saved successfully!")
        except Exception as e:
            print(f"Warning: Failed to save screenshot: {e}", file=sys.stderr)
    
    # Start the visualization (this will block until window is closed)
    print("\nStarting interactive visualization...")
    print("Controls:")
    print("  - Mouse drag: Rotate view")
    print("  - Mouse scroll: Zoom in/out")
    print("  - Arrow keys: Pan view")
    print("  - 'S' key: Save screenshot")
    print("  - 'R' key: Reset view")
    print("  - Close window to exit")
    scene_manager.run()


def run_realistic_mode(args):
    """
    Run in realistic mode using full Gaussian Splatting rendering.
    
    This mode implements the complete rendering pipeline with tile-based
    rasterization, view frustum culling, and alpha blending.
    
    Args:
        args: Parsed command line arguments
    """
    # ===================================================================
    # Load or Generate Gaussians
    # ===================================================================
    if args.ply_file:
        # Load from PLY file
        try:
            gaussians = load_gaussians_from_ply(args.ply_file)
        except Exception as e:
            print(f"\nFailed to load PLY file. Exiting.", file=sys.stderr)
            sys.exit(1)
    else:
        # Generate demo scene
        print(f"\nNo PLY file specified, generating demo scene...")
        print(f"  Shape: {args.shape}")
        print(f"  Points per shape: {args.num_points}")
        
        # Create scene manager to generate Gaussians
        scene_manager = SceneManager()
        scene_manager.initialize()
        create_custom_scene(scene_manager, args.shape, args.num_points)
        
        # Get Gaussians from point cloud
        gaussians = scene_manager.point_cloud.gaussians
        print(f"  Generated {len(gaussians)} Gaussians")
    
    # ===================================================================
    # Render Image
    # ===================================================================
    rendered_image = render_realistic_mode(gaussians, args)
    
    # ===================================================================
    # Save or Display Result
    # ===================================================================
    if args.output:
        # Save to file
        save_rendered_image(rendered_image, args.output)
    else:
        # Display interactively
        print("\nDisplaying rendered image...")
        print("Close the window to exit.")
        display_rendered_image(rendered_image, title="3D Gaussian Splatting - Realistic Rendering")


def main():
    """
    Main entry point for the application.
    
    Parses command line arguments and dispatches to appropriate rendering mode:
    - Legacy mode: Original Matplotlib 3D scatter plot visualization
    - Realistic mode: Full 3D Gaussian Splatting rendering pipeline
    """
    # Parse command line arguments
    args = parse_arguments()
    
    # Print header
    print(f"\n{'='*70}")
    print("3D GAUSSIAN SPLATTING VISUALIZATION")
    print(f"{'='*70}")
    
    # Dispatch to appropriate rendering mode
    if args.render_mode == 'legacy':
        run_legacy_mode(args)
    elif args.render_mode == 'realistic':
        run_realistic_mode(args)
    else:
        print(f"Error: Unknown render mode '{args.render_mode}'", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
