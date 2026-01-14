"""
3D Gaussian Splatting Visualization - Main Entry Point

This is the main entry point for the 3D Gaussian Splatting visualization system.
It creates a demonstration scene and launches the interactive visualization.
"""

import argparse
import sys
from scene_manager import SceneManager


def parse_arguments():
    """
    Parse command line arguments.
    
    Returns:
        argparse.Namespace: Parsed arguments
    """
    parser = argparse.ArgumentParser(
        description='3D Gaussian Splatting Visualization - Interactive demonstration of 3D Gaussian splatting technique',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s                                    # Run with default demo scene
  %(prog)s --num-points 100                   # Create scene with 100 points per shape
  %(prog)s --shape sphere                     # Create only a sphere
  %(prog)s --shape cube --num-points 200      # Create a cube with 200 points
  %(prog)s --output screenshot.png            # Save screenshot on startup
        """
    )
    
    parser.add_argument(
        '--num-points',
        type=int,
        default=50,
        metavar='N',
        help='Number of Gaussian points per shape (default: 50)'
    )
    
    parser.add_argument(
        '--shape',
        type=str,
        choices=['sphere', 'cube', 'demo'],
        default='demo',
        metavar='SHAPE',
        help='Geometric shape to display: sphere, cube, or demo (default: demo - shows multiple shapes)'
    )
    
    parser.add_argument(
        '--output',
        type=str,
        default=None,
        metavar='FILE',
        help='Save screenshot to specified file path (e.g., screenshot.png)'
    )
    
    return parser.parse_args()


def create_custom_scene(scene_manager, shape, num_points):
    """
    Create a custom scene based on command line arguments.
    
    Args:
        scene_manager: SceneManager instance
        shape: Shape type ('sphere', 'cube', or 'demo')
        num_points: Number of points to generate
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


def main():
    """
    Main entry point for the application.
    
    Parses command line arguments, creates a SceneManager instance,
    initializes a scene based on arguments, and starts the interactive visualization.
    """
    # Parse command line arguments
    args = parse_arguments()
    
    # Validate num_points
    if args.num_points <= 0:
        print(f"Error: --num-points must be positive, got {args.num_points}", file=sys.stderr)
        sys.exit(1)
    
    # Create the scene manager
    scene_manager = SceneManager()
    
    # Initialize all components
    scene_manager.initialize()
    
    # Create scene based on arguments
    print(f"Creating {args.shape} scene with {args.num_points} points per shape...")
    create_custom_scene(scene_manager, args.shape, args.num_points)
    
    print(f"Total Gaussians in scene: {scene_manager.point_cloud.num_points}")
    
    # Update the display
    scene_manager.visualizer.update_display(scene_manager.point_cloud)
    
    # Save screenshot if requested
    if args.output:
        try:
            print(f"Saving screenshot to {args.output}...")
            scene_manager.visualizer.save_screenshot(args.output)
            print(f"Screenshot saved successfully!")
        except Exception as e:
            print(f"Warning: Failed to save screenshot: {e}", file=sys.stderr)
    
    # Start the visualization (this will block until window is closed)
    print("Starting interactive visualization...")
    print("Controls:")
    print("  - Mouse drag: Rotate view")
    print("  - Mouse scroll: Zoom in/out")
    print("  - Arrow keys: Pan view")
    print("  - 'S' key: Save screenshot")
    print("  - 'R' key: Reset view")
    print("  - Close window to exit")
    scene_manager.run()


if __name__ == "__main__":
    main()
