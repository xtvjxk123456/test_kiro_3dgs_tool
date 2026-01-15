"""
Demo script for the Rasterizer module.

This script demonstrates the core functionality of the GaussianRasterizer,
including 3D to 2D projection, eigenvalue computation, and Gaussian evaluation.
"""

import numpy as np
from rasterizer import GaussianRasterizer
from camera import Camera
from gaussian_model import Gaussian3D


def demo_basic_projection():
    """Demonstrate basic 3D to 2D projection."""
    print("=" * 60)
    print("Demo: Basic 3D to 2D Projection")
    print("=" * 60)
    
    # Create camera
    camera = Camera(
        position=[0, 0, 5],
        target=[0, 0, 0],
        fov=60,
        aspect_ratio=800/600
    )
    
    # Create rasterizer
    rasterizer = GaussianRasterizer(camera, 800, 600)
    print(f"Rasterizer initialized:")
    print(f"  Image size: {rasterizer.image_width}x{rasterizer.image_height}")
    print(f"  Focal lengths: fx={rasterizer.focal_x:.2f}, fy={rasterizer.focal_y:.2f}")
    print()
    
    # Create a Gaussian at the origin
    gaussian = Gaussian3D(
        position=[0, 0, 0],
        scale=[1, 1, 1],
        rotation=[1, 0, 0, 0],  # Identity rotation
        color=[1, 0, 0],  # Red
        opacity=0.8
    )
    
    print(f"Gaussian properties:")
    print(f"  Position: {gaussian.position}")
    print(f"  Scale: {gaussian.scale}")
    print(f"  Color: {gaussian.color}")
    print(f"  Opacity: {gaussian.opacity}")
    print()
    
    # Project to 2D
    result = rasterizer.project_gaussian_to_2d(gaussian)
    
    print(f"Projection result:")
    print(f"  Valid: {result['valid']}")
    print(f"  Depth: {result['depth']:.2f}")
    print(f"  Center 2D: ({result['center_2d'][0]:.2f}, {result['center_2d'][1]:.2f})")
    print(f"  2D Covariance:")
    print(f"    {result['cov_2d']}")
    print(f"  Color: {result['color']}")
    print(f"  Opacity: {result['opacity']}")
    print()


def demo_eigenvalues_and_radius():
    """Demonstrate eigenvalue computation and influence radius."""
    print("=" * 60)
    print("Demo: Eigenvalues and Influence Radius")
    print("=" * 60)
    
    camera = Camera()
    rasterizer = GaussianRasterizer(camera, 800, 600)
    
    # Test different covariance matrices
    test_cases = [
        ("Identity", np.eye(2)),
        ("Diagonal", np.array([[4.0, 0.0], [0.0, 1.0]])),
        ("Symmetric", np.array([[2.0, 0.5], [0.5, 1.0]])),
    ]
    
    for name, cov_2d in test_cases:
        print(f"{name} matrix:")
        print(f"  {cov_2d}")
        
        # Compute eigenvalues
        lambda1, lambda2 = rasterizer.compute_eigenvalues(cov_2d)
        print(f"  Eigenvalues: λ1={lambda1:.4f}, λ2={lambda2:.4f}")
        
        # Verify properties
        trace = cov_2d[0, 0] + cov_2d[1, 1]
        det = cov_2d[0, 0] * cov_2d[1, 1] - cov_2d[0, 1] * cov_2d[1, 0]
        print(f"  Trace check: λ1+λ2={lambda1+lambda2:.4f}, trace={trace:.4f}")
        print(f"  Det check: λ1*λ2={lambda1*lambda2:.4f}, det={det:.4f}")
        
        # Compute influence radius
        radius = rasterizer.compute_influence_radius(lambda1)
        print(f"  Influence radius: {radius:.2f} pixels")
        print(f"  Coverage area: ~{2*radius:.0f}x{2*radius:.0f} pixels")
        print()


def demo_gaussian_evaluation():
    """Demonstrate 2D Gaussian evaluation."""
    print("=" * 60)
    print("Demo: 2D Gaussian Evaluation")
    print("=" * 60)
    
    camera = Camera()
    rasterizer = GaussianRasterizer(camera, 800, 600)
    
    # Gaussian center and covariance
    center = np.array([100.0, 100.0])
    cov_inv = np.eye(2)  # Unit covariance
    
    print(f"Gaussian center: ({center[0]}, {center[1]})")
    print(f"Covariance inverse (identity):")
    print(f"  {cov_inv}")
    print()
    
    # Evaluate at different distances
    distances = [0, 1, 2, 3, 4, 5]
    print("Gaussian weights at different distances:")
    print(f"{'Distance':>10} {'Weight':>12} {'Percentage':>12}")
    print("-" * 36)
    
    for dist in distances:
        pixel = center + np.array([dist, 0])
        weight = rasterizer.evaluate_gaussian_2d(pixel, center, cov_inv)
        percentage = weight * 100
        print(f"{dist:>10.0f} {weight:>12.6f} {percentage:>11.2f}%")
    
    print()
    print("Note: At 3σ distance, weight drops to ~1%, which is why")
    print("      we use 3σ as the influence radius cutoff.")
    print()


def demo_multiple_gaussians():
    """Demonstrate projecting multiple Gaussians."""
    print("=" * 60)
    print("Demo: Multiple Gaussians")
    print("=" * 60)
    
    camera = Camera(position=[0, 0, 10], target=[0, 0, 0], fov=60)
    rasterizer = GaussianRasterizer(camera, 800, 600)
    
    # Create multiple Gaussians at different positions
    positions = [
        [0, 0, 0],      # Center
        [-2, 0, 0],     # Left
        [2, 0, 0],      # Right
        [0, 2, 0],      # Top
        [0, -2, 0],     # Bottom
    ]
    
    colors = [
        [1, 0, 0],      # Red
        [0, 1, 0],      # Green
        [0, 0, 1],      # Blue
        [1, 1, 0],      # Yellow
        [1, 0, 1],      # Magenta
    ]
    
    print(f"Projecting {len(positions)} Gaussians:")
    print()
    
    for i, (pos, color) in enumerate(zip(positions, colors)):
        gaussian = Gaussian3D(
            position=pos,
            scale=[0.5, 0.5, 0.5],
            color=color,
            opacity=0.8
        )
        
        result = rasterizer.project_gaussian_to_2d(gaussian)
        
        if result['valid']:
            center_2d = result['center_2d']
            lambda1, lambda2 = rasterizer.compute_eigenvalues(result['cov_2d'])
            radius = rasterizer.compute_influence_radius(lambda1)
            
            print(f"Gaussian {i+1}:")
            print(f"  3D Position: {pos}")
            print(f"  2D Center: ({center_2d[0]:.1f}, {center_2d[1]:.1f})")
            print(f"  Depth: {result['depth']:.2f}")
            print(f"  Radius: {radius:.1f} pixels")
            print(f"  Color: {color}")
            print()


if __name__ == "__main__":
    demo_basic_projection()
    demo_eigenvalues_and_radius()
    demo_gaussian_evaluation()
    demo_multiple_gaussians()
    
    print("=" * 60)
    print("All demos completed successfully!")
    print("=" * 60)
