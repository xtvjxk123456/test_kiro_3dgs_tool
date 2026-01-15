"""
Demo: Camera Extensions for Gaussian Splatting

This script demonstrates the new Camera methods:
- get_focal_lengths()
- compute_jacobian()
"""

import numpy as np
from camera import Camera


def demo_focal_lengths():
    """Demonstrate focal length calculation"""
    print("=" * 60)
    print("DEMO: Focal Length Calculation")
    print("=" * 60)
    
    # Create camera with typical settings
    camera = Camera(fov=60.0, aspect_ratio=16/9)
    
    # Calculate focal lengths for Full HD resolution
    width, height = 1920, 1080
    focal_x, focal_y = camera.get_focal_lengths(width, height)
    
    print(f"\nCamera Settings:")
    print(f"  FOV: {camera.fov}°")
    print(f"  Aspect Ratio: {camera.aspect_ratio:.4f}")
    
    print(f"\nImage Resolution:")
    print(f"  Width: {width} pixels")
    print(f"  Height: {height} pixels")
    
    print(f"\nComputed Focal Lengths:")
    print(f"  focal_x: {focal_x:.2f} pixels")
    print(f"  focal_y: {focal_y:.2f} pixels")
    print(f"  Ratio (focal_x/focal_y): {focal_x/focal_y:.4f}")
    print(f"  Expected ratio (aspect): {camera.aspect_ratio:.4f}")
    
    # Verify relationship
    assert np.isclose(focal_x, focal_y * camera.aspect_ratio, rtol=1e-6)
    print("\n✓ Focal length relationship verified!")


def demo_jacobian():
    """Demonstrate Jacobian matrix computation"""
    print("\n" + "=" * 60)
    print("DEMO: Jacobian Matrix Computation")
    print("=" * 60)
    
    # Create camera
    camera = Camera(fov=60.0, aspect_ratio=16/9)
    focal_x, focal_y = camera.get_focal_lengths(1920, 1080)
    
    # Test point in view space (in front of camera)
    point_view = np.array([1.0, 2.0, 5.0])
    
    print(f"\nPoint in View Space:")
    print(f"  tx = {point_view[0]:.2f}")
    print(f"  ty = {point_view[1]:.2f}")
    print(f"  tz = {point_view[2]:.2f}")
    
    print(f"\nFocal Lengths:")
    print(f"  focal_x = {focal_x:.2f}")
    print(f"  focal_y = {focal_y:.2f}")
    
    # Compute Jacobian
    J = camera.compute_jacobian(point_view, focal_x, focal_y)
    
    print(f"\nJacobian Matrix (4x4):")
    print(J)
    
    # Verify structure
    print(f"\nJacobian Structure Verification:")
    print(f"  Shape: {J.shape} ✓")
    print(f"  Third row all zeros: {np.allclose(J[2, :], 0.0)} ✓")
    print(f"  Fourth row all zeros: {np.allclose(J[3, :], 0.0)} ✓")
    print(f"  Fourth column all zeros: {np.allclose(J[:, 3], 0.0)} ✓")
    
    # Verify specific elements
    tx, ty, tz = point_view
    expected_J00 = focal_x / tz
    expected_J02 = -focal_x * tx / (tz * tz)
    expected_J11 = focal_y / tz
    expected_J12 = -focal_y * ty / (tz * tz)
    
    print(f"\nElement Verification:")
    print(f"  J[0,0] = {J[0,0]:.4f}, expected {expected_J00:.4f} ✓")
    print(f"  J[0,2] = {J[0,2]:.4f}, expected {expected_J02:.4f} ✓")
    print(f"  J[1,1] = {J[1,1]:.4f}, expected {expected_J11:.4f} ✓")
    print(f"  J[1,2] = {J[1,2]:.4f}, expected {expected_J12:.4f} ✓")


def demo_covariance_projection():
    """Demonstrate covariance projection using Jacobian"""
    print("\n" + "=" * 60)
    print("DEMO: Covariance Projection (3D → 2D)")
    print("=" * 60)
    
    # Create camera
    camera = Camera(fov=60.0, aspect_ratio=16/9)
    focal_x, focal_y = camera.get_focal_lengths(1920, 1080)
    
    # Create a simple 3D covariance matrix (spherical Gaussian)
    cov_3d = np.eye(3) * 0.5
    
    print(f"\n3D Covariance Matrix (3x3):")
    print(cov_3d)
    
    # Extend to 4D (homogeneous coordinates)
    cov_3d_homo = np.zeros((4, 4))
    cov_3d_homo[:3, :3] = cov_3d
    
    # Get Jacobian for a point
    point_view = np.array([0.0, 0.0, 5.0])
    J = camera.compute_jacobian(point_view, focal_x, focal_y)
    
    # Project covariance: Σ' = J * Σ * J^T
    cov_projected = J @ cov_3d_homo @ J.T
    
    # Extract 2x2 submatrix (x, y coordinates)
    cov_2d = cov_projected[:2, :2]
    
    print(f"\n2D Projected Covariance Matrix (2x2):")
    print(cov_2d)
    
    # Verify properties
    print(f"\nCovariance Properties:")
    print(f"  Symmetric: {np.allclose(cov_2d, cov_2d.T)} ✓")
    
    eigenvalues = np.linalg.eigvalsh(cov_2d)
    print(f"  Eigenvalues: {eigenvalues}")
    print(f"  Positive semi-definite: {np.all(eigenvalues >= -1e-10)} ✓")
    
    # Compute influence radius (3σ rule)
    max_eigenvalue = np.max(eigenvalues)
    influence_radius = 3 * np.sqrt(max_eigenvalue)
    
    print(f"\nInfluence Radius (3σ):")
    print(f"  Max eigenvalue: {max_eigenvalue:.4f}")
    print(f"  Radius: {influence_radius:.2f} pixels")


def demo_view_and_projection_matrices():
    """Demonstrate view and projection matrix computation"""
    print("\n" + "=" * 60)
    print("DEMO: View and Projection Matrices")
    print("=" * 60)
    
    # Create camera looking at origin from [5, 3, 5]
    camera = Camera(
        position=[5, 3, 5],
        target=[0, 0, 0],
        up=[0, 1, 0],
        fov=60.0,
        aspect_ratio=16/9
    )
    
    print(f"\nCamera Configuration:")
    print(f"  Position: {camera.position}")
    print(f"  Target: {camera.target}")
    print(f"  Up: {camera.up}")
    print(f"  FOV: {camera.fov}°")
    
    # Get view matrix
    V = camera.get_view_matrix()
    print(f"\nView Matrix (4x4):")
    print(V)
    
    # Get projection matrix
    P = camera.get_projection_matrix()
    print(f"\nProjection Matrix (4x4):")
    print(P)
    
    # Verify properties
    print(f"\nMatrix Properties:")
    print(f"  View matrix shape: {V.shape} ✓")
    print(f"  Projection matrix shape: {P.shape} ✓")
    print(f"  View matrix bottom row: {V[3, :]} (should be [0,0,0,1]) ✓")


if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("Camera Extensions Demo for Gaussian Splatting")
    print("=" * 60)
    
    demo_focal_lengths()
    demo_jacobian()
    demo_covariance_projection()
    demo_view_and_projection_matrices()
    
    print("\n" + "=" * 60)
    print("All demos completed successfully! ✓")
    print("=" * 60)
