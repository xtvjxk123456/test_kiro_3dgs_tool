"""
Test Camera Extensions for Gaussian Splatting

This module tests the new methods added to the Camera class:
- get_focal_lengths()
- compute_jacobian()
"""

import numpy as np
import pytest
from camera import Camera


def test_get_focal_lengths_basic():
    """Test basic focal length calculation"""
    camera = Camera(fov=60.0, aspect_ratio=16/9)
    
    # Test with 1920x1080 resolution
    focal_x, focal_y = camera.get_focal_lengths(1920, 1080)
    
    # Focal lengths should be positive
    assert focal_x > 0
    assert focal_y > 0
    
    # For aspect ratio 16/9, focal_x should be larger than focal_y
    assert focal_x > focal_y
    
    # Verify the relationship: focal_x = focal_y * aspect_ratio
    assert np.isclose(focal_x, focal_y * camera.aspect_ratio, rtol=1e-6)


def test_get_focal_lengths_square_image():
    """Test focal lengths for square image"""
    camera = Camera(fov=90.0, aspect_ratio=1.0)
    
    # Test with square resolution
    focal_x, focal_y = camera.get_focal_lengths(800, 800)
    
    # For square image with aspect ratio 1.0, focal lengths should be equal
    assert np.isclose(focal_x, focal_y, rtol=1e-6)
    
    # For 90 degree FOV, focal length should be approximately image_size / 2
    expected_focal = 800 / (2 * np.tan(np.radians(90) / 2))
    assert np.isclose(focal_y, expected_focal, rtol=1e-6)


def test_get_focal_lengths_validation():
    """Test focal length calculation with invalid inputs"""
    camera = Camera()
    
    # Test with zero dimensions
    with pytest.raises(ValueError):
        camera.get_focal_lengths(0, 600)
    
    with pytest.raises(ValueError):
        camera.get_focal_lengths(800, 0)
    
    # Test with negative dimensions
    with pytest.raises(ValueError):
        camera.get_focal_lengths(-800, 600)
    
    # Test with non-convertible inputs
    with pytest.raises(TypeError):
        camera.get_focal_lengths("not_a_number", 600)


def test_compute_jacobian_basic():
    """Test basic Jacobian computation"""
    camera = Camera(fov=60.0, aspect_ratio=16/9)
    focal_x, focal_y = camera.get_focal_lengths(1920, 1080)
    
    # Test point in front of camera
    point_view = np.array([1.0, 2.0, 5.0])
    J = camera.compute_jacobian(point_view, focal_x, focal_y)
    
    # Jacobian should be 4x4
    assert J.shape == (4, 4)
    
    # Check structure: only top-left 2x3 block should be non-zero
    # Third and fourth rows should be zero
    assert np.allclose(J[2, :], 0.0)
    assert np.allclose(J[3, :], 0.0)
    
    # Fourth column should be zero
    assert np.allclose(J[:, 3], 0.0)
    
    # Check specific elements
    tx, ty, tz = point_view
    
    # J[0,0] = focal_x / tz
    assert np.isclose(J[0, 0], focal_x / tz)
    
    # J[0,2] = -focal_x * tx / tz^2
    assert np.isclose(J[0, 2], -focal_x * tx / (tz * tz))
    
    # J[1,1] = focal_y / tz
    assert np.isclose(J[1, 1], focal_y / tz)
    
    # J[1,2] = -focal_y * ty / tz^2
    assert np.isclose(J[1, 2], -focal_y * ty / (tz * tz))


def test_compute_jacobian_at_origin():
    """Test Jacobian for point at camera origin"""
    camera = Camera()
    focal_x, focal_y = camera.get_focal_lengths(800, 600)
    
    # Point at origin (tx=0, ty=0, tz=1)
    point_view = np.array([0.0, 0.0, 1.0])
    J = camera.compute_jacobian(point_view, focal_x, focal_y)
    
    # J[0,0] = focal_x / tz = focal_x
    assert np.isclose(J[0, 0], focal_x)
    
    # J[0,2] = -focal_x * 0 / tz^2 = 0
    assert np.isclose(J[0, 2], 0.0)
    
    # J[1,1] = focal_y / tz = focal_y
    assert np.isclose(J[1, 1], focal_y)
    
    # J[1,2] = -focal_y * 0 / tz^2 = 0
    assert np.isclose(J[1, 2], 0.0)


def test_compute_jacobian_depth_clamping():
    """Test that Jacobian handles near-zero depth"""
    camera = Camera()
    focal_x, focal_y = camera.get_focal_lengths(800, 600)
    
    # Point very close to camera (should be clamped)
    point_view = np.array([1.0, 1.0, 1e-8])
    J = camera.compute_jacobian(point_view, focal_x, focal_y)
    
    # Should not produce NaN or Inf
    assert not np.any(np.isnan(J))
    assert not np.any(np.isinf(J))
    
    # Jacobian should still be valid
    assert J.shape == (4, 4)


def test_compute_jacobian_homogeneous_coordinates():
    """Test Jacobian with homogeneous coordinates (4D point)"""
    camera = Camera()
    focal_x, focal_y = camera.get_focal_lengths(800, 600)
    
    # Test with 4D homogeneous point
    point_view = np.array([1.0, 2.0, 5.0, 1.0])
    J = camera.compute_jacobian(point_view, focal_x, focal_y)
    
    # Should work the same as 3D point
    assert J.shape == (4, 4)
    assert not np.any(np.isnan(J))
    
    # Compare with 3D version
    point_view_3d = np.array([1.0, 2.0, 5.0])
    J_3d = camera.compute_jacobian(point_view_3d, focal_x, focal_y)
    
    assert np.allclose(J, J_3d)


def test_compute_jacobian_validation():
    """Test Jacobian computation with invalid inputs"""
    camera = Camera()
    focal_x, focal_y = camera.get_focal_lengths(800, 600)
    
    # Test with wrong shape
    with pytest.raises(ValueError):
        camera.compute_jacobian(np.array([1.0, 2.0]), focal_x, focal_y)
    
    with pytest.raises(ValueError):
        camera.compute_jacobian(np.array([1.0, 2.0, 3.0, 4.0, 5.0]), focal_x, focal_y)
    
    # Test with non-numeric focal lengths
    point_view = np.array([1.0, 2.0, 5.0])
    with pytest.raises(TypeError):
        camera.compute_jacobian(point_view, "focal_x", focal_y)


def test_jacobian_covariance_projection_shape():
    """Test that Jacobian can be used for covariance projection"""
    camera = Camera()
    focal_x, focal_y = camera.get_focal_lengths(800, 600)
    
    # Create a simple 3D covariance matrix
    cov_3d = np.eye(3) * 0.5
    
    # Extend to 4D (homogeneous coordinates)
    cov_3d_homo = np.zeros((4, 4))
    cov_3d_homo[:3, :3] = cov_3d
    
    # Get Jacobian for a point
    point_view = np.array([0.0, 0.0, 5.0])
    J = camera.compute_jacobian(point_view, focal_x, focal_y)
    
    # Project covariance: Σ' = J * Σ * J^T
    cov_projected = J @ cov_3d_homo @ J.T
    
    # Result should be 4x4
    assert cov_projected.shape == (4, 4)
    
    # Extract 2x2 submatrix (x, y coordinates)
    cov_2d = cov_projected[:2, :2]
    
    # 2D covariance should be symmetric
    assert np.allclose(cov_2d, cov_2d.T)
    
    # Should be positive semi-definite (eigenvalues >= 0)
    eigenvalues = np.linalg.eigvalsh(cov_2d)
    assert np.all(eigenvalues >= -1e-10)  # Allow small numerical errors


if __name__ == "__main__":
    # Run tests
    test_get_focal_lengths_basic()
    test_get_focal_lengths_square_image()
    test_get_focal_lengths_validation()
    test_compute_jacobian_basic()
    test_compute_jacobian_at_origin()
    test_compute_jacobian_depth_clamping()
    test_compute_jacobian_homogeneous_coordinates()
    test_compute_jacobian_validation()
    test_jacobian_covariance_projection_shape()
    print("All tests passed!")
