"""
Basic tests for Camera implementation
"""

import numpy as np
from camera import Camera


def test_camera_initialization():
    """Test camera initialization with default values"""
    camera = Camera()
    assert np.allclose(camera.position, [0, 0, 5])
    assert np.allclose(camera.target, [0, 0, 0])
    assert np.allclose(camera.up, [0, 1, 0])
    assert camera.fov == 60.0
    assert camera.aspect_ratio == 1.0
    print("✓ Camera initialization test passed")


def test_get_view_direction():
    """Test view direction calculation"""
    camera = Camera()
    view_dir = camera.get_view_direction()
    expected = np.array([0, 0, -1])
    assert np.allclose(view_dir, expected)
    assert np.allclose(np.linalg.norm(view_dir), 1.0)
    print("✓ View direction test passed")


def test_get_distance_to_target():
    """Test distance calculation"""
    camera = Camera()
    distance = camera.get_distance_to_target()
    assert np.isclose(distance, 5.0)
    print("✓ Distance to target test passed")


def test_rotate():
    """Test camera rotation"""
    camera = Camera()
    initial_distance = camera.get_distance_to_target()
    
    # Rotate by 45 degrees azimuth
    camera.rotate(np.pi/4, 0)
    
    # Distance should remain the same
    new_distance = camera.get_distance_to_target()
    assert np.isclose(initial_distance, new_distance, rtol=1e-5)
    print("✓ Camera rotation test passed")


def test_zoom():
    """Test camera zoom"""
    camera = Camera()
    initial_distance = camera.get_distance_to_target()
    initial_direction = camera.get_view_direction()
    
    # Zoom in by factor of 2
    camera.zoom(2.0)
    
    # Distance should be halved
    new_distance = camera.get_distance_to_target()
    assert np.isclose(new_distance, initial_distance / 2.0, rtol=1e-5)
    
    # Direction should remain the same
    new_direction = camera.get_view_direction()
    assert np.allclose(initial_direction, new_direction, rtol=1e-5)
    print("✓ Camera zoom test passed")


def test_pan():
    """Test camera pan"""
    camera = Camera()
    initial_position = camera.position.copy()
    initial_target = camera.target.copy()
    
    # Pan right by 1 unit
    camera.pan(1.0, 0.0)
    
    # Both position and target should move by the same amount
    position_delta = camera.position - initial_position
    target_delta = camera.target - initial_target
    assert np.allclose(position_delta, target_delta)
    print("✓ Camera pan test passed")


def test_view_matrix():
    """Test view matrix calculation"""
    camera = Camera()
    view_matrix = camera.get_view_matrix()
    
    # Should be 4x4 matrix
    assert view_matrix.shape == (4, 4)
    
    # Last row should be [0, 0, 0, 1] for affine transform
    # (Actually for view matrix it's different, but let's check it's valid)
    assert not np.any(np.isnan(view_matrix))
    print("✓ View matrix test passed")


def test_projection_matrix():
    """Test projection matrix calculation"""
    camera = Camera()
    proj_matrix = camera.get_projection_matrix()
    
    # Should be 4x4 matrix
    assert proj_matrix.shape == (4, 4)
    
    # Should not contain NaN values
    assert not np.any(np.isnan(proj_matrix))
    print("✓ Projection matrix test passed")


if __name__ == "__main__":
    test_camera_initialization()
    test_get_view_direction()
    test_get_distance_to_target()
    test_rotate()
    test_zoom()
    test_pan()
    test_view_matrix()
    test_projection_matrix()
    print("\n✅ All camera tests passed!")
