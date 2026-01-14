"""
Test Camera Type Safety

This test module verifies that the Camera class properly handles
type conversions and maintains type safety for position, target,
and up vector attributes.

Validates: Property 13 - Error inputs should not cause crashes
"""

import pytest
import numpy as np
from camera import Camera


def test_position_accepts_list():
    """Test that position can be set with a list."""
    camera = Camera()
    camera.position = [1, 2, 3]
    
    assert isinstance(camera.position, np.ndarray)
    assert camera.position.shape == (3,)
    assert np.allclose(camera.position, [1, 2, 3])


def test_position_accepts_tuple():
    """Test that position can be set with a tuple."""
    camera = Camera()
    camera.position = (4, 5, 6)
    
    assert isinstance(camera.position, np.ndarray)
    assert camera.position.shape == (3,)
    assert np.allclose(camera.position, [4, 5, 6])


def test_position_accepts_numpy_array():
    """Test that position can be set with a numpy array."""
    camera = Camera()
    camera.position = np.array([7, 8, 9])
    
    assert isinstance(camera.position, np.ndarray)
    assert camera.position.shape == (3,)
    assert np.allclose(camera.position, [7, 8, 9])


def test_target_accepts_list():
    """Test that target can be set with a list."""
    camera = Camera()
    camera.target = [1, 2, 3]
    
    assert isinstance(camera.target, np.ndarray)
    assert camera.target.shape == (3,)
    assert np.allclose(camera.target, [1, 2, 3])


def test_target_accepts_tuple():
    """Test that target can be set with a tuple."""
    camera = Camera()
    camera.target = (4, 5, 6)
    
    assert isinstance(camera.target, np.ndarray)
    assert camera.target.shape == (3,)
    assert np.allclose(camera.target, [4, 5, 6])


def test_up_accepts_list_and_normalizes():
    """Test that up vector can be set with a list and is normalized."""
    camera = Camera()
    camera.up = [0, 2, 0]  # Non-normalized
    
    assert isinstance(camera.up, np.ndarray)
    assert camera.up.shape == (3,)
    assert np.allclose(camera.up, [0, 1, 0])  # Should be normalized


def test_position_rejects_wrong_shape():
    """Test that position with wrong shape is rejected."""
    camera = Camera()
    
    with pytest.raises(ValueError, match="must have shape \\(3,\\)"):
        camera.position = [1, 2]  # Only 2 elements
    
    with pytest.raises(ValueError, match="must have shape \\(3,\\)"):
        camera.position = [1, 2, 3, 4]  # Too many elements


def test_target_rejects_wrong_shape():
    """Test that target with wrong shape is rejected."""
    camera = Camera()
    
    with pytest.raises(ValueError, match="must have shape \\(3,\\)"):
        camera.target = [1, 2]


def test_up_rejects_zero_vector():
    """Test that zero up vector is rejected."""
    camera = Camera()
    
    with pytest.raises(ValueError, match="cannot be zero"):
        camera.up = [0, 0, 0]


def test_position_rejects_invalid_type():
    """Test that invalid position type is rejected."""
    camera = Camera()
    
    with pytest.raises(TypeError, match="Failed to convert"):
        camera.position = "invalid"
    
    with pytest.raises(TypeError, match="Failed to convert"):
        camera.position = {"x": 1, "y": 2, "z": 3}


def test_rotate_after_list_assignment():
    """Test that rotate works after assigning position/target as lists."""
    camera = Camera()
    camera.position = [0, 0, 5]  # Assign as list
    camera.target = [0, 0, 0]    # Assign as list
    
    # This should not raise TypeError
    camera.rotate(0.1, 0.1)
    
    # Verify position is still a numpy array
    assert isinstance(camera.position, np.ndarray)
    assert isinstance(camera.target, np.ndarray)


def test_zoom_after_list_assignment():
    """Test that zoom works after assigning position/target as lists."""
    camera = Camera()
    camera.position = [0, 0, 5]  # Assign as list
    camera.target = [0, 0, 0]    # Assign as list
    
    initial_distance = camera.get_distance_to_target()
    
    # This should not raise TypeError
    camera.zoom(2.0)
    
    # Verify zoom worked
    new_distance = camera.get_distance_to_target()
    assert new_distance < initial_distance
    
    # Verify position is still a numpy array
    assert isinstance(camera.position, np.ndarray)


def test_pan_after_list_assignment():
    """Test that pan works after assigning position/target as lists."""
    camera = Camera()
    camera.position = [0, 0, 5]  # Assign as list
    camera.target = [0, 0, 0]    # Assign as list
    
    initial_position = camera.position.copy()
    initial_target = camera.target.copy()
    
    # This should not raise TypeError
    camera.pan(0.5, 0.5)
    
    # Verify pan worked (position and target should have moved)
    assert not np.allclose(camera.position, initial_position)
    assert not np.allclose(camera.target, initial_target)
    
    # Verify they are still numpy arrays
    assert isinstance(camera.position, np.ndarray)
    assert isinstance(camera.target, np.ndarray)


def test_mixed_type_operations():
    """Test operations with mixed type assignments."""
    camera = Camera()
    
    # Mix different types
    camera.position = [1, 2, 3]           # list
    camera.target = (0, 0, 0)             # tuple
    camera.up = np.array([0, 1, 0])       # numpy array
    
    # All operations should work
    camera.rotate(0.1, 0.1)
    camera.zoom(1.5)
    camera.pan(0.1, 0.1)
    
    # All should be numpy arrays
    assert isinstance(camera.position, np.ndarray)
    assert isinstance(camera.target, np.ndarray)
    assert isinstance(camera.up, np.ndarray)


def test_initialization_with_different_types():
    """Test that Camera can be initialized with different types."""
    # Initialize with lists
    camera1 = Camera(position=[1, 2, 3], target=[0, 0, 0], up=[0, 1, 0])
    assert isinstance(camera1.position, np.ndarray)
    
    # Initialize with tuples
    camera2 = Camera(position=(1, 2, 3), target=(0, 0, 0), up=(0, 1, 0))
    assert isinstance(camera2.position, np.ndarray)
    
    # Initialize with numpy arrays
    camera3 = Camera(
        position=np.array([1, 2, 3]),
        target=np.array([0, 0, 0]),
        up=np.array([0, 1, 0])
    )
    assert isinstance(camera3.position, np.ndarray)
    
    # All should produce equivalent results
    assert np.allclose(camera1.position, camera2.position)
    assert np.allclose(camera2.position, camera3.position)


def test_property_13_no_crash_on_invalid_input():
    """
    Property 13: Error inputs should not cause crashes.
    
    Test that invalid inputs are handled gracefully with meaningful errors
    rather than causing uncaught exceptions or crashes.
    """
    camera = Camera()
    
    # Test various invalid inputs - should raise appropriate exceptions
    invalid_inputs = [
        "string",
        123,
        None,
        {"x": 1},
        [1, 2],  # Wrong shape
        [1, 2, 3, 4],  # Wrong shape
    ]
    
    for invalid_input in invalid_inputs:
        try:
            camera.position = invalid_input
            # If we get here with wrong shape, that's a test failure
            if invalid_input in [[1, 2], [1, 2, 3, 4]]:
                pytest.fail(f"Should have raised ValueError for {invalid_input}")
        except (TypeError, ValueError) as e:
            # Expected - graceful error handling
            assert len(str(e)) > 0  # Error message should be meaningful
        except Exception as e:
            # Unexpected exception type
            pytest.fail(f"Unexpected exception type {type(e)} for input {invalid_input}: {e}")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
