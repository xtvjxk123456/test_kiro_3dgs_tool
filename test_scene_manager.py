"""
Test SceneManager basic functionality
"""

import numpy as np
from scene_manager import SceneManager


def test_scene_manager_initialization():
    """Test that SceneManager initializes all components."""
    manager = SceneManager()
    
    # Check that all components are created
    assert manager.point_cloud is not None, "Point cloud should be initialized"
    assert manager.camera is not None, "Camera should be initialized"
    assert manager.renderer is not None, "Renderer should be initialized"
    assert manager.visualizer is not None, "Visualizer should be initialized"
    
    # Check that point cloud starts empty
    assert manager.point_cloud.num_points == 0, "Point cloud should start empty"
    
    print("✓ SceneManager initialization test passed")


def test_scene_manager_initialize():
    """Test that initialize() sets up components correctly."""
    manager = SceneManager()
    manager.initialize()
    
    # Check that visualizer is initialized
    assert manager.visualizer.fig is not None, "Visualizer figure should be initialized"
    assert manager.visualizer.ax is not None, "Visualizer axes should be initialized"
    
    # Check that camera has default parameters
    assert np.allclose(manager.camera.position, [0, 0, 5]), "Camera position should be default"
    assert np.allclose(manager.camera.target, [0, 0, 0]), "Camera target should be default"
    assert np.allclose(manager.camera.up, [0, 1, 0]), "Camera up should be default"
    assert manager.camera.fov == 60.0, "Camera FOV should be default"
    
    print("✓ SceneManager initialize test passed")


def test_create_demo_scene():
    """Test that create_demo_scene() creates Gaussians."""
    manager = SceneManager()
    manager.create_demo_scene()
    
    # Check that Gaussians were created
    assert manager.point_cloud.num_points > 0, "Demo scene should create Gaussians"
    
    # Expected: 50 (red sphere) + 50 (blue cube) + 40 (green sphere) + 30 (yellow sphere) = 170
    expected_points = 50 + 50 + 40 + 30
    assert manager.point_cloud.num_points == expected_points, \
        f"Demo scene should create {expected_points} points, got {manager.point_cloud.num_points}"
    
    # Check that colors are diverse (not all the same)
    colors = manager.point_cloud.get_colors()
    unique_colors = np.unique(colors, axis=0)
    assert len(unique_colors) >= 4, "Demo scene should have at least 4 different colors"
    
    print("✓ Create demo scene test passed")


def test_update():
    """Test that update() refreshes the display."""
    manager = SceneManager()
    manager.initialize()
    manager.create_demo_scene()
    
    # Update should not raise an error
    try:
        manager.update()
        print("✓ Update test passed")
    except Exception as e:
        print(f"✗ Update test failed: {e}")
        raise


def test_handle_user_input():
    """Test that handle_user_input() doesn't crash."""
    manager = SceneManager()
    
    # Should handle None event gracefully
    try:
        manager.handle_user_input(None)
        print("✓ Handle user input test passed")
    except Exception as e:
        print(f"✗ Handle user input test failed: {e}")
        raise


if __name__ == "__main__":
    print("Running SceneManager tests...\n")
    
    test_scene_manager_initialization()
    test_scene_manager_initialize()
    test_create_demo_scene()
    test_update()
    test_handle_user_input()
    
    print("\n✓ All SceneManager tests passed!")
