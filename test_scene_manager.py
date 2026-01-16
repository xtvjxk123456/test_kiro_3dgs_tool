"""
Test SceneManager basic functionality
"""

import numpy as np
from scene_manager import SceneManager


def test_scene_manager_initialization():
    """Test that SceneManager initializes point cloud."""
    manager = SceneManager()
    
    # Check that point cloud is created
    assert manager.point_cloud is not None, "Point cloud should be initialized"
    
    # Check that point cloud starts empty
    assert manager.point_cloud.num_points == 0, "Point cloud should start empty"
    
    # Verify visualizer is NOT created (removed in task 2)
    assert not hasattr(manager, 'visualizer'), "Visualizer should not exist after legacy mode removal"
    
    print("✓ SceneManager initialization test passed")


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


if __name__ == "__main__":
    print("Running SceneManager tests...\n")
    
    test_scene_manager_initialization()
    test_create_demo_scene()
    
    print("\n✓ All SceneManager tests passed!")
