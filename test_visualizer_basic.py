"""
Basic tests for Visualizer class
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend for testing
import matplotlib.pyplot as plt
from visualizer import Visualizer
from point_cloud import GaussianPointCloud
from camera import Camera


def test_visualizer_initialization():
    """Test that visualizer can be initialized."""
    viz = Visualizer()
    assert viz.fig is None
    assert viz.ax is None
    assert viz.camera is None
    assert viz.point_cloud is None
    print("✓ Visualizer initialization test passed")


def test_initialize_plot():
    """Test that plot can be initialized."""
    viz = Visualizer()
    viz.initialize_plot()
    
    assert viz.fig is not None
    assert viz.ax is not None
    assert viz.ax.get_xlabel() == 'X'
    assert viz.ax.get_ylabel() == 'Y'
    assert viz.ax.get_zlabel() == 'Z'
    
    plt.close(viz.fig)
    print("✓ Initialize plot test passed")


def test_update_display_empty():
    """Test updating display with empty point cloud."""
    viz = Visualizer()
    viz.initialize_plot()
    
    pc = GaussianPointCloud()
    viz.update_display(pc)
    
    assert viz.point_cloud is pc
    
    plt.close(viz.fig)
    print("✓ Update display (empty) test passed")


def test_update_display_with_points():
    """Test updating display with point cloud containing points."""
    viz = Visualizer()
    viz.initialize_plot()
    
    pc = GaussianPointCloud()
    pc.create_sphere([0, 0, 0], 1.0, 10, [1, 0, 0])
    
    viz.update_display(pc)
    
    assert viz.point_cloud is pc
    assert len(viz.point_cloud.gaussians) == 10
    
    plt.close(viz.fig)
    print("✓ Update display (with points) test passed")


def test_setup_event_handlers():
    """Test that event handlers can be set up."""
    viz = Visualizer()
    viz.initialize_plot()
    
    camera = Camera()
    viz.setup_event_handlers(camera)
    
    assert viz.camera is camera
    
    plt.close(viz.fig)
    print("✓ Setup event handlers test passed")


def test_save_screenshot():
    """Test screenshot saving functionality."""
    import os
    
    viz = Visualizer()
    viz.initialize_plot()
    
    pc = GaussianPointCloud()
    pc.create_sphere([0, 0, 0], 1.0, 5, [0, 1, 0])
    viz.update_display(pc)
    
    # Save screenshot
    filename = 'test_screenshot.png'
    viz.save_screenshot(filename)
    
    # Check file was created
    assert os.path.exists(filename)
    
    # Clean up
    os.remove(filename)
    plt.close(viz.fig)
    print("✓ Save screenshot test passed")


def test_save_screenshot_unsupported_format():
    """Test screenshot saving with unsupported format defaults to PNG."""
    import os
    
    viz = Visualizer()
    viz.initialize_plot()
    
    pc = GaussianPointCloud()
    pc.create_sphere([0, 0, 0], 1.0, 5, [0, 0, 1])
    viz.update_display(pc)
    
    # Try to save with unsupported format
    filename = 'test_screenshot.txt'
    viz.save_screenshot(filename)
    
    # Should create .txt.png file
    expected_filename = 'test_screenshot.txt.png'
    assert os.path.exists(expected_filename)
    
    # Clean up
    os.remove(expected_filename)
    plt.close(viz.fig)
    print("✓ Save screenshot (unsupported format) test passed")


if __name__ == '__main__':
    test_visualizer_initialization()
    test_initialize_plot()
    test_update_display_empty()
    test_update_display_with_points()
    test_setup_event_handlers()
    test_save_screenshot()
    test_save_screenshot_unsupported_format()
    print("\n✅ All visualizer basic tests passed!")
