"""
Basic tests for TileBasedRenderer

These tests verify the core functionality of the tile-based renderer.
"""

import numpy as np
import pytest
from tile_renderer import TileBasedRenderer
from gaussian_model import Gaussian3D
from camera import Camera


def test_tile_renderer_initialization():
    """Test that TileBasedRenderer initializes correctly."""
    renderer = TileBasedRenderer(800, 600, tile_size=16)
    
    assert renderer.image_width == 800
    assert renderer.image_height == 600
    assert renderer.tile_size == 16
    assert renderer.grid_width == 50  # ceil(800/16) = 50
    assert renderer.grid_height == 38  # ceil(600/16) = 38


def test_compute_tile_grid():
    """Test tile grid computation."""
    # Exact multiple
    renderer1 = TileBasedRenderer(640, 480, tile_size=16)
    assert renderer1.grid_width == 40  # 640/16 = 40
    assert renderer1.grid_height == 30  # 480/16 = 30
    
    # Not exact multiple
    renderer2 = TileBasedRenderer(800, 600, tile_size=16)
    assert renderer2.grid_width == 50  # ceil(800/16) = 50
    assert renderer2.grid_height == 38  # ceil(600/16) = 38


def test_sort_gaussians_by_depth():
    """Test depth sorting."""
    renderer = TileBasedRenderer(800, 600)
    
    # Create test data
    gaussian_indices = [0, 1, 2, 3]
    depths = np.array([5.0, 10.0, 2.0, 8.0])
    
    # Sort (should be back to front: largest depth first)
    sorted_indices = renderer.sort_gaussians_by_depth(gaussian_indices, depths)
    
    # Verify sorting
    sorted_depths = [depths[i] for i in sorted_indices]
    assert sorted_depths == [10.0, 8.0, 5.0, 2.0]  # Descending order
    assert sorted_indices == [1, 3, 0, 2]


def test_alpha_blend_single_layer():
    """Test alpha blending with a single layer."""
    renderer = TileBasedRenderer(800, 600)
    
    # Single red layer with 50% opacity
    colors = np.array([[1.0, 0.0, 0.0]])
    alphas = np.array([0.5])
    weights = np.array([1.0])
    
    result = renderer.alpha_blend(colors, alphas, weights)
    
    # Should be red with 50% intensity
    expected = np.array([0.5, 0.0, 0.0])
    np.testing.assert_array_almost_equal(result, expected)


def test_alpha_blend_multiple_layers():
    """Test alpha blending with multiple layers."""
    renderer = TileBasedRenderer(800, 600)
    
    # Two layers: red (back) and blue (front), both 50% opacity
    colors = np.array([[1.0, 0.0, 0.0],  # Red (back)
                      [0.0, 0.0, 1.0]])  # Blue (front)
    alphas = np.array([0.5, 0.5])
    weights = np.array([1.0, 1.0])
    
    result = renderer.alpha_blend(colors, alphas, weights)
    
    # Back layer contributes: [1, 0, 0] * 0.5 = [0.5, 0, 0]
    # Front layer contributes: [0, 0, 1] * 0.5 * 0.5 = [0, 0, 0.25]
    # Total: [0.5, 0, 0.25]
    expected = np.array([0.5, 0.0, 0.25])
    np.testing.assert_array_almost_equal(result, expected)


def test_alpha_blend_empty():
    """Test alpha blending with no layers."""
    renderer = TileBasedRenderer(800, 600)
    
    colors = np.array([]).reshape(0, 3)
    alphas = np.array([])
    weights = np.array([])
    
    result = renderer.alpha_blend(colors, alphas, weights)
    
    # Should return black
    expected = np.array([0.0, 0.0, 0.0])
    np.testing.assert_array_almost_equal(result, expected)


def test_render_simple_scene():
    """Test rendering a simple scene with a few Gaussians."""
    # Create a simple scene
    gaussians = [
        Gaussian3D(position=[0, 0, -5], scale=[1, 1, 1], color=[1, 0, 0], opacity=0.8),
        Gaussian3D(position=[2, 0, -5], scale=[1, 1, 1], color=[0, 1, 0], opacity=0.8),
        Gaussian3D(position=[-2, 0, -5], scale=[1, 1, 1], color=[0, 0, 1], opacity=0.8),
    ]
    
    # Create camera
    camera = Camera(position=[0, 0, 5], target=[0, 0, 0], fov=60)
    
    # Create renderer (small image for speed)
    renderer = TileBasedRenderer(64, 64, tile_size=16)
    
    # Render
    image = renderer.render(gaussians, camera)
    
    # Verify output shape
    assert image.shape == (64, 64, 3)
    
    # Verify output range
    assert np.all(image >= 0.0)
    assert np.all(image <= 1.0)
    
    # Verify not all black (should have some color)
    assert np.sum(image) > 0


def test_render_with_culling_disabled():
    """Test rendering with culling disabled."""
    gaussians = [
        Gaussian3D(position=[0, 0, -5], scale=[1, 1, 1], color=[1, 0, 0], opacity=0.8),
    ]
    
    camera = Camera(position=[0, 0, 5], target=[0, 0, 0], fov=60)
    renderer = TileBasedRenderer(64, 64, tile_size=16)
    
    # Render without culling
    image = renderer.render(gaussians, camera, enable_culling=False)
    
    assert image.shape == (64, 64, 3)
    assert np.all(image >= 0.0)
    assert np.all(image <= 1.0)


if __name__ == "__main__":
    # Run tests
    test_tile_renderer_initialization()
    print("✓ Initialization test passed")
    
    test_compute_tile_grid()
    print("✓ Tile grid computation test passed")
    
    test_sort_gaussians_by_depth()
    print("✓ Depth sorting test passed")
    
    test_alpha_blend_single_layer()
    print("✓ Alpha blend single layer test passed")
    
    test_alpha_blend_multiple_layers()
    print("✓ Alpha blend multiple layers test passed")
    
    test_alpha_blend_empty()
    print("✓ Alpha blend empty test passed")
    
    test_render_simple_scene()
    print("✓ Simple scene rendering test passed")
    
    test_render_with_culling_disabled()
    print("✓ Rendering with culling disabled test passed")
    
    print("\nAll tests passed!")
