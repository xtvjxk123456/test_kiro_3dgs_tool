"""
Basic tests for the Renderer class to verify implementation.
"""

import numpy as np
from renderer import Renderer
from gaussian_model import Gaussian3D
from point_cloud import GaussianPointCloud
from camera import Camera


def test_sort_by_depth():
    """Test depth sorting functionality."""
    renderer = Renderer()
    camera = Camera(position=[0, 0, 5], target=[0, 0, 0])
    
    # Create Gaussians at different depths
    g1 = Gaussian3D(position=[0, 0, 0])   # Closest to camera
    g2 = Gaussian3D(position=[0, 0, -2])  # Middle
    g3 = Gaussian3D(position=[0, 0, -5])  # Farthest from camera
    
    gaussians = [g1, g2, g3]
    
    # Sort by depth (back to front)
    sorted_gaussians = renderer.sort_by_depth(gaussians, camera)
    
    # Verify order: g3 (farthest) should be first, g1 (closest) should be last
    assert sorted_gaussians[0] is g3, "Farthest Gaussian should be first"
    assert sorted_gaussians[1] is g2, "Middle Gaussian should be second"
    assert sorted_gaussians[2] is g1, "Closest Gaussian should be last"
    
    print("✓ test_sort_by_depth passed")


def test_compute_gaussian_weights():
    """Test Gaussian weight computation."""
    renderer = Renderer()
    
    # Create a Gaussian at origin
    g = Gaussian3D(position=[0, 0, 0], scale=[1, 1, 1])
    
    # Test weight at Gaussian center (should be close to 1)
    weights = renderer.compute_gaussian_weights([g], np.array([0, 0, 0]))
    assert weights.shape == (1,), f"Expected shape (1,), got {weights.shape}"
    assert weights[0] > 0.99, f"Weight at center should be ~1, got {weights[0]}"
    
    # Test weight far from Gaussian (should be close to 0)
    weights = renderer.compute_gaussian_weights([g], np.array([10, 10, 10]))
    assert weights[0] < 0.01, f"Weight far from center should be ~0, got {weights[0]}"
    
    print("✓ test_compute_gaussian_weights passed")


def test_alpha_blend():
    """Test alpha blending functionality."""
    renderer = Renderer()
    
    # Test single color
    colors = np.array([[1.0, 0.0, 0.0]])  # Red
    alphas = np.array([1.0])
    result = renderer.alpha_blend(colors, alphas)
    assert np.allclose(result, [1.0, 0.0, 0.0]), f"Single opaque color should be unchanged, got {result}"
    
    # Test two colors with full opacity
    colors = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])  # Red, then Green
    alphas = np.array([1.0, 1.0])
    result = renderer.alpha_blend(colors, alphas)
    # First color is fully opaque, so second shouldn't contribute
    assert np.allclose(result, [1.0, 0.0, 0.0]), f"First opaque color should block second, got {result}"
    
    # Test two colors with partial opacity
    colors = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])  # Red, then Green
    alphas = np.array([0.5, 0.5])
    result = renderer.alpha_blend(colors, alphas)
    # Should be a blend of red and green
    assert result[0] > 0.4 and result[0] < 0.6, f"Red component should be ~0.5, got {result[0]}"
    assert result[1] > 0.2 and result[1] < 0.3, f"Green component should be ~0.25, got {result[1]}"
    
    print("✓ test_alpha_blend passed")


def test_render_empty_point_cloud():
    """Test rendering an empty point cloud."""
    renderer = Renderer()
    camera = Camera()
    point_cloud = GaussianPointCloud()
    
    # Render empty point cloud
    image = renderer.render(point_cloud, camera, resolution=(10, 10))
    
    # Should return black image
    assert image.shape == (10, 10, 3), f"Expected shape (10, 10, 3), got {image.shape}"
    assert np.allclose(image, 0.0), "Empty point cloud should render as black"
    
    print("✓ test_render_empty_point_cloud passed")


def test_render_single_gaussian():
    """Test rendering a single Gaussian."""
    renderer = Renderer()
    camera = Camera(position=[0, 0, 5], target=[0, 0, 0])
    
    # Create point cloud with single Gaussian at origin
    point_cloud = GaussianPointCloud()
    g = Gaussian3D(
        position=[0, 0, 0],
        scale=[0.5, 0.5, 0.5],
        color=[1.0, 0.0, 0.0],  # Red
        opacity=1.0
    )
    point_cloud.add_gaussian(g)
    
    # Render at low resolution for speed
    image = renderer.render(point_cloud, camera, resolution=(20, 20))
    
    # Check that image has correct shape
    assert image.shape == (20, 20, 3), f"Expected shape (20, 20, 3), got {image.shape}"
    
    # Check that center pixel has some red color (Gaussian is at center)
    center_pixel = image[10, 10]
    assert center_pixel[0] > 0.0, f"Center pixel should have red component, got {center_pixel}"
    
    # Check that image is not all black
    assert np.sum(image) > 0.0, "Image should not be all black"
    
    print("✓ test_render_single_gaussian passed")


if __name__ == "__main__":
    test_sort_by_depth()
    test_compute_gaussian_weights()
    test_alpha_blend()
    test_render_empty_point_cloud()
    test_render_single_gaussian()
    print("\n✅ All renderer tests passed!")
