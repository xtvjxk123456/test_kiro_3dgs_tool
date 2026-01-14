"""
Infrastructure tests to verify project setup.

These tests ensure that:
- All new modules can be imported
- Pytest configuration is working
- Hypothesis strategies are functional
- Test fixtures are available
"""

import pytest
import numpy as np
from hypothesis import given, settings, HealthCheck
from hypothesis import strategies as st
from hypothesis.extra import numpy as npst

# Import our custom strategies from conftest
from conftest import (
    position_strategy,
    scale_strategy,
    quaternion_strategy,
    color_strategy,
    opacity_strategy,
    gaussian_strategy,
    camera_strategy
)

# Test that all new modules can be imported
def test_import_spherical_harmonics():
    """Test that spherical_harmonics module can be imported."""
    import spherical_harmonics
    assert hasattr(spherical_harmonics, 'SphericalHarmonics')


def test_import_ply_loader():
    """Test that ply_loader module can be imported."""
    import ply_loader
    assert hasattr(ply_loader, 'PLYLoader')


def test_import_rasterizer():
    """Test that rasterizer module can be imported."""
    import rasterizer
    assert hasattr(rasterizer, 'GaussianRasterizer')


def test_import_tile_renderer():
    """Test that tile_renderer module can be imported."""
    import tile_renderer
    assert hasattr(tile_renderer, 'TileBasedRenderer')


# Test that fixtures work
def test_simple_gaussian_fixture(simple_gaussian):
    """Test that simple_gaussian fixture works."""
    assert simple_gaussian is not None
    assert simple_gaussian.position.shape == (3,)
    assert simple_gaussian.scale.shape == (3,)
    assert simple_gaussian.rotation.shape == (4,)
    assert simple_gaussian.color.shape == (3,)
    assert 0.0 <= simple_gaussian.opacity <= 1.0


def test_simple_camera_fixture(simple_camera):
    """Test that simple_camera fixture works."""
    assert simple_camera is not None
    assert simple_camera.position.shape == (3,)
    assert simple_camera.target.shape == (3,)
    assert simple_camera.up.shape == (3,)


def test_image_dimensions_fixture(image_dimensions):
    """Test that image_dimensions fixture works."""
    assert "width" in image_dimensions
    assert "height" in image_dimensions
    assert image_dimensions["width"] > 0
    assert image_dimensions["height"] > 0


# Test Hypothesis strategies
@pytest.mark.property
@given(position=position_strategy())
def test_position_strategy(position):
    """Test that position strategy generates valid positions."""
    assert position.shape == (3,)
    assert np.all(np.isfinite(position))


@pytest.mark.property
@given(scale=scale_strategy())
def test_scale_strategy(scale):
    """Test that scale strategy generates valid scales."""
    assert scale.shape == (3,)
    assert np.all(scale > 0)
    assert np.all(np.isfinite(scale))


@pytest.mark.property
@given(quat=quaternion_strategy())
def test_quaternion_strategy(quat):
    """Test that quaternion strategy generates normalized quaternions."""
    assert quat.shape == (4,)
    assert np.all(np.isfinite(quat))
    # Check normalization
    norm = np.linalg.norm(quat)
    assert np.isclose(norm, 1.0, atol=1e-6)


@pytest.mark.property
@given(color=color_strategy())
def test_color_strategy(color):
    """Test that color strategy generates valid colors."""
    assert color.shape == (3,)
    assert np.all(color >= 0.0)
    assert np.all(color <= 1.0)


@pytest.mark.property
@given(opacity=opacity_strategy())
def test_opacity_strategy(opacity):
    """Test that opacity strategy generates valid opacities."""
    assert 0.0 <= opacity <= 1.0


@pytest.mark.property
@given(gaussian=gaussian_strategy())
def test_gaussian_strategy(gaussian):
    """Test that gaussian strategy generates valid Gaussians."""
    assert gaussian.position.shape == (3,)
    assert gaussian.scale.shape == (3,)
    assert gaussian.rotation.shape == (4,)
    assert gaussian.color.shape == (3,)
    assert 0.0 <= gaussian.opacity <= 1.0
    
    # Check quaternion normalization
    norm = np.linalg.norm(gaussian.rotation)
    assert np.isclose(norm, 1.0, atol=1e-6)


@pytest.mark.property
@settings(suppress_health_check=[HealthCheck.large_base_example])
@given(camera=camera_strategy())
def test_camera_strategy(camera):
    """Test that camera strategy generates valid cameras."""
    assert camera.position.shape == (3,)
    assert camera.target.shape == (3,)
    assert camera.up.shape == (3,)
    assert 10.0 <= camera.fov <= 170.0
    assert 0.5 <= camera.aspect_ratio <= 2.0
    
    # Position and target should not be the same
    assert not np.allclose(camera.position, camera.target, atol=1e-3)


# Test utility functions
def test_assert_valid_covariance_matrix():
    """Test the covariance matrix validation utility."""
    from conftest import assert_valid_covariance_matrix
    
    # Valid covariance matrix
    cov = np.array([[1.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0],
                    [0.0, 0.0, 1.0]])
    assert_valid_covariance_matrix(cov)
    
    # Another valid covariance
    cov2 = np.array([[2.0, 0.5, 0.0],
                     [0.5, 1.0, 0.0],
                     [0.0, 0.0, 1.5]])
    assert_valid_covariance_matrix(cov2)


def test_assert_valid_rgb_color():
    """Test the RGB color validation utility."""
    from conftest import assert_valid_rgb_color
    
    # Valid colors
    assert_valid_rgb_color(np.array([0.0, 0.0, 0.0]))
    assert_valid_rgb_color(np.array([1.0, 1.0, 1.0]))
    assert_valid_rgb_color(np.array([0.5, 0.3, 0.8]))


def test_assert_valid_image():
    """Test the image validation utility."""
    from conftest import assert_valid_image
    
    # Valid image
    image = np.random.rand(600, 800, 3)
    assert_valid_image(image, 600, 800)
    
    # All zeros
    image_zeros = np.zeros((100, 100, 3))
    assert_valid_image(image_zeros, 100, 100)
    
    # All ones
    image_ones = np.ones((100, 100, 3))
    assert_valid_image(image_ones, 100, 100)
