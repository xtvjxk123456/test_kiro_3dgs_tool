"""
Pytest configuration and shared fixtures for 3D Gaussian Splatting tests.

This file provides:
- Common test fixtures
- Hypothesis strategies for property-based testing
- Test utilities and helpers
"""

import pytest
import numpy as np
from hypothesis import strategies as st
from hypothesis import settings
from hypothesis.extra import numpy as npst

# Import project modules
from camera import Camera
from gaussian_model import Gaussian3D


# ============================================================================
# Hypothesis Settings
# ============================================================================

# Register custom Hypothesis profile for property-based tests
settings.register_profile("default", max_examples=100, deadline=None)
settings.register_profile("ci", max_examples=200, deadline=None)
settings.register_profile("dev", max_examples=20, deadline=None)

# Load the default profile
settings.load_profile("default")


# ============================================================================
# Hypothesis Strategies
# ============================================================================

@st.composite
def position_strategy(draw):
    """Generate random 3D positions."""
    return draw(npst.arrays(
        np.float64,
        shape=(3,),
        elements=st.floats(-100, 100, allow_nan=False, allow_infinity=False)
    ))


@st.composite
def scale_strategy(draw):
    """Generate random positive scales."""
    return draw(npst.arrays(
        np.float64,
        shape=(3,),
        elements=st.floats(0.01, 10.0, allow_nan=False, allow_infinity=False)
    ))


@st.composite
def quaternion_strategy(draw):
    """Generate random normalized quaternions."""
    q = draw(npst.arrays(
        np.float64,
        shape=(4,),
        elements=st.floats(-1, 1, allow_nan=False, allow_infinity=False)
    ))
    norm = np.linalg.norm(q)
    if norm < 1e-6:
        return np.array([1.0, 0.0, 0.0, 0.0])
    return q / norm


@st.composite
def color_strategy(draw):
    """Generate random RGB colors."""
    return draw(npst.arrays(
        np.float64,
        shape=(3,),
        elements=st.floats(0.0, 1.0, allow_nan=False, allow_infinity=False)
    ))


@st.composite
def opacity_strategy(draw):
    """Generate random opacity values."""
    return draw(st.floats(0.0, 1.0, allow_nan=False, allow_infinity=False))


@st.composite
def gaussian_strategy(draw):
    """Generate random Gaussian3D objects."""
    return Gaussian3D(
        position=draw(position_strategy()),
        scale=draw(scale_strategy()),
        rotation=draw(quaternion_strategy()),
        color=draw(color_strategy()),
        opacity=draw(opacity_strategy())
    )


@st.composite
def camera_strategy(draw):
    """Generate random Camera objects."""
    position = draw(position_strategy())
    target = draw(position_strategy())
    
    # Ensure position != target
    while np.allclose(position, target, atol=1e-3):
        target = draw(position_strategy())
    
    return Camera(
        position=position,
        target=target,
        up=np.array([0.0, 1.0, 0.0]),
        fov=draw(st.floats(10.0, 170.0)),
        aspect_ratio=draw(st.floats(0.5, 2.0))
    )


# ============================================================================
# Common Fixtures
# ============================================================================

@pytest.fixture
def simple_gaussian():
    """Create a simple Gaussian at origin with unit scale."""
    return Gaussian3D(
        position=np.array([0.0, 0.0, 0.0]),
        scale=np.array([1.0, 1.0, 1.0]),
        rotation=np.array([1.0, 0.0, 0.0, 0.0]),  # Identity quaternion
        color=np.array([1.0, 0.0, 0.0]),  # Red
        opacity=1.0
    )


@pytest.fixture
def simple_camera():
    """Create a simple camera looking at origin."""
    return Camera(
        position=np.array([0.0, 0.0, 5.0]),
        target=np.array([0.0, 0.0, 0.0]),
        up=np.array([0.0, 1.0, 0.0]),
        fov=60.0,
        aspect_ratio=4.0/3.0
    )


@pytest.fixture
def image_dimensions():
    """Standard image dimensions for testing."""
    return {"width": 800, "height": 600}


# ============================================================================
# Test Utilities
# ============================================================================

def assert_valid_covariance_matrix(cov: np.ndarray, dim: int = 3):
    """
    Assert that a matrix is a valid covariance matrix.
    
    A valid covariance matrix must be:
    - Square
    - Symmetric
    - Positive semi-definite (all eigenvalues >= 0)
    """
    assert cov.shape == (dim, dim), f"Expected {dim}x{dim} matrix, got {cov.shape}"
    assert np.allclose(cov, cov.T), "Covariance matrix must be symmetric"
    
    eigenvalues = np.linalg.eigvalsh(cov)
    assert np.all(eigenvalues >= -1e-6), f"Covariance matrix must be positive semi-definite, got eigenvalues: {eigenvalues}"


def assert_valid_rgb_color(color: np.ndarray):
    """Assert that a color is valid RGB in [0, 1] range."""
    assert color.shape == (3,), f"Expected RGB color (3,), got {color.shape}"
    assert np.all(color >= 0.0) and np.all(color <= 1.0), f"Color values must be in [0, 1], got {color}"


def assert_valid_image(image: np.ndarray, height: int, width: int):
    """Assert that an image array is valid."""
    assert image.shape == (height, width, 3), f"Expected image shape ({height}, {width}, 3), got {image.shape}"
    assert np.all(image >= 0.0) and np.all(image <= 1.0), "Image values must be in [0, 1]"
    assert not np.any(np.isnan(image)), "Image contains NaN values"
    assert not np.any(np.isinf(image)), "Image contains Inf values"
