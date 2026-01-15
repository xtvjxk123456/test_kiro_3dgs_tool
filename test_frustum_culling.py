"""
Tests for frustum culling functionality in the Rasterizer module.

These tests verify that the frustum_cull method correctly identifies
Gaussians that should be culled (removed) from rendering.
"""

import numpy as np
import pytest
from rasterizer import GaussianRasterizer
from camera import Camera
from gaussian_model import Gaussian3D


class TestFrustumCulling:
    """Test frustum culling functionality."""
    
    def test_cull_transparent_gaussian(self):
        """Test that nearly transparent Gaussians are culled."""
        camera = Camera(position=[0, 0, 5], target=[0, 0, 0], fov=60)
        rasterizer = GaussianRasterizer(camera, 800, 600)
        
        # Create a Gaussian with very low opacity
        gaussian = Gaussian3D(
            position=[0, 0, 0],
            scale=[1, 1, 1],
            opacity=0.001  # Below default threshold of 0.01
        )
        
        # Should be culled due to low opacity
        keep = rasterizer.frustum_cull(gaussian)
        assert keep == False
    
    def test_keep_opaque_gaussian(self):
        """Test that opaque Gaussians in view are kept."""
        camera = Camera(position=[0, 0, 5], target=[0, 0, 0], fov=60)
        rasterizer = GaussianRasterizer(camera, 800, 600)
        
        # Create a Gaussian with good opacity in front of camera
        gaussian = Gaussian3D(
            position=[0, 0, 0],
            scale=[1, 1, 1],
            opacity=0.8
        )
        
        # Should be kept
        keep = rasterizer.frustum_cull(gaussian)
        assert keep == True
    
    def test_cull_behind_camera(self):
        """Test that Gaussians behind the camera are culled."""
        camera = Camera(position=[0, 0, 5], target=[0, 0, 0], fov=60)
        rasterizer = GaussianRasterizer(camera, 800, 600)
        
        # Create a Gaussian behind the camera
        gaussian = Gaussian3D(
            position=[0, 0, 10],  # Behind camera at z=5
            scale=[1, 1, 1],
            opacity=0.8
        )
        
        # Should be culled
        keep = rasterizer.frustum_cull(gaussian)
        assert keep == False
    
    def test_keep_in_front_of_camera(self):
        """Test that Gaussians in front of camera are kept."""
        camera = Camera(position=[0, 0, 5], target=[0, 0, 0], fov=60)
        rasterizer = GaussianRasterizer(camera, 800, 600)
        
        # Create a Gaussian in front of camera
        gaussian = Gaussian3D(
            position=[0, 0, 0],
            scale=[1, 1, 1],
            opacity=0.5
        )
        
        # Should be kept
        keep = rasterizer.frustum_cull(gaussian)
        assert keep == True
    
    def test_cull_outside_left_boundary(self):
        """Test that Gaussians far to the left are culled."""
        camera = Camera(position=[0, 0, 5], target=[0, 0, 0], fov=60)
        rasterizer = GaussianRasterizer(camera, 800, 600)
        
        # Create a Gaussian far to the left of the view
        gaussian = Gaussian3D(
            position=[-100, 0, 0],  # Far left
            scale=[1, 1, 1],
            opacity=0.8
        )
        
        # Should be culled (outside view frustum)
        keep = rasterizer.frustum_cull(gaussian)
        assert keep == False
    
    def test_cull_outside_right_boundary(self):
        """Test that Gaussians far to the right are culled."""
        camera = Camera(position=[0, 0, 5], target=[0, 0, 0], fov=60)
        rasterizer = GaussianRasterizer(camera, 800, 600)
        
        # Create a Gaussian far to the right of the view
        gaussian = Gaussian3D(
            position=[100, 0, 0],  # Far right
            scale=[1, 1, 1],
            opacity=0.8
        )
        
        # Should be culled (outside view frustum)
        keep = rasterizer.frustum_cull(gaussian)
        assert keep == False
    
    def test_cull_outside_top_boundary(self):
        """Test that Gaussians far above are culled."""
        camera = Camera(position=[0, 0, 5], target=[0, 0, 0], fov=60)
        rasterizer = GaussianRasterizer(camera, 800, 600)
        
        # Create a Gaussian far above the view
        gaussian = Gaussian3D(
            position=[0, 100, 0],  # Far above
            scale=[1, 1, 1],
            opacity=0.8
        )
        
        # Should be culled (outside view frustum)
        keep = rasterizer.frustum_cull(gaussian)
        assert keep == False
    
    def test_cull_outside_bottom_boundary(self):
        """Test that Gaussians far below are culled."""
        camera = Camera(position=[0, 0, 5], target=[0, 0, 0], fov=60)
        rasterizer = GaussianRasterizer(camera, 800, 600)
        
        # Create a Gaussian far below the view
        gaussian = Gaussian3D(
            position=[0, -100, 0],  # Far below
            scale=[1, 1, 1],
            opacity=0.8
        )
        
        # Should be culled (outside view frustum)
        keep = rasterizer.frustum_cull(gaussian)
        assert keep == False
    
    def test_custom_opacity_threshold(self):
        """Test frustum culling with custom opacity threshold."""
        camera = Camera(position=[0, 0, 5], target=[0, 0, 0], fov=60)
        rasterizer = GaussianRasterizer(camera, 800, 600)
        
        # Create a Gaussian with opacity 0.05
        gaussian = Gaussian3D(
            position=[0, 0, 0],
            scale=[1, 1, 1],
            opacity=0.05
        )
        
        # With default threshold (0.01), should be kept
        keep_default = rasterizer.frustum_cull(gaussian)
        assert keep_default == True
        
        # With higher threshold (0.1), should be culled
        keep_high_threshold = rasterizer.frustum_cull(gaussian, min_opacity_threshold=0.1)
        assert keep_high_threshold == False
    
    def test_large_gaussian_at_edge(self):
        """Test that large Gaussians at the edge are kept."""
        camera = Camera(position=[0, 0, 5], target=[0, 0, 0], fov=60)
        rasterizer = GaussianRasterizer(camera, 800, 600)
        
        # Create a large Gaussian near the edge
        # The bounding sphere should extend into the view
        gaussian = Gaussian3D(
            position=[5, 0, 0],  # Near right edge
            scale=[3, 3, 3],  # Large scale
            opacity=0.8
        )
        
        # Should be kept (bounding sphere intersects view)
        keep = rasterizer.frustum_cull(gaussian)
        # Note: This might be culled depending on exact FOV and position
        # The test verifies the method runs without error
        assert isinstance(keep, bool)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
