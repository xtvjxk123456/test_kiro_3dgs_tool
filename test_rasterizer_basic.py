"""
Basic tests for the Rasterizer module.

These tests verify the core functionality of the GaussianRasterizer class,
including initialization, projection, eigenvalue computation, influence radius,
and 2D Gaussian evaluation.
"""

import numpy as np
import pytest
from rasterizer import GaussianRasterizer
from camera import Camera
from gaussian_model import Gaussian3D


class TestGaussianRasterizerInit:
    """Test GaussianRasterizer initialization."""
    
    def test_init_basic(self):
        """Test basic initialization with valid parameters."""
        camera = Camera(position=[0, 0, 5], target=[0, 0, 0], fov=60)
        rasterizer = GaussianRasterizer(camera, 800, 600)
        
        assert rasterizer.camera == camera
        assert rasterizer.image_width == 800
        assert rasterizer.image_height == 600
        assert rasterizer.focal_x > 0
        assert rasterizer.focal_y > 0
    
    def test_init_invalid_camera(self):
        """Test initialization with invalid camera type."""
        with pytest.raises(TypeError):
            GaussianRasterizer("not a camera", 800, 600)
    
    def test_init_invalid_dimensions(self):
        """Test initialization with invalid image dimensions."""
        camera = Camera()
        
        # Zero dimensions
        with pytest.raises(ValueError):
            GaussianRasterizer(camera, 0, 600)
        
        # Negative dimensions
        with pytest.raises(ValueError):
            GaussianRasterizer(camera, 800, -600)


class TestProjectGaussianTo2D:
    """Test 3D to 2D Gaussian projection."""
    
    def test_project_gaussian_in_front(self):
        """Test projecting a Gaussian in front of the camera."""
        camera = Camera(position=[0, 0, 5], target=[0, 0, 0], fov=60)
        rasterizer = GaussianRasterizer(camera, 800, 600)
        
        # Create a Gaussian in front of the camera
        gaussian = Gaussian3D(
            position=[0, 0, 0],
            scale=[1, 1, 1],
            color=[1, 0, 0],
            opacity=0.8
        )
        
        result = rasterizer.project_gaussian_to_2d(gaussian)
        
        # Check that projection is valid
        assert result['valid'] == True
        assert result['depth'] > 0
        
        # Check that center is projected to image center (approximately)
        center_2d = result['center_2d']
        assert abs(center_2d[0] - 400) < 50  # Near horizontal center
        assert abs(center_2d[1] - 300) < 50  # Near vertical center
        
        # Check covariance matrices
        assert result['cov_2d'].shape == (2, 2)
        assert result['cov_2d_inv'].shape == (2, 2)
        
        # Check color and opacity
        assert result['color'].shape == (3,)
        assert 0 <= result['opacity'] <= 1
    
    def test_project_gaussian_behind_camera(self):
        """Test projecting a Gaussian behind the camera."""
        camera = Camera(position=[0, 0, 5], target=[0, 0, 0], fov=60)
        rasterizer = GaussianRasterizer(camera, 800, 600)
        
        # Create a Gaussian behind the camera
        gaussian = Gaussian3D(
            position=[0, 0, 10],  # Behind camera at z=5
            scale=[1, 1, 1]
        )
        
        result = rasterizer.project_gaussian_to_2d(gaussian)
        
        # Should be marked as invalid
        assert result['valid'] == False


class TestComputeEigenvalues:
    """Test eigenvalue computation for 2x2 matrices."""
    
    def test_eigenvalues_diagonal_matrix(self):
        """Test eigenvalues of a diagonal matrix."""
        camera = Camera()
        rasterizer = GaussianRasterizer(camera, 800, 600)
        
        # Diagonal matrix: eigenvalues are the diagonal elements
        cov_2d = np.array([[4.0, 0.0], [0.0, 1.0]])
        lambda1, lambda2 = rasterizer.compute_eigenvalues(cov_2d)
        
        assert lambda1 == pytest.approx(4.0, abs=1e-6)
        assert lambda2 == pytest.approx(1.0, abs=1e-6)
        assert lambda1 >= lambda2
    
    def test_eigenvalues_identity_matrix(self):
        """Test eigenvalues of identity matrix."""
        camera = Camera()
        rasterizer = GaussianRasterizer(camera, 800, 600)
        
        cov_2d = np.eye(2)
        lambda1, lambda2 = rasterizer.compute_eigenvalues(cov_2d)
        
        assert lambda1 == pytest.approx(1.0, abs=1e-6)
        assert lambda2 == pytest.approx(1.0, abs=1e-6)
    
    def test_eigenvalues_symmetric_matrix(self):
        """Test eigenvalues of a general symmetric matrix."""
        camera = Camera()
        rasterizer = GaussianRasterizer(camera, 800, 600)
        
        cov_2d = np.array([[2.0, 0.5], [0.5, 1.0]])
        lambda1, lambda2 = rasterizer.compute_eigenvalues(cov_2d)
        
        # Check ordering
        assert lambda1 >= lambda2
        
        # Check trace property: λ1 + λ2 = trace(M)
        assert lambda1 + lambda2 == pytest.approx(3.0, abs=1e-6)
        
        # Check determinant property: λ1 * λ2 = det(M)
        det = 2.0 * 1.0 - 0.5 * 0.5
        assert lambda1 * lambda2 == pytest.approx(det, abs=1e-6)
    
    def test_eigenvalues_invalid_shape(self):
        """Test eigenvalues with invalid matrix shape."""
        camera = Camera()
        rasterizer = GaussianRasterizer(camera, 800, 600)
        
        # 3x3 matrix should raise error
        cov_3d = np.eye(3)
        with pytest.raises(ValueError):
            rasterizer.compute_eigenvalues(cov_3d)


class TestComputeInfluenceRadius:
    """Test influence radius computation."""
    
    def test_influence_radius_basic(self):
        """Test influence radius with positive eigenvalue."""
        camera = Camera()
        rasterizer = GaussianRasterizer(camera, 800, 600)
        
        # For eigenvalue = 4.0, radius should be 3 * sqrt(4) = 6.0
        radius = rasterizer.compute_influence_radius(4.0)
        assert radius == pytest.approx(6.0, abs=1e-6)
    
    def test_influence_radius_unit_variance(self):
        """Test influence radius with unit variance."""
        camera = Camera()
        rasterizer = GaussianRasterizer(camera, 800, 600)
        
        # For eigenvalue = 1.0, radius should be 3 * sqrt(1) = 3.0
        radius = rasterizer.compute_influence_radius(1.0)
        assert radius == pytest.approx(3.0, abs=1e-6)
    
    def test_influence_radius_zero_eigenvalue(self):
        """Test influence radius with zero eigenvalue."""
        camera = Camera()
        rasterizer = GaussianRasterizer(camera, 800, 600)
        
        # Zero eigenvalue should give zero radius
        radius = rasterizer.compute_influence_radius(0.0)
        assert radius == 0.0
    
    def test_influence_radius_negative_eigenvalue(self):
        """Test influence radius with negative eigenvalue."""
        camera = Camera()
        rasterizer = GaussianRasterizer(camera, 800, 600)
        
        # Negative eigenvalue should give zero radius
        radius = rasterizer.compute_influence_radius(-1.0)
        assert radius == 0.0


class TestEvaluateGaussian2D:
    """Test 2D Gaussian evaluation."""
    
    def test_evaluate_at_center(self):
        """Test Gaussian evaluation at its center."""
        camera = Camera()
        rasterizer = GaussianRasterizer(camera, 800, 600)
        
        center = np.array([100.0, 100.0])
        cov_inv = np.eye(2)  # Unit covariance inverse
        
        # At center, Mahalanobis distance is 0, so weight should be 1.0
        weight = rasterizer.evaluate_gaussian_2d(center, center, cov_inv)
        assert weight == pytest.approx(1.0, abs=1e-6)
    
    def test_evaluate_away_from_center(self):
        """Test Gaussian evaluation away from center."""
        camera = Camera()
        rasterizer = GaussianRasterizer(camera, 800, 600)
        
        center = np.array([100.0, 100.0])
        cov_inv = np.eye(2)  # Unit covariance inverse
        
        # At distance 1 (1σ), weight should be exp(-0.5) ≈ 0.606
        pixel = np.array([101.0, 100.0])
        weight = rasterizer.evaluate_gaussian_2d(pixel, center, cov_inv)
        assert weight == pytest.approx(np.exp(-0.5), abs=1e-6)
    
    def test_evaluate_far_from_center(self):
        """Test Gaussian evaluation far from center."""
        camera = Camera()
        rasterizer = GaussianRasterizer(camera, 800, 600)
        
        center = np.array([100.0, 100.0])
        cov_inv = np.eye(2)
        
        # At distance 3 (3σ), weight should be exp(-4.5) ≈ 0.011
        pixel = np.array([103.0, 100.0])
        weight = rasterizer.evaluate_gaussian_2d(pixel, center, cov_inv)
        assert weight == pytest.approx(np.exp(-4.5), abs=1e-6)
    
    def test_evaluate_output_range(self):
        """Test that Gaussian evaluation output is in [0, 1]."""
        camera = Camera()
        rasterizer = GaussianRasterizer(camera, 800, 600)
        
        center = np.array([100.0, 100.0])
        cov_inv = np.array([[2.0, 0.5], [0.5, 1.0]])
        
        # Test multiple pixel positions
        for dx in range(-10, 11):
            for dy in range(-10, 11):
                pixel = center + np.array([dx, dy])
                weight = rasterizer.evaluate_gaussian_2d(pixel, center, cov_inv)
                assert 0.0 <= weight <= 1.0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
