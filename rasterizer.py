"""
Rasterizer Module

This module implements the core Gaussian splatting rasterization algorithm.
It handles:
- 3D to 2D projection of Gaussian primitives
- Covariance matrix projection
- EWA (Elliptical Weighted Average) splatting
- 2D Gaussian evaluation

Mathematical Background:
- 3D Gaussian: G(x) = exp(-0.5 * (x-μ)^T Σ^(-1) (x-μ))
- Covariance: Σ = R S S^T R^T (rotation and scale)
- Projection: Σ' = J W Σ W^T J^T (Jacobian and view transform)

References:
- 3D Gaussian Splatting for Real-Time Radiance Field Rendering
- EWA Splatting (Zwicker et al.)
"""

import numpy as np
from typing import Dict, Tuple, Optional
from camera import Camera
from gaussian_model import Gaussian3D


class GaussianRasterizer:
    """
    Rasterizer for 3D Gaussian primitives.
    
    Implements the core splatting algorithm including projection,
    covariance transformation, and 2D Gaussian evaluation.
    """
    
    def __init__(self, camera: Camera, image_width: int, image_height: int):
        """
        Initialize the rasterizer.
        
        Args:
            camera: Camera object defining the view
            image_width: Output image width in pixels
            image_height: Output image height in pixels
        """
        # TODO: Implement in task 6.1
        raise NotImplementedError("To be implemented in task 6.1")
    
    def project_gaussian_to_2d(self, gaussian: Gaussian3D) -> Dict:
        """
        Project a 3D Gaussian to the 2D image plane.
        
        Steps:
        1. Transform Gaussian center to view space
        2. Compute 3D covariance matrix: Σ = R S S^T R^T
        3. Compute Jacobian matrix J of the projection
        4. Project covariance: Σ' = J W Σ W^T J^T
        5. Extract 2x2 covariance matrix
        6. Add regularization: Σ_2d = Σ_2d + 0.3 * I
        
        Args:
            gaussian: 3D Gaussian primitive
            
        Returns:
            Dictionary containing:
            - 'center_2d': (2,) 2D center position (pixel coordinates)
            - 'cov_2d': (2, 2) 2D covariance matrix
            - 'cov_2d_inv': (2, 2) inverse covariance (conic matrix)
            - 'depth': float depth value
            - 'valid': bool whether Gaussian is in view
        """
        # TODO: Implement in task 6.2
        raise NotImplementedError("To be implemented in task 6.2")
    
    def compute_eigenvalues(self, cov_2d: np.ndarray) -> Tuple[float, float]:
        """
        Compute eigenvalues of 2D covariance matrix.
        
        For matrix [[a, b], [b, c]]:
        λ1 = 0.5 * (a + c + sqrt((a-c)^2 + 4b^2))
        λ2 = 0.5 * (a + c - sqrt((a-c)^2 + 4b^2))
        
        Args:
            cov_2d: (2, 2) symmetric covariance matrix
            
        Returns:
            (λ1, λ2) eigenvalues where λ1 >= λ2
        """
        # TODO: Implement in task 6.3
        raise NotImplementedError("To be implemented in task 6.3")
    
    def compute_influence_radius(self, eigenvalue_max: float) -> float:
        """
        Compute the influence radius of a Gaussian.
        
        Formula: r = 3 * sqrt(eigenvalue_max)
        
        This corresponds to 3σ range, containing 99.7% of the Gaussian distribution.
        
        Args:
            eigenvalue_max: Maximum eigenvalue of 2D covariance
            
        Returns:
            Influence radius in pixels
        """
        # TODO: Implement in task 6.4
        raise NotImplementedError("To be implemented in task 6.4")
    
    def evaluate_gaussian_2d(
        self,
        pixel_pos: np.ndarray,
        gaussian_center: np.ndarray,
        cov_2d_inv: np.ndarray
    ) -> float:
        """
        Evaluate 2D Gaussian function at a pixel position.
        
        Formula: G(x) = exp(-0.5 * (x - μ)^T Σ^(-1) (x - μ))
        
        This computes the Mahalanobis distance and evaluates the Gaussian.
        
        Args:
            pixel_pos: (2,) pixel position [x, y]
            gaussian_center: (2,) Gaussian center [μx, μy]
            cov_2d_inv: (2, 2) inverse covariance matrix (conic)
            
        Returns:
            Gaussian weight in range [0, 1]
        """
        # TODO: Implement in task 6.5
        raise NotImplementedError("To be implemented in task 6.5")
    
    def frustum_cull(self, gaussians: list) -> list:
        """
        Perform view frustum culling on Gaussians.
        
        Removes Gaussians that are:
        - Behind the camera (depth < near plane)
        - Outside the view frustum
        - Below opacity threshold
        
        Args:
            gaussians: List of Gaussian3D objects
            
        Returns:
            List of Gaussians that passed culling
        """
        # TODO: Implement in task 7.1
        raise NotImplementedError("To be implemented in task 7.1")
