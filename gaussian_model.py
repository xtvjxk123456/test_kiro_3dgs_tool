"""
3D Gaussian Model Module

This module defines the Gaussian3D class which represents a single 3D Gaussian
with position, scale, rotation, color, and opacity attributes.
"""

import numpy as np


class Gaussian3D:
    """
    Represents a single 3D Gaussian for splatting visualization.
    
    Attributes:
        position (np.ndarray): 3D position (mean μ), shape (3,)
        scale (np.ndarray): Scale factors (sx, sy, sz), shape (3,)
        rotation (np.ndarray): Rotation quaternion (qr, qi, qj, qk), shape (4,)
        color (np.ndarray): RGB color, shape (3,), range [0, 1]
        opacity (float): Opacity α, range [0, 1]
    """
    
    def __init__(self, position, scale, rotation, color, opacity):
        """
        Initialize a 3D Gaussian.
        
        Args:
            position: 3D position array [x, y, z]
            scale: Scale factors [sx, sy, sz]
            rotation: Rotation quaternion [qr, qi, qj, qk]
            color: RGB color [r, g, b] in range [0, 1]
            opacity: Opacity value in range [0, 1]
        """
        self.position = np.array(position, dtype=np.float64)
        self.scale = np.array(scale, dtype=np.float64)
        self.rotation = np.array(rotation, dtype=np.float64)
        self.color = np.array(color, dtype=np.float64)
        self.opacity = float(opacity)
    
    def compute_covariance_matrix(self):
        """
        Compute the covariance matrix from scale and rotation.
        
        Returns:
            np.ndarray: Covariance matrix Σ, shape (3, 3)
        """
        pass
    
    def evaluate(self, point):
        """
        Evaluate the Gaussian function at a given point.
        
        Args:
            point: 3D point [x, y, z]
            
        Returns:
            float: Gaussian value at the point
        """
        pass
    
    def project_to_2d(self, camera):
        """
        Project the 3D Gaussian to 2D image plane.
        
        Args:
            camera: Camera object
            
        Returns:
            Projected 2D Gaussian parameters
        """
        pass
