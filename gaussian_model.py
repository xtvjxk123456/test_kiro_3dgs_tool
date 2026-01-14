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
    
    def __init__(self, position=None, scale=None, rotation=None, color=None, opacity=1.0):
        """
        Initialize a 3D Gaussian.
        
        Args:
            position: 3D position array [x, y, z], defaults to [0, 0, 0]
            scale: Scale factors [sx, sy, sz], defaults to [1, 1, 1]
            rotation: Rotation quaternion [qr, qi, qj, qk], defaults to [1, 0, 0, 0] (identity)
            color: RGB color [r, g, b] in range [0, 1], defaults to [1, 1, 1] (white)
            opacity: Opacity value in range [0, 1], defaults to 1.0
            
        Raises:
            ValueError: If parameters have invalid shapes or values
            TypeError: If parameters cannot be converted to arrays
        """
        # Handle default values
        if position is None:
            position = [0.0, 0.0, 0.0]
        if scale is None:
            scale = [1.0, 1.0, 1.0]
        if rotation is None:
            rotation = [1.0, 0.0, 0.0, 0.0]  # Identity quaternion
        if color is None:
            color = [1.0, 1.0, 1.0]  # White
        
        # Convert to numpy arrays with type checking
        try:
            self.position = np.array(position, dtype=np.float64)
            self.scale = np.array(scale, dtype=np.float64)
            self.rotation = np.array(rotation, dtype=np.float64)
            self.color = np.array(color, dtype=np.float64)
            self.opacity = float(opacity)
        except (ValueError, TypeError) as e:
            raise TypeError(f"Failed to convert parameters to numeric types: {e}")
        
        # Validate shapes
        if self.position.shape != (3,):
            raise ValueError(f"Position must have shape (3,), got {self.position.shape}")
        if self.scale.shape != (3,):
            raise ValueError(f"Scale must have shape (3,), got {self.scale.shape}")
        if self.rotation.shape != (4,):
            raise ValueError(f"Rotation must have shape (4,), got {self.rotation.shape}")
        if self.color.shape != (3,):
            raise ValueError(f"Color must have shape (3,), got {self.color.shape}")
        
        # Validate value ranges
        if np.any(self.scale <= 0):
            raise ValueError(f"Scale values must be positive, got {self.scale}")
        
        # Clip color to [0, 1] range
        self.color = np.clip(self.color, 0.0, 1.0)
        
        # Clip opacity to [0, 1] range
        self.opacity = np.clip(self.opacity, 0.0, 1.0)
        
        # Normalize rotation quaternion
        rotation_norm = np.linalg.norm(self.rotation)
        if rotation_norm < 1e-10:
            raise ValueError("Rotation quaternion cannot be zero")
        self.rotation = self.rotation / rotation_norm
    
    def compute_covariance_matrix(self):
        """
        Compute the covariance matrix from scale and rotation.
        
        The covariance matrix is computed as: Σ = R S Sᵀ Rᵀ
        where R is the rotation matrix from quaternion and S is the scale matrix.
        
        Returns:
            np.ndarray: Covariance matrix Σ, shape (3, 3)
        """
        # Build rotation matrix from quaternion
        # Quaternion: [qr, qi, qj, qk] where qr is the real part
        qr, qi, qj, qk = self.rotation
        
        # Rotation matrix from quaternion (using standard formula)
        R = np.array([
            [1 - 2*(qj**2 + qk**2), 2*(qi*qj - qk*qr), 2*(qi*qk + qj*qr)],
            [2*(qi*qj + qk*qr), 1 - 2*(qi**2 + qk**2), 2*(qj*qk - qi*qr)],
            [2*(qi*qk - qj*qr), 2*(qj*qk + qi*qr), 1 - 2*(qi**2 + qj**2)]
        ], dtype=np.float64)
        
        # Build scale matrix (diagonal)
        S = np.diag(self.scale)
        
        # Compute covariance: Σ = R S Sᵀ Rᵀ
        # Since S is diagonal, Sᵀ = S, so: Σ = R S S Rᵀ = R S² Rᵀ
        S_squared = S @ S
        covariance = R @ S_squared @ R.T
        
        return covariance
    
    def evaluate(self, point):
        """
        Evaluate the Gaussian function at a given point.
        
        Applies the formula: G(x) = exp(-0.5 * (x - μ)ᵀ Σ⁻¹ (x - μ))
        
        Args:
            point: 3D point [x, y, z]
            
        Returns:
            float: Gaussian value at the point, clipped to [0, 1]
        """
        # Convert point to numpy array
        point = np.array(point, dtype=np.float64)
        
        if point.shape != (3,):
            raise ValueError(f"Point must have shape (3,), got {point.shape}")
        
        # Compute covariance matrix
        covariance = self.compute_covariance_matrix()
        
        # Add regularization to handle singular matrices
        # Add small value to diagonal to ensure invertibility
        regularization = 1e-6
        covariance_reg = covariance + regularization * np.eye(3)
        
        # Compute difference from mean
        diff = point - self.position
        
        # Compute inverse of covariance matrix
        try:
            cov_inv = np.linalg.inv(covariance_reg)
        except np.linalg.LinAlgError:
            # If still singular, return 0
            return 0.0
        
        # Compute Mahalanobis distance: (x - μ)ᵀ Σ⁻¹ (x - μ)
        mahalanobis = diff.T @ cov_inv @ diff
        
        # Clip the exponent to prevent overflow
        # exp(-x) for large x approaches 0, so we clip at a reasonable threshold
        exponent = -0.5 * mahalanobis
        exponent = np.clip(exponent, -50, 50)  # Prevent numerical overflow
        
        # Compute Gaussian value
        value = np.exp(exponent)
        
        # Clip output to [0, 1] range
        value = np.clip(value, 0.0, 1.0)
        
        return float(value)
    
    def project_to_2d(self, camera):
        """
        Project the 3D Gaussian to 2D image plane.
        
        Args:
            camera: Camera object
            
        Returns:
            Projected 2D Gaussian parameters
        """
        pass
