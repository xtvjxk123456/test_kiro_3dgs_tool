"""
3D Gaussian Model Module

This module defines the Gaussian3D class which represents a single 3D Gaussian
with position, scale, rotation, color, and opacity attributes.

The class supports both simple RGB colors and view-dependent colors using
spherical harmonics (SH) coefficients for more realistic rendering.
"""

import numpy as np
from typing import Optional
from spherical_harmonics import SphericalHarmonics

# Import JIT-optimized functions if available
try:
    from rasterizer_jit import compute_covariance_3d_jit
    from numba_utils import NUMBA_AVAILABLE
    USE_JIT = NUMBA_AVAILABLE
except ImportError:
    USE_JIT = False


class Gaussian3D:
    """
    Represents a single 3D Gaussian for splatting visualization.
    
    This class supports two modes of color representation:
    1. Simple RGB color (color attribute) - view-independent
    2. Spherical harmonics coefficients (sh_coeffs) - view-dependent
    
    When sh_coeffs is provided, it takes precedence over the simple color attribute,
    allowing for more realistic view-dependent appearance.
    
    Attributes:
        position (np.ndarray): 3D position (mean μ), shape (3,)
        scale (np.ndarray): Scale factors (sx, sy, sz), shape (3,)
        rotation (np.ndarray): Rotation quaternion (qr, qi, qj, qk), shape (4,)
        color (np.ndarray): RGB color, shape (3,), range [0, 1] (simple mode)
        opacity (float): Opacity α, range [0, 1]
        sh_coeffs (Optional[np.ndarray]): Spherical harmonics coefficients, shape (K, 3)
                                          where K depends on sh_degree:
                                          - degree 0: K=1 (constant)
                                          - degree 1: K=4 (linear)
                                          - degree 2: K=9 (quadratic)
        sh_degree (int): Spherical harmonics degree (0, 1, or 2)
                        0 = constant (view-independent)
                        1 = linear variation
                        2 = quadratic variation (not yet implemented)
    """
    
    def __init__(self, position=None, scale=None, rotation=None, color=None, opacity=1.0,
                 sh_coeffs=None, sh_degree=0):
        """
        Initialize a 3D Gaussian.
        
        The Gaussian can be initialized with either a simple RGB color or spherical harmonics
        coefficients for view-dependent colors. If sh_coeffs is provided, it will be used
        for color evaluation instead of the simple color attribute.
        
        Args:
            position: 3D position array [x, y, z], defaults to [0, 0, 0]
            scale: Scale factors [sx, sy, sz], defaults to [1, 1, 1]
            rotation: Rotation quaternion [qr, qi, qj, qk], defaults to [1, 0, 0, 0] (identity)
            color: RGB color [r, g, b] in range [0, 1], defaults to [1, 1, 1] (white)
                  Used when sh_coeffs is not provided (backward compatibility)
            opacity: Opacity value in range [0, 1], defaults to 1.0
            sh_coeffs: Optional spherical harmonics coefficients, shape (K, 3)
                      where K depends on sh_degree:
                      - degree 0: (1, 3) or (3,)
                      - degree 1: (4, 3)
                      - degree 2: (9, 3) [not yet implemented]
                      If provided, this takes precedence over the color attribute
            sh_degree: Spherical harmonics degree (0, 1, or 2), defaults to 0
                      Only used when sh_coeffs is provided
            
        Raises:
            ValueError: If parameters have invalid shapes or values
            TypeError: If parameters cannot be converted to arrays
            
        Examples:
            >>> # Simple RGB color (backward compatible)
            >>> g1 = Gaussian3D(position=[0, 0, 0], color=[1, 0, 0])
            
            >>> # Spherical harmonics degree 0 (constant)
            >>> sh_coeffs_0 = np.array([[0.5, 0.3, 0.2]])
            >>> g2 = Gaussian3D(position=[0, 0, 0], sh_coeffs=sh_coeffs_0, sh_degree=0)
            
            >>> # Spherical harmonics degree 1 (linear)
            >>> sh_coeffs_1 = np.array([[0.5, 0.3, 0.2], [0.1, 0, 0], [0, 0.1, 0], [0, 0, 0.1]])
            >>> g3 = Gaussian3D(position=[0, 0, 0], sh_coeffs=sh_coeffs_1, sh_degree=1)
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
        
        # Handle spherical harmonics coefficients
        self.sh_degree = int(sh_degree)
        if sh_coeffs is not None:
            try:
                self.sh_coeffs = np.array(sh_coeffs, dtype=np.float64)
            except (ValueError, TypeError) as e:
                raise TypeError(f"Failed to convert sh_coeffs to numeric array: {e}")
        else:
            self.sh_coeffs = None
        
        # Validate shapes
        if self.position.shape != (3,):
            raise ValueError(f"Position must have shape (3,), got {self.position.shape}")
        if self.scale.shape != (3,):
            raise ValueError(f"Scale must have shape (3,), got {self.scale.shape}")
        if self.rotation.shape != (4,):
            raise ValueError(f"Rotation must have shape (4,), got {self.rotation.shape}")
        if self.color.shape != (3,):
            raise ValueError(f"Color must have shape (3,), got {self.color.shape}")
        
        # Validate spherical harmonics coefficients shape
        if self.sh_coeffs is not None:
            # Expected number of coefficients for each degree
            expected_coeffs = {0: 1, 1: 4, 2: 9}
            
            if self.sh_degree not in expected_coeffs:
                raise ValueError(f"sh_degree must be 0, 1, or 2, got {self.sh_degree}")
            
            expected_shape = (expected_coeffs[self.sh_degree], 3)
            
            # Handle both (K, 3) and (3,) shapes for degree 0
            if self.sh_degree == 0 and self.sh_coeffs.shape == (3,):
                # Reshape (3,) to (1, 3) for consistency
                self.sh_coeffs = self.sh_coeffs.reshape(1, 3)
            
            if self.sh_coeffs.shape != expected_shape:
                raise ValueError(
                    f"For sh_degree={self.sh_degree}, sh_coeffs must have shape {expected_shape}, "
                    f"got {self.sh_coeffs.shape}"
                )
        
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
    
    def evaluate_color(self, view_direction: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Evaluate the color of this Gaussian based on view direction.
        
        This method supports two modes:
        1. If sh_coeffs is provided: Uses spherical harmonics to compute view-dependent color
        2. Otherwise: Returns the simple RGB color (view-independent, backward compatible)
        
        For spherical harmonics mode, the color is computed by evaluating the SH basis
        functions with the provided coefficients and view direction. This allows the
        Gaussian to have different colors when viewed from different angles, enabling
        more realistic appearance.
        
        Mathematical Background:
        -----------------------
        The color is computed as a weighted sum of spherical harmonics basis functions:
        
        C(d) = Σ c_i * Y_i(d)
        
        where:
        - C(d) is the color as a function of view direction d
        - c_i are the SH coefficients (stored in sh_coeffs)
        - Y_i(d) are the SH basis functions evaluated at direction d
        
        For degree 0: C = c_0 * Y_0 (constant, view-independent)
        For degree 1: C = c_0 * Y_0 + c_1 * Y_1^(-1) + c_2 * Y_1^0 + c_3 * Y_1^1
        
        Args:
            view_direction: Normalized view direction vector, shape (3,)
                          Points from the Gaussian position to the camera/viewer
                          Should be unit length: ||view_direction|| = 1
                          Required when sh_coeffs is provided and sh_degree >= 1
                          Optional when using simple RGB color or sh_degree == 0
        
        Returns:
            RGB color as numpy array of shape (3,), values in range [0, 1]
            
        Raises:
            ValueError: If view_direction is required but not provided
                       (when sh_coeffs is set and sh_degree >= 1)
        
        Examples:
            >>> # Simple RGB color (backward compatible)
            >>> g1 = Gaussian3D(color=[1.0, 0.0, 0.0])
            >>> color = g1.evaluate_color()  # Returns [1.0, 0.0, 0.0]
            
            >>> # Spherical harmonics degree 0 (constant, no view direction needed)
            >>> sh_coeffs = np.array([[0.5, 0.3, 0.2]])
            >>> g2 = Gaussian3D(sh_coeffs=sh_coeffs, sh_degree=0)
            >>> color = g2.evaluate_color()  # View direction not needed
            
            >>> # Spherical harmonics degree 1 (view-dependent)
            >>> sh_coeffs = np.array([[0.5, 0.3, 0.2], [0.1, 0, 0], [0, 0.1, 0], [0, 0, 0.1]])
            >>> g3 = Gaussian3D(sh_coeffs=sh_coeffs, sh_degree=1)
            >>> view_dir = np.array([0.0, 1.0, 0.0])  # Looking from +y direction
            >>> color = g3.evaluate_color(view_dir)  # Returns view-dependent color
        """
        # If spherical harmonics coefficients are provided, use them
        if self.sh_coeffs is not None:
            # For degree >= 1, view direction is required
            if self.sh_degree >= 1 and view_direction is None:
                raise ValueError(
                    f"view_direction is required for spherical harmonics degree {self.sh_degree}"
                )
            
            # Evaluate spherical harmonics to get color
            # The SphericalHarmonics.evaluate method handles the math
            color = SphericalHarmonics.evaluate(
                self.sh_coeffs,
                view_direction,
                self.sh_degree
            )
            
            return color
        
        else:
            # Backward compatibility: return simple RGB color
            # This is view-independent and doesn't require view_direction
            return self.color.copy()
    
    def compute_covariance_matrix(self):
        """
        Compute the covariance matrix from scale and rotation.
        
        The covariance matrix is computed as: Σ = R S Sᵀ Rᵀ
        where R is the rotation matrix from quaternion and S is the scale matrix.
        
        **JIT Optimization**: This method uses Numba JIT compilation when available
        for ~20-100x speedup. Falls back to pure Python if Numba is not installed.
        
        Returns:
            np.ndarray: Covariance matrix Σ, shape (3, 3)
        """
        # Use JIT-optimized version if available
        if USE_JIT:
            return compute_covariance_3d_jit(self.scale, self.rotation)
        
        # Fallback to pure Python implementation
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
