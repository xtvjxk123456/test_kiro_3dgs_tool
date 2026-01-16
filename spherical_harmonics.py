"""
Spherical Harmonics Module

This module implements spherical harmonics (SH) evaluation for view-dependent color representation
in 3D Gaussian Splatting. Spherical harmonics are orthogonal basis functions defined on the sphere,
allowing us to represent view-dependent appearance efficiently.

Mathematical Background:
-----------------------
Spherical harmonics Y_l^m(θ, φ) are functions on the unit sphere, where:
- l is the degree (0, 1, 2, ...)
- m is the order (-l ≤ m ≤ l)

For 3D Gaussian Splatting, we use real spherical harmonics to represent color as a function
of view direction. Higher degrees allow more complex view-dependent effects.

Degree 0 (l=0): Constant color (1 coefficient per color channel)
Degree 1 (l=1): Linear variation (4 coefficients per color channel)
Degree 2 (l=2): Quadratic variation (9 coefficients per color channel)

References:
-----------
- "3D Gaussian Splatting for Real-Time Radiance Field Rendering", Kerbl et al., 2023
- "Spherical Harmonics" - Wikipedia for mathematical foundations
"""

import numpy as np
from typing import Optional

# Import JIT-optimized functions if available
try:
    from spherical_harmonics_jit import (
        evaluate_sh_degree_0_jit,
        evaluate_sh_degree_1_jit
    )
    from numba_utils import NUMBA_AVAILABLE
    USE_JIT = NUMBA_AVAILABLE
except ImportError:
    USE_JIT = False


class SphericalHarmonics:
    """
    Spherical Harmonics evaluator for view-dependent colors.
    
    This class provides static methods to evaluate spherical harmonics basis functions
    and compute colors based on view direction and SH coefficients.
    """
    
    # Normalization constants for spherical harmonics
    # These constants ensure the basis functions are properly normalized
    
    # C0 = 0.5 * sqrt(1/π) - for degree 0 (constant term)
    C0 = 0.28209479177387814
    
    # C1 = 0.5 * sqrt(3/π) - for degree 1 (linear terms)
    C1 = 0.4886025119029199
    
    # C2 constants for degree 2 (quadratic terms) - for future extension
    # C2_0 = 0.25 * sqrt(5/π)
    # C2_1 = 0.5 * sqrt(15/π)
    # C2_2 = 0.25 * sqrt(15/π)
    # C2_3 = 0.25 * sqrt(5/π)
    
    @staticmethod
    def evaluate_sh_degree_0(sh_coeffs: np.ndarray) -> np.ndarray:
        """
        Evaluate degree-0 spherical harmonics (constant color).
        
        Degree 0 represents a constant color that does not depend on view direction.
        This is the simplest form of color representation.
        
        **JIT Optimization**: This method uses Numba JIT compilation when available
        for ~10-50x speedup. Falls back to pure Python if Numba is not installed.
        
        Mathematical Formula:
        --------------------
        C = sh_coeffs[0] * C0
        
        where C0 = 0.28209479177387814 is the normalization constant for Y_0^0.
        
        The basis function Y_0^0 = C0 is constant over the entire sphere.
        
        Args:
            sh_coeffs: Spherical harmonics coefficients, shape (1, 3) or (3,)
                      Each row/element corresponds to RGB channels
                      sh_coeffs[0] contains the degree-0 coefficients for [R, G, B]
        
        Returns:
            RGB color as numpy array of shape (3,), values in range [0, 1]
            
        Example:
            >>> sh_coeffs = np.array([[0.5, 0.3, 0.2]])  # Reddish constant color
            >>> color = SphericalHarmonics.evaluate_sh_degree_0(sh_coeffs)
            >>> print(color)  # Will be approximately [0.141, 0.085, 0.056]
        """
        # Use JIT-optimized version if available
        if USE_JIT:
            return evaluate_sh_degree_0_jit(sh_coeffs)
        
        # Fallback to pure Python implementation
        # Handle both (1, 3) and (3,) shapes
        if sh_coeffs.ndim == 2:
            coeffs = sh_coeffs[0]  # Extract first row
        else:
            coeffs = sh_coeffs
        
        # Evaluate: C = sh_coeffs[0] * C0
        # This multiplies the coefficient by the constant basis function value
        color = coeffs * SphericalHarmonics.C0
        
        # Clamp to valid RGB range [0, 1]
        # This is necessary because SH coefficients can be negative or large
        color = np.clip(color, 0.0, 1.0)
        
        return color
    
    @staticmethod
    def evaluate_sh_degree_1(sh_coeffs: np.ndarray, view_dir: np.ndarray) -> np.ndarray:
        """
        Evaluate degree-1 spherical harmonics (linear view-dependent color).
        
        Degree 1 adds linear variation based on view direction, allowing colors to change
        smoothly as the viewing angle changes. This is useful for representing simple
        directional lighting effects.
        
        **JIT Optimization**: This method uses Numba JIT compilation when available
        for ~15-80x speedup. Falls back to pure Python if Numba is not installed.
        
        Mathematical Formula:
        --------------------
        C = sh_coeffs[0] * C0 +
            sh_coeffs[1] * C1 * view_dir.y +
            sh_coeffs[2] * C1 * view_dir.z +
            sh_coeffs[3] * C1 * view_dir.x
        
        where:
        - C0 = 0.28209479177387814 (normalization for Y_0^0)
        - C1 = 0.4886025119029199 (normalization for Y_1^m)
        - view_dir = [x, y, z] is the normalized view direction vector
        
        The basis functions are:
        - Y_0^0 = C0 (constant)
        - Y_1^(-1) = C1 * y (varies with y-coordinate)
        - Y_1^0 = C1 * z (varies with z-coordinate)
        - Y_1^1 = C1 * x (varies with x-coordinate)
        
        Args:
            sh_coeffs: Spherical harmonics coefficients, shape (4, 3)
                      sh_coeffs[0]: degree-0 coefficients [R, G, B]
                      sh_coeffs[1]: degree-1, m=-1 coefficients [R, G, B]
                      sh_coeffs[2]: degree-1, m=0 coefficients [R, G, B]
                      sh_coeffs[3]: degree-1, m=1 coefficients [R, G, B]
            view_dir: Normalized view direction vector, shape (3,)
                     Should be unit length: ||view_dir|| = 1
                     Typically points from surface point to camera
        
        Returns:
            RGB color as numpy array of shape (3,), values in range [0, 1]
            
        Example:
            >>> sh_coeffs = np.array([
            ...     [0.5, 0.3, 0.2],   # degree-0 (base color)
            ...     [0.1, 0.0, 0.0],   # degree-1, m=-1 (y-dependent)
            ...     [0.0, 0.1, 0.0],   # degree-1, m=0 (z-dependent)
            ...     [0.0, 0.0, 0.1]    # degree-1, m=1 (x-dependent)
            ... ])
            >>> view_dir = np.array([0.0, 1.0, 0.0])  # Looking from +y direction
            >>> color = SphericalHarmonics.evaluate_sh_degree_1(sh_coeffs, view_dir)
        """
        # Use JIT-optimized version if available
        if USE_JIT:
            return evaluate_sh_degree_1_jit(sh_coeffs, view_dir)
        
        # Fallback to pure Python implementation
        # Ensure view_dir is normalized (should be unit length)
        # In practice, this should already be normalized by the caller
        view_dir_norm = view_dir / (np.linalg.norm(view_dir) + 1e-8)
        
        # Extract view direction components
        x, y, z = view_dir_norm[0], view_dir_norm[1], view_dir_norm[2]
        
        # Start with degree-0 term (constant)
        # This is the base color that doesn't depend on view direction
        color = sh_coeffs[0] * SphericalHarmonics.C0
        
        # Add degree-1 terms (linear variation)
        # Each term modulates the color based on one component of the view direction
        
        # Y_1^(-1) term: varies with y-coordinate
        # This creates color variation in the y-direction
        color += sh_coeffs[1] * SphericalHarmonics.C1 * y
        
        # Y_1^0 term: varies with z-coordinate
        # This creates color variation in the z-direction
        color += sh_coeffs[2] * SphericalHarmonics.C1 * z
        
        # Y_1^1 term: varies with x-coordinate
        # This creates color variation in the x-direction
        color += sh_coeffs[3] * SphericalHarmonics.C1 * x
        
        # Clamp to valid RGB range [0, 1]
        # SH evaluation can produce values outside [0, 1], so we clamp
        color = np.clip(color, 0.0, 1.0)
        
        return color
    
    @staticmethod
    def evaluate(sh_coeffs: np.ndarray, view_dir: np.ndarray, degree: int) -> np.ndarray:
        """
        Evaluate spherical harmonics of specified degree.
        
        This is a convenience method that dispatches to the appropriate degree-specific
        evaluation function. Currently supports degrees 0 and 1.
        
        Args:
            sh_coeffs: Spherical harmonics coefficients
                      Shape depends on degree:
                      - degree 0: (1, 3) or (3,)
                      - degree 1: (4, 3)
                      - degree 2: (9, 3) [not yet implemented]
            view_dir: Normalized view direction vector, shape (3,)
                     Only used for degree >= 1
            degree: Spherical harmonics degree (0, 1, or 2)
                   - 0: constant color (view-independent)
                   - 1: linear variation (simple view-dependence)
                   - 2: quadratic variation (more complex view-dependence)
        
        Returns:
            RGB color as numpy array of shape (3,), values in range [0, 1]
            
        Raises:
            ValueError: If degree is not supported (currently only 0 and 1)
            
        Example:
            >>> # Degree 0 (constant)
            >>> sh_coeffs_0 = np.array([[0.5, 0.3, 0.2]])
            >>> color = SphericalHarmonics.evaluate(sh_coeffs_0, None, degree=0)
            
            >>> # Degree 1 (linear)
            >>> sh_coeffs_1 = np.array([[0.5, 0.3, 0.2], [0.1, 0.0, 0.0],
            ...                         [0.0, 0.1, 0.0], [0.0, 0.0, 0.1]])
            >>> view_dir = np.array([0.0, 1.0, 0.0])
            >>> color = SphericalHarmonics.evaluate(sh_coeffs_1, view_dir, degree=1)
        """
        if degree == 0:
            # Degree 0: constant color, view direction not needed
            return SphericalHarmonics.evaluate_sh_degree_0(sh_coeffs)
        
        elif degree == 1:
            # Degree 1: linear variation, requires view direction
            if view_dir is None:
                raise ValueError("view_dir is required for degree >= 1")
            return SphericalHarmonics.evaluate_sh_degree_1(sh_coeffs, view_dir)
        
        else:
            # Higher degrees not yet implemented
            raise ValueError(f"Spherical harmonics degree {degree} not supported. "
                           f"Currently only degrees 0 and 1 are implemented.")


# Convenience functions for direct use
def evaluate_sh_degree_0(sh_coeffs: np.ndarray) -> np.ndarray:
    """
    Convenience function to evaluate degree-0 spherical harmonics.
    See SphericalHarmonics.evaluate_sh_degree_0 for details.
    """
    return SphericalHarmonics.evaluate_sh_degree_0(sh_coeffs)


def evaluate_sh_degree_1(sh_coeffs: np.ndarray, view_dir: np.ndarray) -> np.ndarray:
    """
    Convenience function to evaluate degree-1 spherical harmonics.
    See SphericalHarmonics.evaluate_sh_degree_1 for details.
    """
    return SphericalHarmonics.evaluate_sh_degree_1(sh_coeffs, view_dir)


def evaluate_sh(sh_coeffs: np.ndarray, view_dir: Optional[np.ndarray], degree: int) -> np.ndarray:
    """
    Convenience function to evaluate spherical harmonics of specified degree.
    See SphericalHarmonics.evaluate for details.
    """
    return SphericalHarmonics.evaluate(sh_coeffs, view_dir, degree)
