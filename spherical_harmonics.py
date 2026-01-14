"""
Spherical Harmonics Module

This module implements spherical harmonics evaluation for view-dependent color representation
in 3D Gaussian Splatting. Spherical harmonics allow Gaussians to have different colors
depending on the viewing direction, enabling more realistic lighting effects.

References:
- 3D Gaussian Splatting for Real-Time Radiance Field Rendering
- Spherical Harmonics basis functions
"""

import numpy as np


class SphericalHarmonics:
    """
    Spherical harmonics evaluator for view-dependent colors.
    
    Supports degrees 0 (constant) and 1 (linear) spherical harmonics.
    Higher degrees can be added as needed.
    """
    
    # Normalization constants for spherical harmonics
    # These ensure the basis functions are properly normalized
    C0 = 0.28209479177387814  # 1/(2*sqrt(π))
    C1 = 0.4886025119029199   # sqrt(3/(4π))
    
    @staticmethod
    def evaluate_sh_degree_0(sh_coeffs: np.ndarray) -> np.ndarray:
        """
        Evaluate degree-0 (constant) spherical harmonics.
        
        Degree-0 SH is view-independent and represents a constant color.
        
        Formula: C = sh_coeffs[0] * C0
        
        Args:
            sh_coeffs: (1, 3) coefficients for RGB channels
            
        Returns:
            (3,) RGB color
        """
        # TODO: Implement in task 2.1
        raise NotImplementedError("To be implemented in task 2.1")
    
    @staticmethod
    def evaluate_sh_degree_1(sh_coeffs: np.ndarray, view_dir: np.ndarray) -> np.ndarray:
        """
        Evaluate degree-1 (linear) spherical harmonics.
        
        Degree-1 SH provides view-dependent colors with linear variation.
        
        Formula:
        C = sh_coeffs[0] * C0 +
            sh_coeffs[1] * C1 * view_dir.y +
            sh_coeffs[2] * C1 * view_dir.z +
            sh_coeffs[3] * C1 * view_dir.x
        
        Args:
            sh_coeffs: (4, 3) coefficients for RGB channels
            view_dir: (3,) normalized view direction vector
            
        Returns:
            (3,) RGB color
        """
        # TODO: Implement in task 2.1
        raise NotImplementedError("To be implemented in task 2.1")
    
    @staticmethod
    def evaluate(sh_coeffs: np.ndarray, view_dir: np.ndarray, degree: int) -> np.ndarray:
        """
        Evaluate spherical harmonics of specified degree.
        
        Args:
            sh_coeffs: (K, 3) coefficients, K depends on degree
            view_dir: (3,) normalized view direction
            degree: SH degree (0 or 1 currently supported)
            
        Returns:
            (3,) RGB color, clamped to [0, 1]
        """
        # TODO: Implement in task 2.1
        raise NotImplementedError("To be implemented in task 2.1")
