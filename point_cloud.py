"""
Point Cloud Management Module

This module defines the GaussianPointCloud class which manages
a collection of 3D Gaussians.
"""

import numpy as np
from typing import List
from gaussian_model import Gaussian3D


class GaussianPointCloud:
    """
    Manages a collection of 3D Gaussians.
    
    Attributes:
        gaussians (List[Gaussian3D]): List of Gaussian objects
        num_points (int): Number of Gaussians in the cloud
    """
    
    def __init__(self):
        """Initialize an empty point cloud."""
        self.gaussians: List[Gaussian3D] = []
    
    @property
    def num_points(self):
        """Get the number of Gaussians in the cloud."""
        return len(self.gaussians)
    
    def add_gaussian(self, gaussian):
        """
        Add a new Gaussian to the point cloud.
        
        Args:
            gaussian (Gaussian3D): Gaussian to add
        """
        if not isinstance(gaussian, Gaussian3D):
            raise TypeError(f"Expected Gaussian3D, got {type(gaussian)}")
        self.gaussians.append(gaussian)
    
    def remove_gaussian(self, index):
        """
        Remove a Gaussian from the point cloud.
        
        Args:
            index (int): Index of the Gaussian to remove
            
        Raises:
            IndexError: If index is out of range
        """
        if not isinstance(index, int):
            raise TypeError(f"Index must be an integer, got {type(index)}")
        if index < 0 or index >= len(self.gaussians):
            raise IndexError(f"Index {index} out of range for point cloud with {len(self.gaussians)} points")
        self.gaussians.pop(index)
    
    def get_positions(self):
        """
        Get all Gaussian positions as a NumPy array.
        
        Returns:
            np.ndarray: Array of positions, shape (num_points, 3)
        """
        if len(self.gaussians) == 0:
            return np.empty((0, 3), dtype=np.float64)
        return np.array([g.position for g in self.gaussians], dtype=np.float64)
    
    def get_colors(self):
        """
        Get all Gaussian colors as a NumPy array.
        
        Returns:
            np.ndarray: Array of colors, shape (num_points, 3)
        """
        if len(self.gaussians) == 0:
            return np.empty((0, 3), dtype=np.float64)
        return np.array([g.color for g in self.gaussians], dtype=np.float64)
    
    def create_sphere(self, center, radius, num_points, color):
        """
        Create a spherical point cloud.
        
        Uses spherical coordinates to uniformly distribute points on a sphere.
        
        Args:
            center: Center position [x, y, z]
            radius: Sphere radius
            num_points: Number of points to generate
            color: RGB color [r, g, b]
            
        Raises:
            ValueError: If num_points <= 0 or radius <= 0
            TypeError: If parameters cannot be converted to appropriate types
        """
        # Validate num_points
        try:
            num_points = int(num_points)
        except (ValueError, TypeError) as e:
            raise TypeError(f"num_points must be an integer: {e}")
        
        if num_points <= 0:
            raise ValueError(f"num_points must be positive, got {num_points}")
        
        # Validate radius
        try:
            radius = float(radius)
        except (ValueError, TypeError) as e:
            raise TypeError(f"radius must be a number: {e}")
        
        if radius <= 0:
            raise ValueError(f"radius must be positive, got {radius}")
        
        # Validate and convert center and color
        try:
            center = np.array(center, dtype=np.float64)
            color = np.array(color, dtype=np.float64)
        except (ValueError, TypeError) as e:
            raise TypeError(f"Failed to convert center/color to arrays: {e}")
        
        if center.shape != (3,):
            raise ValueError(f"center must have shape (3,), got {center.shape}")
        if color.shape != (3,):
            raise ValueError(f"color must have shape (3,), got {color.shape}")
        
        # Use Fibonacci sphere algorithm for uniform distribution
        # This provides better uniformity than random spherical coordinates
        golden_ratio = (1 + np.sqrt(5)) / 2
        
        for i in range(num_points):
            # Fibonacci sphere algorithm
            theta = 2 * np.pi * i / golden_ratio
            phi = np.arccos(1 - 2 * (i + 0.5) / num_points)
            
            # Convert spherical to Cartesian coordinates
            x = radius * np.sin(phi) * np.cos(theta)
            y = radius * np.sin(phi) * np.sin(theta)
            z = radius * np.cos(phi)
            
            position = center + np.array([x, y, z])
            
            # Create Gaussian with small scale for point-like appearance
            scale = [radius * 0.05, radius * 0.05, radius * 0.05]
            
            gaussian = Gaussian3D(
                position=position,
                scale=scale,
                color=color,
                opacity=0.8
            )
            self.add_gaussian(gaussian)
    
    def create_cube(self, center, size, num_points, color):
        """
        Create a cubic point cloud.
        
        Randomly distributes points within a cube volume.
        
        Args:
            center: Center position [x, y, z]
            size: Cube size (edge length)
            num_points: Number of points to generate
            color: RGB color [r, g, b]
            
        Raises:
            ValueError: If num_points <= 0 or size <= 0
            TypeError: If parameters cannot be converted to appropriate types
        """
        # Validate num_points
        try:
            num_points = int(num_points)
        except (ValueError, TypeError) as e:
            raise TypeError(f"num_points must be an integer: {e}")
        
        if num_points <= 0:
            raise ValueError(f"num_points must be positive, got {num_points}")
        
        # Validate size
        try:
            size = float(size)
        except (ValueError, TypeError) as e:
            raise TypeError(f"size must be a number: {e}")
        
        if size <= 0:
            raise ValueError(f"size must be positive, got {size}")
        
        # Validate and convert center and color
        try:
            center = np.array(center, dtype=np.float64)
            color = np.array(color, dtype=np.float64)
        except (ValueError, TypeError) as e:
            raise TypeError(f"Failed to convert center/color to arrays: {e}")
        
        if center.shape != (3,):
            raise ValueError(f"center must have shape (3,), got {center.shape}")
        if color.shape != (3,):
            raise ValueError(f"color must have shape (3,), got {color.shape}")
        
        # Generate random points within the cube
        half_size = size / 2.0
        
        for i in range(num_points):
            # Random position within cube [-half_size, half_size] in each dimension
            offset = np.random.uniform(-half_size, half_size, size=3)
            position = center + offset
            
            # Create Gaussian with small scale for point-like appearance
            scale = [size * 0.05, size * 0.05, size * 0.05]
            
            gaussian = Gaussian3D(
                position=position,
                scale=scale,
                color=color,
                opacity=0.8
            )
            self.add_gaussian(gaussian)
