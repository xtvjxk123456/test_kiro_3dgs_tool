"""
Camera Controller Module

This module defines the Camera class which manages camera parameters
and transformations for viewing the 3D scene.
"""

import numpy as np


class Camera:
    """
    Manages camera parameters and transformations.
    
    Attributes:
        position (np.ndarray): Camera position, shape (3,)
        target (np.ndarray): Look-at target, shape (3,)
        up (np.ndarray): Up direction, shape (3,)
        fov (float): Field of view in degrees
        aspect_ratio (float): Aspect ratio (width/height)
    """
    
    def __init__(self, position=None, target=None, up=None, fov=60.0, aspect_ratio=1.0):
        """
        Initialize the camera.
        
        Args:
            position: Camera position [x, y, z], default [0, 0, 5]
            target: Look-at target [x, y, z], default [0, 0, 0]
            up: Up direction [x, y, z], default [0, 1, 0]
            fov: Field of view in degrees, default 60.0
            aspect_ratio: Aspect ratio, default 1.0
        """
        self.position = np.array(position if position is not None else [0, 0, 5], dtype=np.float64)
        self.target = np.array(target if target is not None else [0, 0, 0], dtype=np.float64)
        self.up = np.array(up if up is not None else [0, 1, 0], dtype=np.float64)
        self.fov = fov
        self.aspect_ratio = aspect_ratio
    
    def get_view_direction(self):
        """
        Compute the normalized view direction.
        
        Returns:
            np.ndarray: Normalized view direction vector
        """
        pass
    
    def get_distance_to_target(self):
        """
        Compute the distance from camera to target.
        
        Returns:
            float: Distance to target
        """
        pass
    
    def rotate(self, azimuth, elevation):
        """
        Rotate the camera around the target.
        
        Args:
            azimuth: Azimuth angle in radians
            elevation: Elevation angle in radians
        """
        pass
    
    def zoom(self, factor):
        """
        Zoom the camera by changing distance to target.
        
        Args:
            factor: Zoom factor (>1 zooms in, <1 zooms out)
        """
        pass
    
    def pan(self, dx, dy):
        """
        Pan the camera and target.
        
        Args:
            dx: Horizontal pan amount
            dy: Vertical pan amount
        """
        pass
    
    def get_view_matrix(self):
        """
        Compute the view transformation matrix.
        
        Returns:
            np.ndarray: View matrix, shape (4, 4)
        """
        pass
    
    def get_projection_matrix(self):
        """
        Compute the projection matrix.
        
        Returns:
            np.ndarray: Projection matrix, shape (4, 4)
        """
        pass
