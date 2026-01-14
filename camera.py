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
        direction = self.target - self.position
        norm = np.linalg.norm(direction)
        if norm < 1e-10:
            # If camera is at target, return default forward direction
            return np.array([0, 0, -1], dtype=np.float64)
        return direction / norm
    
    def get_distance_to_target(self):
        """
        Compute the distance from camera to target.
        
        Returns:
            float: Distance to target
        """
        return np.linalg.norm(self.target - self.position)
    
    def rotate(self, azimuth, elevation):
        """
        Rotate the camera around the target using spherical coordinates.
        
        Args:
            azimuth: Azimuth angle in radians (rotation around vertical axis)
            elevation: Elevation angle in radians (rotation around horizontal axis)
        """
        # Get current position relative to target
        relative_pos = self.position - self.target
        distance = np.linalg.norm(relative_pos)
        
        if distance < 1e-10:
            # Camera is at target, can't rotate
            return
        
        # Convert current position to spherical coordinates
        # x = r * cos(elevation) * cos(azimuth)
        # y = r * sin(elevation)
        # z = r * cos(elevation) * sin(azimuth)
        current_elevation = np.arcsin(relative_pos[1] / distance)
        current_azimuth = np.arctan2(relative_pos[2], relative_pos[0])
        
        # Apply rotation
        new_azimuth = current_azimuth + azimuth
        new_elevation = np.clip(current_elevation + elevation, -np.pi/2 + 0.01, np.pi/2 - 0.01)
        
        # Convert back to Cartesian coordinates
        self.position[0] = self.target[0] + distance * np.cos(new_elevation) * np.cos(new_azimuth)
        self.position[1] = self.target[1] + distance * np.sin(new_elevation)
        self.position[2] = self.target[2] + distance * np.cos(new_elevation) * np.sin(new_azimuth)
    
    def zoom(self, factor):
        """
        Zoom the camera by changing distance to target.
        
        Args:
            factor: Zoom factor (>1 zooms in, <1 zooms out)
        """
        if factor <= 0:
            raise ValueError("Zoom factor must be positive")
        
        # Get direction from target to camera
        direction = self.position - self.target
        distance = np.linalg.norm(direction)
        
        if distance < 1e-10:
            # Camera is at target, can't zoom
            return
        
        # Normalize direction
        direction = direction / distance
        
        # Calculate new distance (inverse factor because zooming in means getting closer)
        new_distance = distance / factor
        
        # Prevent camera from getting too close or too far
        new_distance = np.clip(new_distance, 0.1, 1000.0)
        
        # Update position
        self.position = self.target + direction * new_distance
    
    def pan(self, dx, dy):
        """
        Pan the camera and target together.
        
        Args:
            dx: Horizontal pan amount
            dy: Vertical pan amount
        """
        # Get camera coordinate system
        view_dir = self.get_view_direction()
        right = np.cross(view_dir, self.up)
        right_norm = np.linalg.norm(right)
        
        if right_norm < 1e-10:
            # View direction is parallel to up vector, use default right
            right = np.array([1, 0, 0], dtype=np.float64)
        else:
            right = right / right_norm
        
        # Recompute up to ensure orthogonality
        up = np.cross(right, view_dir)
        up_norm = np.linalg.norm(up)
        if up_norm > 1e-10:
            up = up / up_norm
        else:
            up = self.up
        
        # Calculate pan vector
        pan_vector = right * dx + up * dy
        
        # Move both camera and target by the same amount
        self.position += pan_vector
        self.target += pan_vector
    
    def get_view_matrix(self):
        """
        Compute the view transformation matrix (look-at matrix).
        
        Returns:
            np.ndarray: View matrix, shape (4, 4)
        """
        # Compute camera coordinate system
        forward = self.get_view_direction()  # z-axis (pointing towards target)
        
        # Compute right vector (x-axis)
        right = np.cross(forward, self.up)
        right_norm = np.linalg.norm(right)
        
        if right_norm < 1e-10:
            # View direction is parallel to up vector, use default right
            right = np.array([1, 0, 0], dtype=np.float64)
        else:
            right = right / right_norm
        
        # Recompute up vector to ensure orthogonality (y-axis)
        up = np.cross(right, forward)
        up_norm = np.linalg.norm(up)
        if up_norm > 1e-10:
            up = up / up_norm
        else:
            up = self.up / np.linalg.norm(self.up)
        
        # Build view matrix (inverse of camera transform)
        # This transforms world coordinates to camera coordinates
        view_matrix = np.eye(4, dtype=np.float64)
        
        # Rotation part (transpose of camera orientation)
        view_matrix[0, :3] = right
        view_matrix[1, :3] = up
        view_matrix[2, :3] = -forward  # Negative because we look down -z in camera space
        
        # Translation part
        view_matrix[0, 3] = -np.dot(right, self.position)
        view_matrix[1, 3] = -np.dot(up, self.position)
        view_matrix[2, 3] = np.dot(forward, self.position)
        
        return view_matrix
    
    def get_projection_matrix(self):
        """
        Compute the perspective projection matrix.
        
        Returns:
            np.ndarray: Projection matrix, shape (4, 4)
        """
        # Convert FOV to radians
        fov_rad = np.radians(self.fov)
        
        # Set near and far clipping planes
        near = 0.1
        far = 1000.0
        
        # Compute projection parameters
        f = 1.0 / np.tan(fov_rad / 2.0)
        
        # Build perspective projection matrix
        projection_matrix = np.zeros((4, 4), dtype=np.float64)
        
        projection_matrix[0, 0] = f / self.aspect_ratio
        projection_matrix[1, 1] = f
        projection_matrix[2, 2] = (far + near) / (near - far)
        projection_matrix[2, 3] = (2.0 * far * near) / (near - far)
        projection_matrix[3, 2] = -1.0
        
        return projection_matrix
