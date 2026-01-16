"""
Scene Manager Module

This module defines the SceneManager class which coordinates all components
and manages the application state.
"""

from point_cloud import GaussianPointCloud
from camera import Camera
from renderer import Renderer


class SceneManager:
    """
    Coordinates all components and manages scene state.
    
    Attributes:
        point_cloud: GaussianPointCloud instance
        camera: Camera instance
        renderer: Renderer instance
    """
    
    def __init__(self):
        """Initialize the scene manager and all components."""
        # Create instances of all components
        self.point_cloud = GaussianPointCloud()
        self.camera = Camera()
        self.renderer = Renderer()
    
    def create_demo_scene(self):
        """
        Create a demonstration scene with sample Gaussians.
        
        Creates a scene containing:
        - A red sphere on the left
        - A blue cube on the right
        - A green sphere in the center
        
        Uses different colors and sizes to demonstrate Gaussian splatting effects.
        """
        # Clear any existing Gaussians
        self.point_cloud.gaussians.clear()
        
        # Create a red sphere on the left
        self.point_cloud.create_sphere(
            center=[-2.0, 0.0, 0.0],
            radius=0.8,
            num_points=50,
            color=[1.0, 0.0, 0.0]  # Red
        )
        
        # Create a blue cube on the right
        self.point_cloud.create_cube(
            center=[2.0, 0.0, 0.0],
            size=1.5,
            num_points=50,
            color=[0.0, 0.0, 1.0]  # Blue
        )
        
        # Create a green sphere in the center (slightly above)
        self.point_cloud.create_sphere(
            center=[0.0, 1.5, 0.0],
            radius=0.6,
            num_points=40,
            color=[0.0, 1.0, 0.0]  # Green
        )
        
        # Create a yellow sphere below center
        self.point_cloud.create_sphere(
            center=[0.0, -1.5, 0.0],
            radius=0.5,
            num_points=30,
            color=[1.0, 1.0, 0.0]  # Yellow
        )
