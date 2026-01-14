"""
Scene Manager Module

This module defines the SceneManager class which coordinates all components
and manages the application state.
"""

from point_cloud import GaussianPointCloud
from camera import Camera
from renderer import Renderer
from visualizer import Visualizer


class SceneManager:
    """
    Coordinates all components and manages scene state.
    
    Attributes:
        point_cloud: GaussianPointCloud instance
        camera: Camera instance
        renderer: Renderer instance
        visualizer: Visualizer instance
    """
    
    def __init__(self):
        """Initialize the scene manager and all components."""
        # Create instances of all components
        self.point_cloud = GaussianPointCloud()
        self.camera = Camera()
        self.renderer = Renderer()
        self.visualizer = Visualizer()
    
    def initialize(self):
        """
        Initialize all components with default settings.
        
        Sets up the visualizer plot and event handlers, and configures
        the camera with default parameters.
        """
        # Initialize the visualizer's plot
        self.visualizer.initialize_plot()
        
        # Set up event handlers with camera reference
        self.visualizer.setup_event_handlers(camera=self.camera)
        
        # Set camera default parameters (already set in Camera.__init__, but can be customized here)
        self.camera.position = [0, 0, 5]
        self.camera.target = [0, 0, 0]
        self.camera.up = [0, 1, 0]
        self.camera.fov = 60.0
        self.camera.aspect_ratio = 1.0
    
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
    
    def run(self):
        """
        Start the visualization loop.
        
        Initializes the scene, updates the display with the point cloud,
        and starts the interactive event loop. This method blocks until
        the visualization window is closed.
        """
        # Ensure components are initialized
        if self.visualizer.fig is None:
            self.initialize()
        
        # Update the display with the current point cloud
        self.visualizer.update_display(self.point_cloud)
        
        # Start the animation/event loop (this will block until window is closed)
        self.visualizer.animate()
    
    def handle_user_input(self, event):
        """
        Handle user input events.
        
        Routes events to appropriate handlers based on event type.
        This method is called by the visualizer's event handlers.
        
        Args:
            event: Input event object (from Matplotlib)
        """
        # The visualizer already handles most events directly through its event handlers
        # This method can be used for additional custom event handling if needed
        
        # For now, we delegate to the visualizer's built-in handlers
        # which already handle mouse drag, scroll, and keyboard events
        
        # This method can be extended in the future for:
        # - Custom keyboard shortcuts
        # - Menu actions
        # - Toolbar buttons
        # - Context menu items
        pass
    
    def update(self):
        """
        Update the scene state.
        
        This method can be called to refresh the visualization after
        making changes to the scene (e.g., adding/removing Gaussians,
        changing camera position).
        """
        if self.visualizer.fig is not None and self.point_cloud is not None:
            self.visualizer.update_display(self.point_cloud)
