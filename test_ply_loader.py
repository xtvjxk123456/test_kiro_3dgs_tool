#!/usr/bin/env python3
"""
Test script for PLY loader implementation
"""

from ply_loader import PLYLoader
import numpy as np

def test_ply_loader():
    """Test the PLY loader functionality"""
    print("Testing PLY loader...")
    
    loader = PLYLoader()
    
    try:
        # Test loading the simple PLY file
        print("Loading test_simple.ply...")
        data = loader.load('test_simple.ply')
        print('Successfully loaded PLY file')
        print(f'Positions shape: {data["positions"].shape}')
        print(f'Colors shape: {data["colors"].shape}')
        print(f'Positions:\n{data["positions"]}')
        print(f'Colors:\n{data["colors"]}')
        
        # Test initializing Gaussians
        print("\nInitializing Gaussians from point cloud...")
        gaussians = loader.initialize_gaussians_from_point_cloud(
            data['positions'], 
            data['colors']
        )
        print(f'Successfully created {len(gaussians)} Gaussians')
        print(f'First Gaussian position: {gaussians[0].position}')
        print(f'First Gaussian color: {gaussians[0].color}')
        print(f'First Gaussian scale: {gaussians[0].scale}')
        print(f'First Gaussian rotation: {gaussians[0].rotation}')
        print(f'First Gaussian opacity: {gaussians[0].opacity}')
        
        # Test convenience method
        print("\nTesting convenience method...")
        gaussians2 = loader.load_and_initialize('test_simple.ply')
        print(f'Convenience method created {len(gaussians2)} Gaussians')
        
        print('\nAll tests passed!')
        return True
        
    except Exception as e:
        print(f'Error: {e}')
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    test_ply_loader()