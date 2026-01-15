#!/usr/bin/env python3
"""
Test script for Gaussian Splatting PLY file loading
"""

from ply_loader import PLYLoader
import numpy as np

def test_gaussian_ply():
    """Test loading Gaussian Splatting PLY file with full parameters"""
    print('Testing Gaussian Splatting PLY file...')
    loader = PLYLoader()
    
    try:
        # Test loading Gaussian Splatting PLY file
        data = loader.load('test_gaussian.ply')
        print('Successfully loaded Gaussian PLY file')
        print('Available keys:', list(data.keys()))
        print('Positions:', data['positions'])
        print('Scales:', data['scales'])
        print('Rotations:', data['rotations'])
        print('Opacities:', data['opacities'])
        print('SH coeffs shape:', data['sh_coeffs'].shape)
        print('SH coeffs:', data['sh_coeffs'])
        
        # Test loading and initializing
        gaussians = loader.load_and_initialize('test_gaussian.ply')
        print(f'\nCreated {len(gaussians)} Gaussians with full parameters')
        
        g = gaussians[0]
        print('\nFirst Gaussian:')
        print('  Position:', g.position)
        print('  Scale:', g.scale)
        print('  Rotation:', g.rotation)
        print('  Opacity:', g.opacity)
        print('  SH coeffs:', g.sh_coeffs)
        print('  SH degree:', g.sh_degree)
        
        # Test color evaluation
        color = g.evaluate_color()
        print('  Evaluated color:', color)
        
        print('\nGaussian PLY test passed!')
        return True
        
    except Exception as e:
        print('Error:', e)
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    test_gaussian_ply()
