"""
Manual Rendering Quality Test Suite

This script performs comprehensive manual testing of the rendering quality,
comparing legacy and realistic modes, and verifying Numba optimization consistency.

Task: 14.3 手动测试渲染质量
Requirements: 10.3

Test Coverage:
1. Different scene types (sphere, cube, complex scenes)
2. Rendering result correctness
3. Legacy vs realistic mode comparison
4. Numba optimization consistency verification
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import time
from typing import Dict, List, Tuple

# Import rendering components
from gaussian_model import Gaussian3D
from camera import Camera
from tile_renderer import TileBasedRenderer
from ply_loader import PLYLoader
from visualizer import Visualizer
from scene_manager import SceneManager

# Import JIT versions for comparison
try:
    from tile_renderer_jit import TileBasedRendererJIT
    from rasterizer_jit import GaussianRasterizerJIT
    NUMBA_AVAILABLE = True
except ImportError:
    NUMBA_AVAILABLE = False
    print("Warning: Numba JIT versions not available")


class RenderingQualityTester:
    """Comprehensive rendering quality testing"""
    
    def __init__(self, output_dir: str = "test_quality_outputs"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        self.test_results = []
        
    def test_scene(self, name: str, gaussians: List[Gaussian3D], 
                   camera: Camera, width: int = 800, height: int = 600) -> Dict:
        """Test a single scene with multiple rendering modes"""
        print(f"\n{'='*60}")
        print(f"Testing Scene: {name}")
        print(f"{'='*60}")
        
        results = {
            'name': name,
            'num_gaussians': len(gaussians),
            'resolution': (width, height),
            'tests': {}
        }
        
        # Test 1: Realistic mode rendering
        print("\n[1/4] Testing realistic mode...")
        realistic_result = self._test_realistic_mode(
            gaussians, camera, width, height, name
        )
        results['tests']['realistic'] = realistic_result
        
        # Test 2: Legacy mode rendering
        print("[2/4] Testing legacy mode...")
        legacy_result = self._test_legacy_mode(
            gaussians, camera, name
        )
        results['tests']['legacy'] = legacy_result
        
        # Test 3: Numba optimized rendering
        if NUMBA_AVAILABLE:
            print("[3/4] Testing Numba optimized mode...")
            numba_result = self._test_numba_mode(
                gaussians, camera, width, height, name
            )
            results['tests']['numba'] = numba_result
            
            # Test 4: Compare realistic vs Numba consistency
            print("[4/4] Verifying Numba consistency...")
            consistency_result = self._verify_numba_consistency(
                realistic_result['image'], numba_result['image'], name
            )
            results['tests']['consistency'] = consistency_result
        else:
            print("[3/4] Skipping Numba tests (not available)")
            print("[4/4] Skipping consistency check")
            results['tests']['numba'] = {'status': 'skipped'}
            results['tests']['consistency'] = {'status': 'skipped'}
        
        # Generate comparison visualization
        self._generate_comparison_visualization(results, name)
        
        return results
    
    def _test_realistic_mode(self, gaussians: List[Gaussian3D], 
                            camera: Camera, width: int, height: int,
                            scene_name: str) -> Dict:
        """Test realistic rendering mode"""
        try:
            start_time = time.time()
            
            # Create renderer
            renderer = TileBasedRenderer(width, height, tile_size=16)
            
            # Render
            image = renderer.render(gaussians, camera)
            
            render_time = time.time() - start_time
            
            # Validate output
            assert image.shape == (height, width, 3), \
                f"Invalid image shape: {image.shape}"
            assert image.dtype == np.float64 or image.dtype == np.float32, \
                f"Invalid image dtype: {image.dtype}"
            assert np.all(image >= 0) and np.all(image <= 1), \
                "Image values out of range [0, 1]"
            
            # Save image
            output_path = self.output_dir / f"{scene_name}_realistic.png"
            plt.imsave(output_path, image)
            
            # Compute statistics
            stats = self._compute_image_stats(image)
            
            result = {
                'status': 'passed',
                'render_time': render_time,
                'image': image,
                'output_path': str(output_path),
                'stats': stats
            }
            
            print(f"  ✓ Realistic mode passed")
            print(f"    - Render time: {render_time:.3f}s")
            print(f"    - Mean intensity: {stats['mean']:.3f}")
            print(f"    - Non-zero pixels: {stats['non_zero_ratio']:.1%}")
            
            return result
            
        except Exception as e:
            print(f"  ✗ Realistic mode failed: {e}")
            return {
                'status': 'failed',
                'error': str(e),
                'image': None
            }
    
    def _test_legacy_mode(self, gaussians: List[Gaussian3D], 
                         camera: Camera, scene_name: str) -> Dict:
        """Test legacy visualization mode"""
        try:
            start_time = time.time()
            
            # Create visualizer
            visualizer = Visualizer()
            visualizer.initialize_plot()
            
            # Plot gaussians manually
            positions = np.array([g.position for g in gaussians])
            colors = np.array([g.color for g in gaussians])
            sizes = np.array([np.mean(g.scale) * 100 for g in gaussians])
            
            if len(positions) > 0:
                visualizer.ax.scatter(
                    positions[:, 0],
                    positions[:, 1],
                    positions[:, 2],
                    c=colors,
                    s=sizes,
                    alpha=0.6
                )
            
            # Set camera view
            visualizer.ax.view_init(elev=20, azim=45)
            
            render_time = time.time() - start_time
            
            # Save figure
            output_path = self.output_dir / f"{scene_name}_legacy.png"
            plt.savefig(output_path, dpi=150, bbox_inches='tight')
            plt.close(visualizer.fig)
            
            result = {
                'status': 'passed',
                'render_time': render_time,
                'output_path': str(output_path)
            }
            
            print(f"  ✓ Legacy mode passed")
            print(f"    - Render time: {render_time:.3f}s")
            
            return result
            
        except Exception as e:
            print(f"  ✗ Legacy mode failed: {e}")
            return {
                'status': 'failed',
                'error': str(e)
            }
    
    def _test_numba_mode(self, gaussians: List[Gaussian3D], 
                        camera: Camera, width: int, height: int,
                        scene_name: str) -> Dict:
        """Test Numba optimized rendering"""
        try:
            start_time = time.time()
            
            # Create JIT renderer
            renderer = TileBasedRendererJIT(width, height, tile_size=16)
            
            # Render
            image = renderer.render(gaussians, camera)
            
            render_time = time.time() - start_time
            
            # Validate output
            assert image.shape == (height, width, 3), \
                f"Invalid image shape: {image.shape}"
            assert np.all(image >= 0) and np.all(image <= 1), \
                "Image values out of range [0, 1]"
            
            # Save image
            output_path = self.output_dir / f"{scene_name}_numba.png"
            plt.imsave(output_path, image)
            
            # Compute statistics
            stats = self._compute_image_stats(image)
            
            result = {
                'status': 'passed',
                'render_time': render_time,
                'image': image,
                'output_path': str(output_path),
                'stats': stats
            }
            
            print(f"  ✓ Numba mode passed")
            print(f"    - Render time: {render_time:.3f}s")
            print(f"    - Mean intensity: {stats['mean']:.3f}")
            print(f"    - Speedup: {render_time:.3f}s")
            
            return result
            
        except Exception as e:
            print(f"  ✗ Numba mode failed: {e}")
            return {
                'status': 'failed',
                'error': str(e),
                'image': None
            }
    
    def _verify_numba_consistency(self, image_realistic: np.ndarray,
                                  image_numba: np.ndarray,
                                  scene_name: str) -> Dict:
        """Verify that Numba optimization produces consistent results"""
        try:
            # Compute difference
            diff = np.abs(image_realistic - image_numba)
            max_diff = np.max(diff)
            mean_diff = np.mean(diff)
            
            # Compute relative error
            epsilon = 1e-8
            relative_error = np.mean(diff / (np.abs(image_realistic) + epsilon))
            
            # Check consistency (allow small numerical differences)
            tolerance = 1e-3  # 0.1% difference allowed
            is_consistent = max_diff < tolerance
            
            # Save difference visualization
            diff_vis = np.clip(diff * 10, 0, 1)  # Amplify for visibility
            output_path = self.output_dir / f"{scene_name}_diff.png"
            plt.imsave(output_path, diff_vis)
            
            result = {
                'status': 'passed' if is_consistent else 'warning',
                'max_diff': float(max_diff),
                'mean_diff': float(mean_diff),
                'relative_error': float(relative_error),
                'is_consistent': is_consistent,
                'diff_image_path': str(output_path)
            }
            
            if is_consistent:
                print(f"  ✓ Numba consistency verified")
                print(f"    - Max difference: {max_diff:.6f}")
                print(f"    - Mean difference: {mean_diff:.6f}")
            else:
                print(f"  ⚠ Numba consistency warning")
                print(f"    - Max difference: {max_diff:.6f} (tolerance: {tolerance})")
                print(f"    - This may indicate numerical precision differences")
            
            return result
            
        except Exception as e:
            print(f"  ✗ Consistency check failed: {e}")
            return {
                'status': 'failed',
                'error': str(e)
            }
    
    def _compute_image_stats(self, image: np.ndarray) -> Dict:
        """Compute statistics for an image"""
        return {
            'mean': float(np.mean(image)),
            'std': float(np.std(image)),
            'min': float(np.min(image)),
            'max': float(np.max(image)),
            'non_zero_ratio': float(np.sum(image > 0) / image.size)
        }
    
    def _generate_comparison_visualization(self, results: Dict, scene_name: str):
        """Generate side-by-side comparison visualization"""
        try:
            # Determine how many images we have
            images = []
            titles = []
            
            if results['tests']['realistic']['status'] == 'passed':
                images.append(results['tests']['realistic']['image'])
                titles.append('Realistic Mode')
            
            if NUMBA_AVAILABLE and results['tests']['numba']['status'] == 'passed':
                images.append(results['tests']['numba']['image'])
                titles.append('Numba Optimized')
            
            if len(images) < 2:
                return  # Not enough images to compare
            
            # Create comparison figure
            fig, axes = plt.subplots(1, len(images), figsize=(6*len(images), 5))
            if len(images) == 1:
                axes = [axes]
            
            for ax, img, title in zip(axes, images, titles):
                ax.imshow(img)
                ax.set_title(title, fontsize=12, fontweight='bold')
                ax.axis('off')
            
            plt.suptitle(f'Rendering Comparison: {scene_name}', 
                        fontsize=14, fontweight='bold')
            plt.tight_layout()
            
            # Save comparison
            output_path = self.output_dir / f"{scene_name}_comparison.png"
            plt.savefig(output_path, dpi=150, bbox_inches='tight')
            plt.close(fig)
            
            print(f"  ✓ Comparison visualization saved: {output_path}")
            
        except Exception as e:
            print(f"  ⚠ Could not generate comparison: {e}")
    
    def generate_summary_report(self):
        """Generate a summary report of all tests"""
        print(f"\n{'='*60}")
        print("RENDERING QUALITY TEST SUMMARY")
        print(f"{'='*60}\n")
        
        total_tests = len(self.test_results)
        passed_tests = sum(1 for r in self.test_results 
                          if all(t.get('status') == 'passed' 
                                for t in r['tests'].values() 
                                if t.get('status') != 'skipped'))
        
        print(f"Total Scenes Tested: {total_tests}")
        print(f"Passed: {passed_tests}/{total_tests}")
        print(f"\nOutput Directory: {self.output_dir}")
        print(f"\nDetailed Results:")
        print("-" * 60)
        
        for result in self.test_results:
            print(f"\nScene: {result['name']}")
            print(f"  Gaussians: {result['num_gaussians']}")
            print(f"  Resolution: {result['resolution']}")
            
            for test_name, test_result in result['tests'].items():
                status = test_result.get('status', 'unknown')
                if status == 'passed':
                    symbol = '✓'
                elif status == 'warning':
                    symbol = '⚠'
                elif status == 'skipped':
                    symbol = '○'
                else:
                    symbol = '✗'
                
                print(f"    {symbol} {test_name}: {status}")
                
                if 'render_time' in test_result:
                    print(f"       Time: {test_result['render_time']:.3f}s")
                if 'error' in test_result:
                    print(f"       Error: {test_result['error']}")
        
        print(f"\n{'='*60}\n")


def create_test_scenes() -> List[Tuple[str, List[Gaussian3D], Camera]]:
    """Create various test scenes"""
    scenes = []
    
    # Scene 1: Simple sphere
    print("Creating test scene 1: Single Sphere...")
    sphere_gaussians = [
        Gaussian3D(
            position=np.array([0.0, 0.0, 0.0]),
            scale=np.array([0.5, 0.5, 0.5]),
            rotation=np.array([1.0, 0.0, 0.0, 0.0]),
            color=np.array([1.0, 0.0, 0.0]),
            opacity=0.9
        )
    ]
    sphere_camera = Camera(
        position=np.array([0.0, 0.0, 3.0]),
        target=np.array([0.0, 0.0, 0.0]),
        up=np.array([0.0, 1.0, 0.0]),
        fov=60.0,
        aspect_ratio=4/3
    )
    scenes.append(("single_sphere", sphere_gaussians, sphere_camera))
    
    # Scene 2: Multiple gaussians
    print("Creating test scene 2: Multiple Gaussians...")
    multi_gaussians = []
    colors = [
        [1.0, 0.0, 0.0],  # Red
        [0.0, 1.0, 0.0],  # Green
        [0.0, 0.0, 1.0],  # Blue
        [1.0, 1.0, 0.0],  # Yellow
    ]
    positions = [
        [-1.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 1.0, 0.0],
    ]
    for pos, col in zip(positions, colors):
        multi_gaussians.append(Gaussian3D(
            position=np.array(pos),
            scale=np.array([0.3, 0.3, 0.3]),
            rotation=np.array([1.0, 0.0, 0.0, 0.0]),
            color=np.array(col),
            opacity=0.8
        ))
    multi_camera = Camera(
        position=np.array([0.0, 0.0, 4.0]),
        target=np.array([0.0, 0.0, 0.0]),
        up=np.array([0.0, 1.0, 0.0]),
        fov=60.0,
        aspect_ratio=4/3
    )
    scenes.append(("multiple_gaussians", multi_gaussians, multi_camera))
    
    # Scene 3: Load from PLY if available
    try:
        print("Creating test scene 3: From PLY file...")
        loader = PLYLoader()
        ply_gaussians = loader.load_and_initialize("example_sphere.ply")
        ply_camera = Camera(
            position=np.array([0.0, 0.0, 5.0]),
            target=np.array([0.0, 0.0, 0.0]),
            up=np.array([0.0, 1.0, 0.0]),
            fov=60.0,
            aspect_ratio=4/3
        )
        scenes.append(("ply_sphere", ply_gaussians, ply_camera))
    except Exception as e:
        print(f"  Could not load PLY scene: {e}")
    
    return scenes


def main():
    """Main test execution"""
    print("="*60)
    print("MANUAL RENDERING QUALITY TEST SUITE")
    print("Task 14.3: 手动测试渲染质量")
    print("="*60)
    
    # Create tester
    tester = RenderingQualityTester()
    
    # Create test scenes
    scenes = create_test_scenes()
    
    if not scenes:
        print("\n✗ No test scenes available!")
        return
    
    print(f"\nPrepared {len(scenes)} test scenes")
    
    # Test each scene
    for scene_name, gaussians, camera in scenes:
        result = tester.test_scene(scene_name, gaussians, camera)
        tester.test_results.append(result)
    
    # Generate summary
    tester.generate_summary_report()
    
    print("\n✓ Manual rendering quality tests complete!")
    print(f"  Check outputs in: {tester.output_dir}/")


if __name__ == "__main__":
    main()
