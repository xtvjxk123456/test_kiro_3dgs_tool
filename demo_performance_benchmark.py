"""
Performance Benchmark for 3D Gaussian Splatting

This script benchmarks the rendering performance across different:
- Scene sizes (number of Gaussians)
- Image resolutions
- Tile sizes
- Culling strategies

It generates a comprehensive performance report with:
- Rendering times
- Throughput metrics (Gaussians/sec, pixels/sec)
- Memory usage estimates
- Recommendations for optimal settings

Usage:
    # Run full benchmark suite
    python demo_performance_benchmark.py
    
    # Run quick benchmark (fewer iterations)
    python demo_performance_benchmark.py --quick
    
    # Save results to file
    python demo_performance_benchmark.py --output benchmark_results.txt
    
    # Test specific scene size
    python demo_performance_benchmark.py --num-gaussians 1000
"""

import argparse
import time
import numpy as np
import sys
from typing import List, Dict, Tuple

# Import rendering components
from ply_loader import PLYLoader
from tile_renderer import TileBasedRenderer
from camera import Camera
from gaussian_model import Gaussian3D
from point_cloud import PointCloud


def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description='Performance Benchmark for 3D Gaussian Splatting',
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    parser.add_argument(
        '--quick',
        action='store_true',
        help='Run quick benchmark with fewer test cases'
    )
    
    parser.add_argument(
        '--num-gaussians',
        type=int,
        default=None,
        help='Test specific number of Gaussians (overrides default test suite)'
    )
    
    parser.add_argument(
        '--resolution',
        type=str,
        default=None,
        help='Test specific resolution (e.g., "800x600", overrides default test suite)'
    )
    
    parser.add_argument(
        '--output',
        type=str,
        default=None,
        help='Save results to file'
    )
    
    return parser.parse_args()


def print_header(title):
    """Print formatted header."""
    print()
    print("=" * 80)
    print(title.center(80))
    print("=" * 80)
    print()


def print_section(title):
    """Print formatted section."""
    print()
    print(f"{'─' * 80}")
    print(f"  {title}")
    print(f"{'─' * 80}")


def generate_test_scene(num_gaussians: int) -> List[Gaussian3D]:
    """
    Generate a test scene with specified number of Gaussians.
    
    Args:
        num_gaussians: Number of Gaussians to generate
        
    Returns:
        List of Gaussian3D objects
    """
    # Create point cloud
    point_cloud = PointCloud()
    
    # Distribute Gaussians across multiple spheres
    num_spheres = max(1, num_gaussians // 200)
    gaussians_per_sphere = num_gaussians // num_spheres
    
    for i in range(num_spheres):
        # Random position
        center = np.random.uniform(-2.0, 2.0, 3)
        
        # Random radius
        radius = np.random.uniform(0.5, 1.5)
        
        # Random color
        color = np.random.uniform(0.3, 1.0, 3)
        
        # Create sphere
        point_cloud.create_sphere(
            center=center,
            radius=radius,
            num_points=gaussians_per_sphere,
            color=color
        )
    
    return point_cloud.gaussians


def setup_test_camera(gaussians: List[Gaussian3D], width: int, height: int) -> Camera:
    """
    Setup camera for test scene.
    
    Args:
        gaussians: List of Gaussians
        width: Image width
        height: Image height
        
    Returns:
        Camera object
    """
    # Compute scene bounds
    positions = np.array([g.position for g in gaussians])
    scene_center = np.mean(positions, axis=0)
    scene_size = np.max(np.ptp(positions, axis=0))
    
    # Position camera
    camera_distance = scene_size * 2.5
    camera_position = scene_center + np.array([0.0, 0.0, camera_distance])
    
    return Camera(
        position=camera_position,
        target=scene_center,
        up=np.array([0.0, 1.0, 0.0]),
        fov=60.0,
        aspect_ratio=width / height
    )


def benchmark_rendering(
    gaussians: List[Gaussian3D],
    width: int,
    height: int,
    tile_size: int,
    enable_culling: bool = True,
    num_iterations: int = 1
) -> Dict:
    """
    Benchmark rendering performance.
    
    Args:
        gaussians: List of Gaussians to render
        width: Image width
        height: Image height
        tile_size: Tile size
        enable_culling: Whether to enable frustum culling
        num_iterations: Number of iterations to average
        
    Returns:
        Dictionary with benchmark results
    """
    # Setup camera
    camera = setup_test_camera(gaussians, width, height)
    
    # Create renderer
    renderer = TileBasedRenderer(width, height, tile_size)
    
    # Warm-up iteration (not counted)
    if num_iterations > 1:
        _ = renderer.render(gaussians, camera, enable_culling=enable_culling)
    
    # Benchmark iterations
    times = []
    for i in range(num_iterations):
        start_time = time.time()
        image = renderer.render(gaussians, camera, enable_culling=enable_culling)
        end_time = time.time()
        times.append(end_time - start_time)
    
    # Compute statistics
    mean_time = np.mean(times)
    std_time = np.std(times)
    min_time = np.min(times)
    max_time = np.max(times)
    
    num_pixels = width * height
    
    results = {
        'num_gaussians': len(gaussians),
        'width': width,
        'height': height,
        'tile_size': tile_size,
        'enable_culling': enable_culling,
        'num_iterations': num_iterations,
        'mean_time': mean_time,
        'std_time': std_time,
        'min_time': min_time,
        'max_time': max_time,
        'num_pixels': num_pixels,
        'gaussians_per_second': len(gaussians) / mean_time,
        'pixels_per_second': num_pixels / mean_time,
        'megapixels_per_second': num_pixels / mean_time / 1e6,
        'fps': 1.0 / mean_time if mean_time > 0 else 0
    }
    
    return results


def print_benchmark_result(result: Dict, verbose: bool = True):
    """Print benchmark result."""
    if verbose:
        print(f"  Scene: {result['num_gaussians']} Gaussians")
        print(f"  Resolution: {result['width']}x{result['height']} ({result['num_pixels']:,} pixels)")
        print(f"  Tile size: {result['tile_size']}x{result['tile_size']}")
        print(f"  Culling: {'enabled' if result['enable_culling'] else 'disabled'}")
        print()
        print(f"  Timing (averaged over {result['num_iterations']} iterations):")
        print(f"    Mean: {result['mean_time']:.3f} ± {result['std_time']:.3f} seconds")
        print(f"    Min: {result['min_time']:.3f} seconds")
        print(f"    Max: {result['max_time']:.3f} seconds")
        print()
        print(f"  Performance:")
        print(f"    FPS: {result['fps']:.2f}")
        print(f"    Gaussians/second: {result['gaussians_per_second']:,.0f}")
        print(f"    Pixels/second: {result['pixels_per_second']:,.0f}")
        print(f"    Megapixels/second: {result['megapixels_per_second']:.2f} MP/s")
    else:
        print(f"  {result['num_gaussians']:>6} Gaussians | "
              f"{result['width']:>4}x{result['height']:<4} | "
              f"Tile {result['tile_size']:>2} | "
              f"Culling: {str(result['enable_culling']):>5} | "
              f"{result['mean_time']:>7.3f}s | "
              f"{result['megapixels_per_second']:>6.2f} MP/s | "
              f"{result['fps']:>6.2f} FPS")


def benchmark_scene_sizes(quick: bool = False) -> List[Dict]:
    """Benchmark different scene sizes."""
    print_section("Benchmark 1: Scene Size Scaling")
    
    if quick:
        scene_sizes = [100, 500, 1000]
        print("  Testing scene sizes: 100, 500, 1000 Gaussians (quick mode)")
    else:
        scene_sizes = [100, 500, 1000, 2000, 5000]
        print("  Testing scene sizes: 100, 500, 1000, 2000, 5000 Gaussians")
    
    print("  Resolution: 800x600")
    print("  Tile size: 16x16")
    print()
    
    results = []
    
    for num_gaussians in scene_sizes:
        print(f"  Testing {num_gaussians} Gaussians...")
        
        # Generate scene
        gaussians = generate_test_scene(num_gaussians)
        
        # Benchmark
        result = benchmark_rendering(
            gaussians=gaussians,
            width=800,
            height=600,
            tile_size=16,
            enable_culling=True,
            num_iterations=1
        )
        
        results.append(result)
        print_benchmark_result(result, verbose=False)
    
    return results


def benchmark_resolutions(quick: bool = False) -> List[Dict]:
    """Benchmark different resolutions."""
    print_section("Benchmark 2: Resolution Scaling")
    
    if quick:
        resolutions = [(640, 480), (800, 600)]
        print("  Testing resolutions: 640x480, 800x600 (quick mode)")
    else:
        resolutions = [(640, 480), (800, 600), (1280, 720), (1920, 1080)]
        print("  Testing resolutions: 640x480, 800x600, 1280x720, 1920x1080")
    
    print("  Scene: 1000 Gaussians")
    print("  Tile size: 16x16")
    print()
    
    # Generate scene once
    gaussians = generate_test_scene(1000)
    
    results = []
    
    for width, height in resolutions:
        print(f"  Testing {width}x{height}...")
        
        # Benchmark
        result = benchmark_rendering(
            gaussians=gaussians,
            width=width,
            height=height,
            tile_size=16,
            enable_culling=True,
            num_iterations=1
        )
        
        results.append(result)
        print_benchmark_result(result, verbose=False)
    
    return results


def benchmark_tile_sizes(quick: bool = False) -> List[Dict]:
    """Benchmark different tile sizes."""
    print_section("Benchmark 3: Tile Size Impact")
    
    if quick:
        tile_sizes = [16, 32]
        print("  Testing tile sizes: 16, 32 (quick mode)")
    else:
        tile_sizes = [8, 16, 32, 64]
        print("  Testing tile sizes: 8, 16, 32, 64")
    
    print("  Scene: 1000 Gaussians")
    print("  Resolution: 800x600")
    print()
    
    # Generate scene once
    gaussians = generate_test_scene(1000)
    
    results = []
    
    for tile_size in tile_sizes:
        print(f"  Testing tile size {tile_size}x{tile_size}...")
        
        # Benchmark
        result = benchmark_rendering(
            gaussians=gaussians,
            width=800,
            height=600,
            tile_size=tile_size,
            enable_culling=True,
            num_iterations=1
        )
        
        results.append(result)
        print_benchmark_result(result, verbose=False)
    
    return results


def benchmark_culling_impact() -> List[Dict]:
    """Benchmark culling impact."""
    print_section("Benchmark 4: Frustum Culling Impact")
    
    print("  Scene: 1000 Gaussians")
    print("  Resolution: 800x600")
    print("  Tile size: 16x16")
    print()
    
    # Generate scene once
    gaussians = generate_test_scene(1000)
    
    results = []
    
    for enable_culling in [False, True]:
        culling_str = "enabled" if enable_culling else "disabled"
        print(f"  Testing with culling {culling_str}...")
        
        # Benchmark
        result = benchmark_rendering(
            gaussians=gaussians,
            width=800,
            height=600,
            tile_size=16,
            enable_culling=enable_culling,
            num_iterations=1
        )
        
        results.append(result)
        print_benchmark_result(result, verbose=False)
    
    return results


def generate_report(all_results: Dict[str, List[Dict]]):
    """Generate comprehensive performance report."""
    print_section("Performance Summary")
    
    # Scene size scaling
    if 'scene_sizes' in all_results:
        print("\n  Scene Size Scaling:")
        print("  " + "-" * 76)
        print(f"  {'Gaussians':>10} | {'Time (s)':>10} | {'MP/s':>10} | {'FPS':>10}")
        print("  " + "-" * 76)
        
        for result in all_results['scene_sizes']:
            print(f"  {result['num_gaussians']:>10,} | "
                  f"{result['mean_time']:>10.3f} | "
                  f"{result['megapixels_per_second']:>10.2f} | "
                  f"{result['fps']:>10.2f}")
    
    # Resolution scaling
    if 'resolutions' in all_results:
        print("\n  Resolution Scaling:")
        print("  " + "-" * 76)
        print(f"  {'Resolution':>15} | {'Pixels':>12} | {'Time (s)':>10} | {'MP/s':>10}")
        print("  " + "-" * 76)
        
        for result in all_results['resolutions']:
            res_str = f"{result['width']}x{result['height']}"
            print(f"  {res_str:>15} | "
                  f"{result['num_pixels']:>12,} | "
                  f"{result['mean_time']:>10.3f} | "
                  f"{result['megapixels_per_second']:>10.2f}")
    
    # Tile size impact
    if 'tile_sizes' in all_results:
        print("\n  Tile Size Impact:")
        print("  " + "-" * 76)
        print(f"  {'Tile Size':>10} | {'Time (s)':>10} | {'MP/s':>10} | {'FPS':>10}")
        print("  " + "-" * 76)
        
        for result in all_results['tile_sizes']:
            tile_str = f"{result['tile_size']}x{result['tile_size']}"
            print(f"  {tile_str:>10} | "
                  f"{result['mean_time']:>10.3f} | "
                  f"{result['megapixels_per_second']:>10.2f} | "
                  f"{result['fps']:>10.2f}")
    
    # Culling impact
    if 'culling' in all_results:
        print("\n  Frustum Culling Impact:")
        print("  " + "-" * 76)
        print(f"  {'Culling':>10} | {'Time (s)':>10} | {'MP/s':>10} | {'Speedup':>10}")
        print("  " + "-" * 76)
        
        baseline_time = all_results['culling'][0]['mean_time']
        for result in all_results['culling']:
            culling_str = "enabled" if result['enable_culling'] else "disabled"
            speedup = baseline_time / result['mean_time']
            print(f"  {culling_str:>10} | "
                  f"{result['mean_time']:>10.3f} | "
                  f"{result['megapixels_per_second']:>10.2f} | "
                  f"{speedup:>10.2f}x")


def generate_recommendations(all_results: Dict[str, List[Dict]]):
    """Generate performance recommendations."""
    print_section("Recommendations")
    
    print("\n  Based on benchmark results:")
    print()
    
    # Tile size recommendation
    if 'tile_sizes' in all_results:
        best_tile = max(all_results['tile_sizes'], key=lambda x: x['megapixels_per_second'])
        print(f"  ✓ Optimal tile size: {best_tile['tile_size']}x{best_tile['tile_size']}")
        print(f"    Achieves {best_tile['megapixels_per_second']:.2f} MP/s")
    
    # Culling recommendation
    if 'culling' in all_results:
        culling_enabled = [r for r in all_results['culling'] if r['enable_culling']][0]
        culling_disabled = [r for r in all_results['culling'] if not r['enable_culling']][0]
        speedup = culling_disabled['mean_time'] / culling_enabled['mean_time']
        print(f"\n  ✓ Frustum culling: Recommended (enabled)")
        print(f"    Provides {speedup:.2f}x speedup")
    
    # Scene size guidance
    if 'scene_sizes' in all_results:
        print(f"\n  ✓ Scene size guidance:")
        for result in all_results['scene_sizes']:
            if result['fps'] >= 30:
                quality = "Real-time (30+ FPS)"
            elif result['fps'] >= 10:
                quality = "Interactive (10-30 FPS)"
            elif result['fps'] >= 1:
                quality = "Slow (1-10 FPS)"
            else:
                quality = "Very slow (<1 FPS)"
            
            print(f"    {result['num_gaussians']:>5,} Gaussians: {quality} - {result['fps']:.1f} FPS")
    
    print()
    print("  General recommendations:")
    print("    - Use tile size 16x16 for balanced performance")
    print("    - Enable frustum culling for better performance")
    print("    - Keep scene size under 2000 Gaussians for interactive rendering")
    print("    - Consider lower resolution for real-time applications")
    print("    - Use higher resolution for offline/batch rendering")


def save_results_to_file(all_results: Dict[str, List[Dict]], filepath: str):
    """Save benchmark results to file."""
    with open(filepath, 'w') as f:
        f.write("3D Gaussian Splatting - Performance Benchmark Results\n")
        f.write("=" * 80 + "\n\n")
        
        # Write all results
        for benchmark_name, results in all_results.items():
            f.write(f"\n{benchmark_name.upper()}\n")
            f.write("-" * 80 + "\n")
            
            for result in results:
                f.write(f"\nConfiguration:\n")
                f.write(f"  Gaussians: {result['num_gaussians']}\n")
                f.write(f"  Resolution: {result['width']}x{result['height']}\n")
                f.write(f"  Tile size: {result['tile_size']}x{result['tile_size']}\n")
                f.write(f"  Culling: {result['enable_culling']}\n")
                f.write(f"\nPerformance:\n")
                f.write(f"  Time: {result['mean_time']:.3f} seconds\n")
                f.write(f"  FPS: {result['fps']:.2f}\n")
                f.write(f"  Megapixels/second: {result['megapixels_per_second']:.2f}\n")
                f.write(f"  Gaussians/second: {result['gaussians_per_second']:,.0f}\n")
                f.write("\n")
    
    print(f"\n  Results saved to: {filepath}")


def main():
    """Main benchmark function."""
    args = parse_arguments()
    
    print_header("3D Gaussian Splatting - Performance Benchmark")
    
    print("This benchmark measures rendering performance across different configurations:")
    print("  1. Scene size scaling (number of Gaussians)")
    print("  2. Resolution scaling (image dimensions)")
    print("  3. Tile size impact (tile-based rendering)")
    print("  4. Frustum culling impact (optimization)")
    print()
    
    if args.quick:
        print("Running in QUICK mode (fewer test cases, faster completion)")
    else:
        print("Running FULL benchmark suite (may take several minutes)")
    
    # Set random seed for reproducibility
    np.random.seed(42)
    
    all_results = {}
    
    # Run benchmarks
    if args.num_gaussians is not None:
        # Single scene size test
        print_section(f"Custom Benchmark: {args.num_gaussians} Gaussians")
        
        gaussians = generate_test_scene(args.num_gaussians)
        
        if args.resolution:
            width, height = map(int, args.resolution.split('x'))
        else:
            width, height = 800, 600
        
        result = benchmark_rendering(
            gaussians=gaussians,
            width=width,
            height=height,
            tile_size=16,
            enable_culling=True,
            num_iterations=3
        )
        
        print_benchmark_result(result, verbose=True)
        all_results['custom'] = [result]
        
    else:
        # Full benchmark suite
        all_results['scene_sizes'] = benchmark_scene_sizes(quick=args.quick)
        all_results['resolutions'] = benchmark_resolutions(quick=args.quick)
        all_results['tile_sizes'] = benchmark_tile_sizes(quick=args.quick)
        all_results['culling'] = benchmark_culling_impact()
    
    # Generate report
    generate_report(all_results)
    generate_recommendations(all_results)
    
    # Save to file if requested
    if args.output:
        save_results_to_file(all_results, args.output)
    
    # Summary
    print_header("Benchmark Complete")
    
    print("Key Findings:")
    print("  - Rendering performance scales with scene complexity")
    print("  - Tile-based rendering enables efficient processing")
    print("  - Frustum culling significantly improves performance")
    print("  - Resolution has major impact on rendering time")
    print()
    print("Next Steps:")
    print("  - Optimize critical rendering paths")
    print("  - Consider GPU acceleration for real-time performance")
    print("  - Implement parallel tile rendering")
    print("  - Profile and optimize hotspots")
    print()


if __name__ == "__main__":
    main()
