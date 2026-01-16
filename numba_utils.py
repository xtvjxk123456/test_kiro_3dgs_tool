"""
Numba Utilities Module

This module provides utilities for Numba JIT compilation, including version checking,
configuration, and fallback handling when Numba is not available.

Numba is used to accelerate performance-critical functions in the 3D Gaussian Splatting
renderer through Just-In-Time (JIT) compilation to native machine code.

Performance Benefits:
--------------------
- 10-100x speedup for numerical computations
- Automatic parallelization with prange
- No Python interpreter overhead
- SIMD vectorization

Usage:
------
Import decorators from this module instead of directly from numba:

    from numba_utils import jit, njit, prange
    
    @njit
    def my_fast_function(x):
        return x * 2

If Numba is not available, functions will run in pure Python mode (slower but functional).
"""

import sys
import warnings

# Try to import Numba
NUMBA_AVAILABLE = False
NUMBA_VERSION = None

try:
    import numba
    from numba import jit, njit, prange
    NUMBA_AVAILABLE = True
    NUMBA_VERSION = numba.__version__
    print(f"Numba {NUMBA_VERSION} loaded successfully - JIT compilation enabled")
except ImportError:
    warnings.warn(
        "Numba not available. Performance will be significantly reduced. "
        "Install numba with: pip install numba>=0.58.0",
        RuntimeWarning
    )
    
    # Define no-op decorators for fallback
    def jit(*args, **kwargs):
        """Fallback decorator when Numba is not available."""
        def decorator(func):
            return func
        # Handle both @jit and @jit(...) syntax
        if len(args) == 1 and callable(args[0]) and not kwargs:
            return args[0]
        return decorator
    
    def njit(*args, **kwargs):
        """Fallback decorator when Numba is not available."""
        def decorator(func):
            return func
        if len(args) == 1 and callable(args[0]) and not kwargs:
            return args[0]
        return decorator
    
    # Fallback for prange (just use regular range)
    prange = range


def check_numba_version(min_version="0.58.0"):
    """
    Check if Numba is available and meets minimum version requirement.
    
    Args:
        min_version: Minimum required Numba version (default: "0.58.0")
    
    Returns:
        bool: True if Numba is available and version is sufficient
    
    Example:
        >>> if check_numba_version("0.58.0"):
        ...     print("Numba is ready for use")
    """
    if not NUMBA_AVAILABLE:
        return False
    
    try:
        from packaging import version
        return version.parse(NUMBA_VERSION) >= version.parse(min_version)
    except ImportError:
        # If packaging is not available, just check if Numba is available
        return NUMBA_AVAILABLE


def get_numba_info():
    """
    Get information about Numba installation.
    
    Returns:
        dict: Dictionary with Numba information:
            - 'available': bool, whether Numba is available
            - 'version': str or None, Numba version
            - 'threading_layer': str or None, threading backend
            - 'num_threads': int or None, number of threads
    
    Example:
        >>> info = get_numba_info()
        >>> print(f"Numba available: {info['available']}")
        >>> print(f"Version: {info['version']}")
    """
    info = {
        'available': NUMBA_AVAILABLE,
        'version': NUMBA_VERSION,
        'threading_layer': None,
        'num_threads': None
    }
    
    if NUMBA_AVAILABLE:
        try:
            import numba
            # Get threading layer info
            info['threading_layer'] = numba.config.THREADING_LAYER
            info['num_threads'] = numba.config.NUMBA_NUM_THREADS
        except Exception:
            pass
    
    return info


def print_numba_info():
    """
    Print detailed information about Numba configuration.
    
    This is useful for debugging performance issues or checking if Numba
    is properly configured.
    
    Example:
        >>> print_numba_info()
        Numba Configuration:
        - Available: True
        - Version: 0.58.0
        - Threading Layer: tbb
        - Number of Threads: 8
    """
    info = get_numba_info()
    
    print("Numba Configuration:")
    print(f"- Available: {info['available']}")
    print(f"- Version: {info['version']}")
    
    if info['available']:
        print(f"- Threading Layer: {info['threading_layer']}")
        print(f"- Number of Threads: {info['num_threads']}")
    else:
        print("- Status: Not installed or import failed")
        print("- Install with: pip install numba>=0.58.0")


# Troubleshooting Guide
TROUBLESHOOTING_GUIDE = """
Numba Troubleshooting Guide
===========================

If you encounter issues with Numba:

1. Installation Issues:
   - Install: pip install numba>=0.58.0
   - Update: pip install --upgrade numba
   - Check: python -c "import numba; print(numba.__version__)"

2. Performance Issues:
   - First call is slow (compilation time) - this is normal
   - Subsequent calls should be much faster
   - Use @njit(cache=True) to cache compiled functions

3. Compilation Errors:
   - Ensure functions only use NumPy operations
   - Avoid Python objects (lists, dicts) inside JIT functions
   - Use NumPy arrays instead of Python lists
   - Check Numba documentation for supported operations

4. Threading Issues:
   - Set threading layer: export NUMBA_THREADING_LAYER=tbb
   - Set thread count: export NUMBA_NUM_THREADS=8
   - On Windows, use 'set' instead of 'export'

5. Debugging:
   - Disable JIT for debugging: export NUMBA_DISABLE_JIT=1
   - Enable warnings: export NUMBA_WARNINGS=1
   - Check compilation: export NUMBA_DEBUG=1

6. Common Errors:
   - "TypingError": Function uses unsupported Python features
   - "LoweringError": Numba can't generate code for operation
   - Solution: Simplify function or use pure NumPy operations

For more help, see: https://numba.readthedocs.io/
"""


def print_troubleshooting_guide():
    """Print the Numba troubleshooting guide."""
    print(TROUBLESHOOTING_GUIDE)


# Export commonly used items
__all__ = [
    'jit',
    'njit',
    'prange',
    'NUMBA_AVAILABLE',
    'NUMBA_VERSION',
    'check_numba_version',
    'get_numba_info',
    'print_numba_info',
    'print_troubleshooting_guide',
    'TROUBLESHOOTING_GUIDE'
]
