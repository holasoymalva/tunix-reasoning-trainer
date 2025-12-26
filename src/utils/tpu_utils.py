"""
TPU Utilities

Utilities for working with TPUs in JAX.
"""

import os
from typing import Dict, List, Optional
import jax


def get_tpu_info() -> Dict[str, any]:
    """Get information about available TPU devices.
    
    Returns:
        Dictionary with TPU information
    """
    devices = jax.devices()
    
    info = {
        "num_devices": len(devices),
        "device_kind": devices[0].device_kind if devices else "unknown",
        "platform": devices[0].platform if devices else "unknown",
        "devices": [str(d) for d in devices],
    }
    
    return info


def setup_tpu() -> None:
    """Setup TPU environment for training."""
    # Set JAX configuration for TPU
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    os.environ.setdefault("XLA_PYTHON_CLIENT_ALLOCATOR", "platform")
    
    # Print TPU info
    info = get_tpu_info()
    print(f"TPU Setup:")
    print(f"  Platform: {info['platform']}")
    print(f"  Device kind: {info['device_kind']}")
    print(f"  Number of devices: {info['num_devices']}")
    print(f"  Devices: {info['devices']}")


def get_device_count() -> int:
    """Get the number of available devices.
    
    Returns:
        Number of devices
    """
    return len(jax.devices())


def shard_batch(batch, num_devices: Optional[int] = None):
    """Shard a batch across devices.
    
    Args:
        batch: Batch to shard
        num_devices: Number of devices (defaults to all available)
        
    Returns:
        Sharded batch
    """
    if num_devices is None:
        num_devices = get_device_count()
    
    # Reshape batch for sharding
    # Assumes first dimension is batch size
    import jax.numpy as jnp
    
    if isinstance(batch, dict):
        return {k: shard_batch(v, num_devices) for k, v in batch.items()}
    
    # Reshape to (num_devices, per_device_batch_size, ...)
    batch_size = batch.shape[0]
    per_device_batch_size = batch_size // num_devices
    
    new_shape = (num_devices, per_device_batch_size) + batch.shape[1:]
    return batch.reshape(new_shape)


def check_tpu_available() -> bool:
    """Check if TPU is available.
    
    Returns:
        True if TPU is available, False otherwise
    """
    devices = jax.devices()
    if not devices:
        return False
    
    return devices[0].platform == "tpu"


def print_device_memory():
    """Print memory usage for each device."""
    try:
        from jax.lib import xla_bridge
        
        backend = xla_bridge.get_backend()
        
        print("\nDevice Memory Usage:")
        for i, device in enumerate(jax.devices()):
            # Note: This is a simplified version
            # Actual memory tracking may require additional libraries
            print(f"  Device {i} ({device}): Memory tracking not available in JAX")
            print(f"    Use system monitoring tools for detailed memory usage")
    except Exception as e:
        print(f"Could not get memory info: {e}")


# Example usage
if __name__ == "__main__":
    print("TPU Utilities Test")
    print("=" * 50)
    
    # Setup TPU
    setup_tpu()
    
    # Check availability
    print(f"\nTPU Available: {check_tpu_available()}")
    
    # Get device count
    print(f"Device Count: {get_device_count()}")
    
    # Print memory (if available)
    print_device_memory()
    
    # Test batch sharding
    import jax.numpy as jnp
    
    batch = jnp.ones((16, 128))  # 16 examples, 128 features
    print(f"\nOriginal batch shape: {batch.shape}")
    
    if get_device_count() > 1:
        sharded = shard_batch(batch)
        print(f"Sharded batch shape: {sharded.shape}")
    else:
        print("Only 1 device available, skipping sharding test")
