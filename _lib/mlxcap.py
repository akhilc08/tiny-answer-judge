"""Import first in every MLX job: caps MLX memory at 18 GB with a 2 GB cache."""
import mlx.core as mx
mx.set_memory_limit(18 * 1024**3)
mx.set_cache_limit(2 * 1024**3)
