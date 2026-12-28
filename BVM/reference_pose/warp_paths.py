"""Windows path handling for the packaged Warp 1.10 CUDA subprocess only."""
import os


def _relative_name(path):
    """Return a narrow path only if it still names the same location."""
    if not path or str(path).isascii():
        return path
    try:
        relative = os.path.relpath(path)
    except ValueError:  # A custom runtime can be on another drive.
        return path
    if not relative.isascii():
        return path
    if os.path.normcase(os.path.abspath(relative)) != os.path.normcase(os.path.abspath(path)):
        return path
    return relative


def prepare_cuda():
    """Keep the real install and cache in place, even under a Cyrillic parent.

    worker.stage_process fixes this isolated process's cwd at the application
    directory. Its sibling runtime has ASCII subpaths. The bundled NVRTC and
    PTX writer take narrow names, while the Warp library and Python accept
    the absolute paths. Only adapt the two names handed to the compiler.
    """
    if os.name != "nt":
        return
    import warp as wp
    cache = wp.config.kernel_cache_dir
    if str(cache).isascii() and str(wp.__file__).isascii():
        return
    from warp._src import build
    build.warp_home = _relative_name(build.warp_home)
    # Warp expands its cache path to an absolute name during initialization.
    wp.init()
    wp.config.kernel_cache_dir = _relative_name(wp.config.kernel_cache_dir)
