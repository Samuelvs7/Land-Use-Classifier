"""Runtime configuration, read from environment variables.

Every path defaults to the standard project layout, so local development needs
no configuration at all. Override with environment variables in production.
"""

import os

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))


def _path(env_name, default):
    return os.path.abspath(os.environ.get(env_name, default))


def _int(env_name, default):
    try:
        return int(os.environ.get(env_name, default))
    except ValueError:
        return default


def _list(env_name):
    raw = os.environ.get(env_name, '')
    return [item.strip() for item in raw.split(',') if item.strip()]


class Config:
    # Where trained checkpoints (<arch>_best.pt) live.
    CHECKPOINT_DIR = _path('AEROCLASSIFY_CHECKPOINT_DIR', os.path.join(PROJECT_ROOT, 'checkpoints'))
    # Evaluation outputs written by the notebooks (plots, metrics, Grad-CAM figures).
    RESULTS_DIR = _path('AEROCLASSIFY_RESULTS_DIR', os.path.join(PROJECT_ROOT, 'results'))
    # UC Merced dataset root (the folder that contains Images/). Optional.
    DATASET_ROOT = _path('AEROCLASSIFY_DATASET_ROOT', os.path.join(PROJECT_ROOT, '..', 'UCMerced_LandUse'))
    # Built React app served at "/".
    FRONTEND_DIST = _path('AEROCLASSIFY_FRONTEND_DIST', os.path.join(PROJECT_ROOT, 'frontend', 'dist'))

    # Subset of models to load, e.g. "resnet50,efficientnet_b0" on low-memory hosts.
    # Empty means all supported models.
    MODELS = _list('AEROCLASSIFY_MODELS')
    # Force a device ("cpu" or "cuda"); empty means auto-detect.
    DEVICE = os.environ.get('AEROCLASSIFY_DEVICE', '').strip() or None

    MAX_UPLOAD_MB = _int('AEROCLASSIFY_MAX_UPLOAD_MB', 10)
    MAX_CONTENT_LENGTH = MAX_UPLOAD_MB * 1024 * 1024

    # Cross-origin access is off by default: in development the Vite proxy is
    # used and in production Flask serves the frontend from the same origin.
    CORS_ORIGINS = _list('AEROCLASSIFY_CORS_ORIGINS')

    LOG_LEVEL = os.environ.get('AEROCLASSIFY_LOG_LEVEL', 'INFO').upper()
    HOST = os.environ.get('AEROCLASSIFY_HOST', '127.0.0.1')
    PORT = _int('AEROCLASSIFY_PORT', 5000)
    THREADS = _int('AEROCLASSIFY_THREADS', 4)
