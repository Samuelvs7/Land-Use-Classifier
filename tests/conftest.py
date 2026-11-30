"""Shared fixtures.

Most tests use checkpoints with *randomly initialised* weights written to a
temporary folder. They exercise the full request pipeline (decoding, inference,
Grad-CAM, JSON shape) without needing the real trained checkpoints, which are
not stored in git. Their predictions are meaningless and are never asserted.
Tests that need the real checkpoints live in test_real_models.py and skip when
checkpoints/ is missing.
"""

import io
import os
import sys

import pytest
import torch
from PIL import Image

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from backend.app import create_app  # noqa: E402
from backend.inference import SUPPORTED_ARCHS, ModelManager, create_model  # noqa: E402
from utils import CLASS_NAMES  # noqa: E402


@pytest.fixture(scope='session')
def random_checkpoint_dir(tmp_path_factory):
    folder = tmp_path_factory.mktemp('checkpoints')
    torch.manual_seed(0)
    for arch in SUPPORTED_ARCHS:
        model = create_model(arch, len(CLASS_NAMES))
        torch.save({
            'model_state_dict': model.state_dict(),
            'arch_name': arch,
            'class_names': CLASS_NAMES,
            'best_val_acc': {'resnet50': 0.5, 'efficientnet_b0': 0.4, 'vit_b_16': 0.6}[arch],
        }, folder / f'{arch}_best.pt')
    return str(folder)


@pytest.fixture(scope='session')
def loaded_manager(random_checkpoint_dir):
    return ModelManager(random_checkpoint_dir, device='cpu')


@pytest.fixture()
def client(loaded_manager, tmp_path):
    app = create_app({'TESTING': True, 'FRONTEND_DIST': str(tmp_path / 'no-dist')},
                     manager=loaded_manager)
    return app.test_client()


@pytest.fixture()
def empty_client(tmp_path):
    app = create_app({'TESTING': True, 'CHECKPOINT_DIR': str(tmp_path),
                      'FRONTEND_DIST': str(tmp_path / 'no-dist')})
    return app.test_client()


@pytest.fixture()
def make_image():
    """Factory returning encoded image bytes."""
    def _make(fmt='JPEG', size=(256, 256), mode='RGB'):
        img = Image.new(mode, size, color=(73, 109, 137) if mode == 'RGB' else 128)
        buf = io.BytesIO()
        img.save(buf, format=fmt)
        return buf.getvalue()
    return _make
