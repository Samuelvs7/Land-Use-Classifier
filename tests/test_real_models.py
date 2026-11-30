"""Checks against the real trained checkpoints in checkpoints/.

Skipped automatically when the checkpoints are not present (they are not in git).
"""

import io
import os

import pytest
from PIL import Image

from backend.app import create_app
from backend.config import Config

ARCHS = ('resnet50', 'efficientnet_b0', 'vit_b_16')

pytestmark = pytest.mark.skipif(
    not all(os.path.isfile(os.path.join(Config.CHECKPOINT_DIR, f'{a}_best.pt')) for a in ARCHS),
    reason='Real checkpoints not found in checkpoints/',
)

SAMPLES = os.path.join(os.path.dirname(__file__), '..', 'frontend', 'public', 'samples')


@pytest.fixture(scope='module')
def real_client():
    return create_app({'TESTING': True}).test_client()


def test_all_real_models_load(real_client):
    body = real_client.get('/api/health').get_json()
    assert body['status'] == 'ready'
    assert body['models_loaded'] == 3


@pytest.mark.parametrize('model', ARCHS)
def test_real_models_classify_sample_tiles(real_client, model):
    """The sample tiles come from the dataset, so nearly all should be correct."""
    names = sorted(f[:-4] for f in os.listdir(SAMPLES) if f.endswith('.jpg'))
    correct = 0
    for name in names:
        buf = io.BytesIO()
        Image.open(os.path.join(SAMPLES, f'{name}.jpg')).save(buf, format='PNG')
        res = real_client.post('/api/predict', data={
            'file': (io.BytesIO(buf.getvalue()), f'{name}.png'), 'model': model,
        }, content_type='multipart/form-data')
        assert res.status_code == 200
        correct += res.get_json()['predicted_class'] == name
    assert correct >= len(names) * 0.8, f'{model}: {correct}/{len(names)} correct'
