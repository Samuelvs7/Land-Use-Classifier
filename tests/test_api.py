"""API tests that run without the real trained checkpoints."""

import io

import pytest

from backend.app import create_app
from backend.gradcam import get_target_layer


def post_image(client, data, filename='tile.jpg', **form):
    payload = {'file': (io.BytesIO(data), filename)}
    payload.update(form)
    return client.post('/api/predict', data=payload, content_type='multipart/form-data')


# ── Health & models ─────────────────────────────────────────────────────
def test_health_ready(client):
    res = client.get('/api/health')
    body = res.get_json()
    assert res.status_code == 200
    assert body['status'] == 'ready'
    assert body['app'] == 'running'
    assert body['models_loaded'] == body['models_expected'] == 3


def test_health_without_checkpoints_is_not_ready(empty_client):
    res = empty_client.get('/api/health')
    body = res.get_json()
    assert res.status_code == 503
    assert body['status'] == 'unavailable'
    assert body['app'] == 'running'
    assert body['models_loaded'] == 0


def test_health_degraded_when_some_models_missing(random_checkpoint_dir, tmp_path):
    import shutil
    folder = tmp_path / 'partial'
    folder.mkdir()
    shutil.copy(f'{random_checkpoint_dir}/efficientnet_b0_best.pt', folder)
    app = create_app({'TESTING': True, 'CHECKPOINT_DIR': str(folder),
                      'FRONTEND_DIST': str(tmp_path)})
    body = app.test_client().get('/api/health').get_json()
    assert body['status'] == 'degraded'
    assert body['models_loaded'] == 1 and body['default_model'] == 'efficientnet_b0'


def test_corrupt_checkpoint_is_reported_not_fatal(tmp_path):
    (tmp_path / 'resnet50_best.pt').write_bytes(b'not a checkpoint')
    app = create_app({'TESTING': True, 'CHECKPOINT_DIR': str(tmp_path),
                      'FRONTEND_DIST': str(tmp_path)})
    models = app.test_client().get('/api/models').get_json()['models']
    resnet = next(m for m in models if m['name'] == 'resnet50')
    assert resnet['available'] is False
    assert resnet['status'] == 'Checkpoint could not be loaded'


def test_pth_and_bare_state_dict_checkpoints_load(random_checkpoint_dir, tmp_path):
    import torch
    ckpt = torch.load(f'{random_checkpoint_dir}/efficientnet_b0_best.pt', weights_only=False)
    torch.save(ckpt, tmp_path / 'efficientnet_b0_best.pth')
    # Bare, DataParallel-style state dict for ResNet-50.
    res = torch.load(f'{random_checkpoint_dir}/resnet50_best.pt', weights_only=False)
    torch.save({f'module.{k}': v for k, v in res['model_state_dict'].items()},
               tmp_path / 'resnet50_best.pt')
    app = create_app({'TESTING': True, 'CHECKPOINT_DIR': str(tmp_path),
                      'FRONTEND_DIST': str(tmp_path)})
    body = app.test_client().get('/api/health').get_json()
    assert body['models_loaded'] == 2 and body['status'] == 'degraded'


def test_models_endpoint(client):
    body = client.get('/api/models').get_json()
    assert body['success'] is True
    assert body['num_classes'] == 21 and len(body['classes']) == 21
    names = [m['name'] for m in body['models']]
    assert names == ['resnet50', 'efficientnet_b0', 'vit_b_16']
    assert all(m['available'] for m in body['models'])
    gradcam = {m['name']: m['supports_gradcam'] for m in body['models']}
    assert gradcam == {'resnet50': True, 'efficientnet_b0': True, 'vit_b_16': False}
    # Default = highest validation accuracy stored in the checkpoints.
    assert body['default'] == 'vit_b_16'


def test_models_endpoint_reports_missing_checkpoints(empty_client):
    body = empty_client.get('/api/models').get_json()
    assert body['default'] is None
    assert all(not m['available'] for m in body['models'])
    assert all(m['status'] == 'Checkpoint file not found' for m in body['models'])


# ── Prediction ──────────────────────────────────────────────────────────
@pytest.mark.parametrize('model,expects_gradcam', [
    ('resnet50', True), ('efficientnet_b0', True), ('vit_b_16', False)])
def test_predict_each_model(client, make_image, model, expects_gradcam):
    res = post_image(client, make_image(), model=model)
    body = res.get_json()
    assert res.status_code == 200, body
    assert body['success'] is True
    assert body['model_used'] == model
    assert len(body['top3']) == 3
    assert body['predicted_class'] == body['top3'][0]['class']
    assert 0 <= body['confidence'] <= 100
    assert body['processing_ms'] > 0
    assert body['gradcam_available'] is expects_gradcam
    assert (body['gradcam'] is not None) is expects_gradcam
    assert (body['heatmap'] is not None) is expects_gradcam


def test_predict_default_model(client, make_image):
    body = post_image(client, make_image('PNG'), 'tile.png').get_json()
    assert body['model_used'] == 'vit_b_16'


def test_predict_without_gradcam(client, make_image):
    body = post_image(client, make_image(), model='resnet50', gradcam='false').get_json()
    assert body['gradcam'] is None and body['gradcam_available'] is False


@pytest.mark.parametrize('fmt,name,mode', [
    ('TIFF', 'tile.tif', 'RGB'), ('PNG', 'tile.png', 'RGBA'), ('PNG', 'tile.png', 'L'),
    ('TIFF', 'tile.tiff', 'I;16')])
def test_predict_accepts_formats_and_modes(client, make_image, fmt, name, mode):
    res = post_image(client, make_image(fmt, mode=mode), name, model='efficientnet_b0')
    assert res.status_code == 200, res.get_json()


def test_gradcam_hooks_are_released(client, loaded_manager, make_image):
    for arch in ('resnet50', 'efficientnet_b0'):
        layer = get_target_layer(loaded_manager.models[arch].model, arch)
        for _ in range(3):
            assert post_image(client, make_image(), model=arch).status_code == 200
        assert len(layer._forward_hooks) == 0
        assert len(layer._backward_hooks) == 0


# ── Validation ──────────────────────────────────────────────────────────
def test_missing_file_field(client):
    res = client.post('/api/predict', data={}, content_type='multipart/form-data')
    assert res.status_code == 400 and res.get_json()['success'] is False


def test_empty_file(client):
    res = post_image(client, b'', 'empty.jpg')
    assert res.status_code == 400
    assert 'empty' in res.get_json()['error'].lower()


def test_unsupported_extension(client):
    res = post_image(client, b'hello', 'notes.txt')
    assert res.status_code == 400
    assert 'Unsupported file type' in res.get_json()['error']


def test_non_image_with_image_extension(client):
    res = post_image(client, b'this is not an image', 'fake.jpg')
    assert res.status_code == 400
    assert res.get_json()['success'] is False


def test_truncated_image(client, make_image):
    data = make_image('PNG')
    res = post_image(client, data[: len(data) // 2], 'broken.png')
    assert res.status_code == 400


def test_disallowed_real_format(client, make_image):
    # A genuine GIF renamed to .png must still be rejected.
    res = post_image(client, make_image('GIF', mode='L'), 'sneaky.png')
    assert res.status_code == 400
    assert 'Unsupported image format' in res.get_json()['error']


def test_tiny_image(client, make_image):
    res = post_image(client, make_image(size=(8, 8)), 'tiny.jpg')
    assert res.status_code == 400


def test_invalid_model(client, make_image):
    res = post_image(client, make_image(), model='nonexistent_model')
    assert res.status_code == 400
    assert res.get_json()['error'] == 'Unknown model "nonexistent_model".'


def test_predict_without_models(empty_client, make_image):
    res = post_image(empty_client, make_image())
    assert res.status_code == 503
    assert res.get_json()['success'] is False


def test_oversized_upload(loaded_manager, tmp_path):
    app = create_app({'TESTING': True, 'MAX_UPLOAD_MB': 1,
                      'FRONTEND_DIST': str(tmp_path)}, manager=loaded_manager)
    res = post_image(app.test_client(), b'\0' * (2 * 1024 * 1024), 'big.jpg')
    assert res.status_code == 413
    assert res.get_json() == {'success': False, 'error': 'File too large. Maximum size is 1 MB.'}


# ── Results, dataset, routing ───────────────────────────────────────────
def test_metrics_endpoint(client):
    body = client.get('/api/metrics').get_json()
    assert body['success'] is True
    assert set(body['evaluation']['models']) == {'resnet50', 'efficientnet_b0', 'vit_b_16'}
    assert body['split'] == {'train': 1470, 'val': 315, 'test': 315}
    assert 'resnet50_confusion_matrix.png' in body['figures']['plots']


def test_result_file_served(client):
    res = client.get('/api/results/plots/class_distribution.png')
    assert res.status_code == 200 and res.mimetype == 'image/png'


@pytest.mark.parametrize('path', [
    '/api/results/plots/../metrics/metrics.json',
    '/api/results/plots/..%2F..%2Futils.py',
    '/api/results/plots/..%2F..%2Fx.png',
    '/api/results/metrics/metrics.json',
    '/api/results/plots/missing.png',
])
def test_result_file_rejects_traversal_and_unknown(client, path):
    res = client.get(path)
    assert res.status_code == 404


def test_dataset_endpoint_reports_availability(client):
    body = client.get('/api/dataset').get_json()
    assert body['success'] is True
    assert len(body['classes']) == 21
    assert isinstance(body['available'], bool)


def test_dataset_browsing_when_present(loaded_manager, tmp_path, make_image):
    folder = tmp_path / 'UCMerced_LandUse' / 'Images' / 'harbor'
    folder.mkdir(parents=True)
    (folder / 'harbor00.tif').write_bytes(make_image('TIFF'))
    app = create_app({'TESTING': True, 'FRONTEND_DIST': str(tmp_path),
                      'DATASET_ROOT': str(tmp_path / 'UCMerced_LandUse')}, manager=loaded_manager)
    c = app.test_client()
    body = c.get('/api/dataset').get_json()
    assert body['available'] is True
    counts = {cl['name']: cl['image_count'] for cl in body['classes']}
    assert counts['harbor'] == 1 and counts['forest'] == 0
    res = c.get('/api/dataset/harbor/0')
    assert res.status_code == 200 and res.mimetype == 'image/png'
    assert c.get('/api/dataset/harbor/1').status_code == 404


def test_dataset_image_rejects_unknown_class(client):
    assert client.get('/api/dataset/..%2F..%2Fsecret/0').status_code == 404
    assert client.get('/api/dataset/notaclass/0').status_code == 404


def test_unknown_api_route_is_json_404(client):
    res = client.get('/api/does-not-exist')
    assert res.status_code == 404
    assert res.get_json() == {'success': False, 'error': 'Not found.'}


def test_frontend_missing_build_message(client):
    res = client.get('/')
    assert res.status_code == 503
    assert b'npm run build' in res.data


def test_security_headers(client):
    res = client.get('/api/health')
    assert res.headers['X-Content-Type-Options'] == 'nosniff'
