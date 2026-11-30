"""Flask application for AeroClassify.

Development:  python -m backend.app
Production:   python -m backend.serve      (Waitress WSGI server)
"""

import base64
import io
import json
import logging
import os
import sys

from flask import Flask, abort, current_app, jsonify, request, send_file, send_from_directory
from PIL import Image
from werkzeug.exceptions import HTTPException

# Allow `python backend/app.py` as well as `python -m backend.app`.
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from backend.config import Config  # noqa: E402
from backend.gradcam import overlay_heatmap  # noqa: E402
from backend.images import (ALLOWED_EXTENSIONS, ImageValidationError,  # noqa: E402
                            decode_image, has_allowed_extension)
from backend.inference import SUPPORTED_ARCHS, ModelManager  # noqa: E402
from utils import CLASS_NAMES  # noqa: E402

log = logging.getLogger('aeroclassify')

RESULT_SUBDIRS = ('plots', 'gradcam')
DATASET_EXTENSIONS = ('.tif', '.tiff', '.jpg', '.jpeg', '.png')


# ─── Helpers ────────────────────────────────────────────────────────────
def ok(payload=None, status=200):
    body = {'success': True}
    body.update(payload or {})
    return jsonify(body), status


def fail(message, status):
    return jsonify({'success': False, 'error': message}), status


def png_base64(image):
    buffer = io.BytesIO()
    image.save(buffer, format='PNG', optimize=True)
    return base64.b64encode(buffer.getvalue()).decode('ascii')


def _read_json(path):
    if not os.path.isfile(path):
        return None
    with open(path, 'r', encoding='utf-8') as fh:
        return json.load(fh)


def _dataset_class_files(root, class_name):
    folder = os.path.join(root, 'Images', class_name)
    if not os.path.isdir(folder):
        return []
    return sorted(f for f in os.listdir(folder) if f.lower().endswith(DATASET_EXTENSIONS))


def configure_logging(level):
    logging.basicConfig(
        level=getattr(logging, level, logging.INFO),
        format='%(asctime)s %(levelname)-7s %(name)s: %(message)s',
    )


# ─── Application factory ────────────────────────────────────────────────
def create_app(overrides=None, manager=None):
    app = Flask(__name__, static_folder=None)
    app.config.from_object(Config)
    if overrides:
        app.config.update(overrides)
    app.config['MAX_CONTENT_LENGTH'] = app.config['MAX_UPLOAD_MB'] * 1024 * 1024
    app.json.sort_keys = False

    configure_logging(app.config['LOG_LEVEL'])

    if app.config['CORS_ORIGINS']:
        from flask_cors import CORS
        CORS(app, resources={r'/api/*': {'origins': app.config['CORS_ORIGINS']}})

    if manager is None:
        log.info('Loading models from %s', app.config['CHECKPOINT_DIR'])
        manager = ModelManager(app.config['CHECKPOINT_DIR'], app.config['MODELS'] or None,
                               device=app.config['DEVICE'])
    app.extensions['model_manager'] = manager

    register_api(app)
    register_frontend(app)
    register_errors(app)

    @app.after_request
    def security_headers(response):
        response.headers.setdefault('X-Content-Type-Options', 'nosniff')
        response.headers.setdefault('Referrer-Policy', 'same-origin')
        response.headers.setdefault('X-Frame-Options', 'DENY')
        return response

    return app


def get_manager():
    return current_app.extensions['model_manager']


# ─── API ────────────────────────────────────────────────────────────────
def register_api(app):

    @app.get('/api/health')
    def health():
        mgr = get_manager()
        loaded = len(mgr.models)
        expected = len(mgr.requested)
        if loaded == 0:
            status = 'unavailable'
        elif loaded < expected:
            status = 'degraded'
        else:
            status = 'ready'
        body = {
            'success': True,
            'status': status,
            'app': 'running',
            'models_loaded': loaded,
            'models_expected': expected,
            'default_model': mgr.default_model,
            'device': mgr.device.type,
        }
        # 503 tells load balancers not to route predictions here yet.
        return jsonify(body), (503 if status == 'unavailable' else 200)

    @app.get('/api/models')
    def list_models():
        mgr = get_manager()
        return ok({
            'models': mgr.describe(),
            'default': mgr.default_model,
            'num_classes': len(CLASS_NAMES),
            'classes': CLASS_NAMES,
            'upload': {
                'max_mb': current_app.config['MAX_UPLOAD_MB'],
                'extensions': list(ALLOWED_EXTENSIONS),
            },
        })

    @app.post('/api/predict')
    def predict():
        mgr = get_manager()
        if not mgr.ready:
            return fail('No trained models are loaded on the server.', 503)

        file = request.files.get('file')
        if file is None:
            return fail('No file uploaded. Send the image in a "file" form field.', 400)
        if not file.filename:
            return fail('The uploaded file has no name.', 400)
        if not has_allowed_extension(file.filename):
            return fail(f'Unsupported file type. Allowed: {", ".join(ALLOWED_EXTENSIONS)}.', 400)

        model_name = (request.form.get('model') or '').strip() or None
        if model_name is not None and model_name not in mgr.models:
            if model_name in SUPPORTED_ARCHS:
                return fail(f'Model "{model_name}" is not loaded on this server.', 400)
            return fail(f'Unknown model "{model_name}".', 400)

        want_gradcam = request.form.get('gradcam', 'true').lower() not in ('0', 'false', 'no')

        try:
            image = decode_image(file.read())
        except ImageValidationError as exc:
            return fail(str(exc), 400)

        try:
            result, heatmap = mgr.predict(image, model_name, with_gradcam=want_gradcam)
        except Exception:  # noqa: BLE001
            log.exception('Prediction failed (model=%s)', model_name or mgr.default_model)
            return fail('The model could not process this image.', 500)

        gradcam = heatmap_b64 = None
        if heatmap is not None:
            try:
                overlay, heat = overlay_heatmap(image, heatmap)
                gradcam, heatmap_b64 = png_base64(overlay), png_base64(heat)
            except Exception:  # noqa: BLE001 - the prediction itself is still valid
                log.exception('Grad-CAM rendering failed')

        result.update({
            'image_size': list(image.size),
            'gradcam': gradcam,
            'heatmap': heatmap_b64,
            'gradcam_available': gradcam is not None,
        })
        log.info('Predicted %s (%.1f%%) with %s in %.0f ms', result['predicted_class'],
                 result['confidence'], result['model_used'], result['processing_ms'])
        return ok(result)

    @app.get('/api/metrics')
    def metrics():
        results_dir = current_app.config['RESULTS_DIR']
        evaluation = _read_json(os.path.join(results_dir, 'metrics', 'metrics.json'))
        histories = _read_json(os.path.join(results_dir, 'metrics', 'training_histories.json'))
        split = _read_json(os.path.join(results_dir, 'split_metadata.json'))
        if evaluation is None and histories is None:
            return fail('No evaluation results found on the server.', 404)

        figures = {}
        for sub in RESULT_SUBDIRS:
            folder = os.path.join(results_dir, sub)
            if os.path.isdir(folder):
                figures[sub] = sorted(f for f in os.listdir(folder) if f.lower().endswith('.png'))

        return ok({
            'evaluation': evaluation,
            'training_histories': histories,
            'split': {k: len(v) for k, v in split.items()} if split else None,
            'figures': figures,
        })

    @app.get('/api/results/<subdir>/<path:filename>')
    def result_file(subdir, filename):
        if subdir not in RESULT_SUBDIRS or not filename.lower().endswith('.png'):
            abort(404)
        # send_from_directory rejects paths that escape the folder.
        return send_from_directory(os.path.join(current_app.config['RESULTS_DIR'], subdir),
                                   filename, max_age=3600)

    @app.get('/api/dataset')
    def dataset():
        root = current_app.config['DATASET_ROOT']
        available = os.path.isdir(os.path.join(root, 'Images'))
        classes = []
        for name in CLASS_NAMES:
            count = len(_dataset_class_files(root, name)) if available else None
            classes.append({'name': name, 'image_count': count})
        return ok({'available': available, 'classes': classes})

    @app.get('/api/dataset/<class_name>/<int:index>')
    def dataset_image(class_name, index):
        if class_name not in CLASS_NAMES:
            abort(404)
        root = current_app.config['DATASET_ROOT']
        files = _dataset_class_files(root, class_name)
        if index < 0 or index >= len(files):
            abort(404)
        # TIFFs cannot be shown by browsers, so serve a PNG thumbnail.
        with Image.open(os.path.join(root, 'Images', class_name, files[index])) as img:
            img = img.convert('RGB')
            img.thumbnail((256, 256))
            buffer = io.BytesIO()
            img.save(buffer, format='PNG')
        buffer.seek(0)
        return send_file(buffer, mimetype='image/png', max_age=86400)


# ─── Frontend ───────────────────────────────────────────────────────────
def register_frontend(app):

    @app.get('/', defaults={'path': ''})
    @app.get('/<path:path>')
    def frontend(path):
        if path.startswith('api/'):
            abort(404)
        dist = current_app.config['FRONTEND_DIST']
        index = os.path.join(dist, 'index.html')
        if not os.path.isfile(index):
            return (
                '<h1>AeroClassify API is running</h1>'
                '<p>The web interface has not been built yet. Run '
                '<code>cd frontend &amp;&amp; npm install &amp;&amp; npm run build</code>, '
                'or use the Vite dev server at http://localhost:5173.</p>',
                503,
            )
        if path and os.path.isfile(os.path.join(dist, path)):
            return send_from_directory(dist, path)
        return send_from_directory(dist, 'index.html')


# ─── Errors ─────────────────────────────────────────────────────────────
def register_errors(app):

    @app.errorhandler(413)
    def too_large(_e):
        return fail(f'File too large. Maximum size is {current_app.config["MAX_UPLOAD_MB"]} MB.', 413)

    @app.errorhandler(HTTPException)
    def http_error(e):
        if request.path.startswith('/api/'):
            return fail(e.description if e.code != 404 else 'Not found.', e.code)
        return e

    @app.errorhandler(Exception)
    def unhandled(e):
        log.exception('Unhandled error on %s', request.path)
        return fail('Internal server error.', 500)


if __name__ == '__main__':
    application = create_app()
    log.info('Development server: http://%s:%s (use `python -m backend.serve` in production)',
             application.config['HOST'], application.config['PORT'])
    application.run(host=application.config['HOST'], port=application.config['PORT'], debug=False)
