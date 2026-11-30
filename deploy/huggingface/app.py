"""Hugging Face Space entry point for AeroClassify.

The Space uses the Gradio SDK on ZeroGPU hardware (the free option for
personal accounts). The existing Flask API and the built React frontend are
served unchanged through gr.Server; inference runs on CPU, so no GPU quota
is ever consumed.
"""

import os

import spaces  # must be imported before torch on ZeroGPU

os.environ.setdefault('AEROCLASSIFY_DEVICE', 'cpu')

from a2wsgi import WSGIMiddleware  # noqa: E402
from fastapi.responses import FileResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402
from gradio import Server  # noqa: E402

from backend.app import create_app  # noqa: E402

ROOT = os.path.dirname(os.path.abspath(__file__))
DIST = os.path.join(ROOT, 'frontend', 'dist')

flask_app = create_app()


def flask_with_prefix(environ, start_response):
    """Mounting at /api strips the prefix; the Flask routes expect it back."""
    environ['PATH_INFO'] = environ.get('SCRIPT_NAME', '') + environ.get('PATH_INFO', '')
    environ['SCRIPT_NAME'] = ''
    return flask_app(environ, start_response)


@spaces.GPU(duration=1)
def _zerogpu_placeholder() -> str:
    """ZeroGPU requires one decorated function; it is never called."""
    return 'ok'


app = Server(title='AeroClassify')


@app.api(name='health')
def health() -> str:
    """Report whether the classification models are loaded."""
    return 'ready' if flask_app.extensions['model_manager'].ready else 'unavailable'


app.mount('/api', WSGIMiddleware(flask_with_prefix), name='aeroclassify-api')
app.mount('/assets', StaticFiles(directory=os.path.join(DIST, 'assets')), name='assets')
app.mount('/samples', StaticFiles(directory=os.path.join(DIST, 'samples')), name='samples')


@app.get('/favicon.svg', include_in_schema=False)
async def favicon():
    return FileResponse(os.path.join(DIST, 'favicon.svg'))


@app.get('/', include_in_schema=False)
async def index():
    return FileResponse(os.path.join(DIST, 'index.html'))


demo = app  # the Spaces runtime expects `demo`

if __name__ == '__main__':
    demo.launch(ssr_mode=False)
