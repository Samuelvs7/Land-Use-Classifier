"""Production entry point using Waitress (works on Windows and Linux).

    python -m backend.serve

Models are loaded once in this single process; Waitress serves requests with a
thread pool, so the ~1.5 GB of model weights is not duplicated per worker.
"""

import logging

from waitress import serve

from backend.app import create_app


def main():
    app = create_app()
    cfg = app.config
    logging.getLogger('aeroclassify').info(
        'Serving on http://%s:%s with %s threads', cfg['HOST'], cfg['PORT'], cfg['THREADS'])
    serve(app, host=cfg['HOST'], port=cfg['PORT'], threads=cfg['THREADS'])


if __name__ == '__main__':
    main()
