"""Assemble the Hugging Face Space folder.

    cd frontend && npm run build && cd ..
    python deploy/huggingface/stage.py <output-folder>
    hf upload samuelvs7/aeroclassify <output-folder> . --repo-type space

Copies the Space files (app.py, README.md, requirements.txt), the backend,
utils.py, the evaluation results, the built frontend and the checkpoints.
"""

import os
import shutil
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
HERE = os.path.dirname(os.path.abspath(__file__))
IGNORE = shutil.ignore_patterns('__pycache__', '*.pyc')


def main(out):
    if os.path.exists(out):
        shutil.rmtree(out)
    os.makedirs(out)

    for name in ('app.py', 'README.md', 'requirements.txt'):
        shutil.copy(os.path.join(HERE, name), out)
    shutil.copy(os.path.join(ROOT, 'utils.py'), out)
    shutil.copytree(os.path.join(ROOT, 'backend'), os.path.join(out, 'backend'), ignore=IGNORE)
    shutil.copytree(os.path.join(ROOT, 'results'), os.path.join(out, 'results'), ignore=IGNORE)

    dist = os.path.join(ROOT, 'frontend', 'dist')
    if not os.path.isfile(os.path.join(dist, 'index.html')):
        sys.exit('frontend/dist is missing: run `npm run build` in frontend/ first.')
    shutil.copytree(dist, os.path.join(out, 'frontend', 'dist'))

    os.makedirs(os.path.join(out, 'checkpoints'))
    for arch in ('resnet50', 'efficientnet_b0', 'vit_b_16'):
        src = os.path.join(ROOT, 'checkpoints', f'{arch}_best.pt')
        if not os.path.isfile(src):
            sys.exit(f'Missing checkpoint: {src}')
        shutil.copy(src, os.path.join(out, 'checkpoints'))

    print(f'Space staged in {out}')


if __name__ == '__main__':
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(os.path.abspath(sys.argv[1]))
