"""Safe decoding of uploaded images."""

import io
import warnings

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

ALLOWED_EXTENSIONS = ('jpg', 'jpeg', 'png', 'tif', 'tiff')
ALLOWED_FORMATS = {'JPEG', 'PNG', 'TIFF', 'MPO'}  # MPO = multi-picture JPEG from cameras
MIN_SIDE = 32
MAX_PIXELS = 40_000_000  # ~6300×6300; protects against decompression bombs


class ImageValidationError(ValueError):
    """Raised with a message that is safe to show to the user."""


def has_allowed_extension(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def _to_rgb(img):
    """Convert any supported mode (including 16-bit TIFF) to 8-bit RGB."""
    if img.mode in ('I;16', 'I;16B', 'I;16L', 'I', 'F'):
        arr = np.asarray(img, dtype=np.float32)
        lo, hi = float(arr.min()), float(arr.max())
        arr = (arr - lo) / (hi - lo) * 255 if hi > lo else np.zeros_like(arr)
        img = Image.fromarray(arr.astype(np.uint8), mode='L')
    if img.mode in ('RGBA', 'LA', 'P'):
        img = img.convert('RGBA')
        background = Image.new('RGBA', img.size, (255, 255, 255, 255))
        img = Image.alpha_composite(background, img)
    return img.convert('RGB')


def decode_image(data):
    """Decode uploaded bytes into a PIL RGB image or raise ImageValidationError."""
    if not data:
        raise ImageValidationError('The uploaded file is empty.')

    try:
        with warnings.catch_warnings():
            warnings.simplefilter('error', Image.DecompressionBombWarning)
            probe = Image.open(io.BytesIO(data))
            fmt = probe.format
            width, height = probe.size
            probe.verify()  # detects truncated / corrupted files
    except (UnidentifiedImageError, Image.DecompressionBombError, Image.DecompressionBombWarning):
        raise ImageValidationError('The file is not a readable image.') from None
    except Exception:  # noqa: BLE001 - any decoder failure means a corrupt file
        raise ImageValidationError('The image file is corrupted or truncated.') from None

    if fmt not in ALLOWED_FORMATS:
        raise ImageValidationError(
            f'Unsupported image format ({fmt}). Use JPEG, PNG or TIFF.')
    if width * height > MAX_PIXELS:
        raise ImageValidationError('The image resolution is too large.')
    if min(width, height) < MIN_SIDE:
        raise ImageValidationError(f'The image is too small (minimum {MIN_SIDE}×{MIN_SIDE} px).')

    try:
        # verify() leaves the image unusable, so decode again for real.
        img = Image.open(io.BytesIO(data))
        img.seek(0)  # first frame of multi-page TIFFs
        img = ImageOps.exif_transpose(img)
        img.load()
        return _to_rgb(img)
    except Exception:  # noqa: BLE001
        raise ImageValidationError('The image file is corrupted or truncated.') from None
