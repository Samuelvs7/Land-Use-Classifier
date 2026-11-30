"""Grad-CAM (Selvaraju et al., 2017) for the CNN models.

Hooks are attached only for the duration of one call and are always removed
afterwards, so repeated requests never accumulate hooks on the shared models.
"""

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


def get_target_layer(model, arch_name):
    """Last convolutional block of each CNN; None when Grad-CAM does not apply."""
    if arch_name == 'resnet50':
        return model.layer4[-1]
    if arch_name == 'efficientnet_b0':
        return model.features[-1]
    return None  # ViT-B/16 has no convolutional feature map.


class GradCAM:
    """Use as a context manager so the hooks are released even on errors:

        with GradCAM(model, layer) as cam:
            logits, heatmap = cam.run(input_tensor)
    """

    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self._activations = None
        self._gradients = None
        self._handle = None

    def __enter__(self):
        def forward_hook(_module, _inputs, output):
            self._activations = output
            # A tensor hook captures d(score)/d(activation) without the
            # pitfalls of module backward hooks (in-place ops, view errors).
            output.register_hook(self._save_gradient)

        self._handle = self.target_layer.register_forward_hook(forward_hook)
        return self

    def __exit__(self, *_exc):
        if self._handle is not None:
            self._handle.remove()
            self._handle = None
        self._activations = None
        self._gradients = None
        return False

    def _save_gradient(self, grad):
        self._gradients = grad

    def run(self, input_tensor, target_class=None):
        """One forward + backward pass.

        Returns (logits, heatmap) where heatmap is a float32 HxW array in [0, 1]
        at the spatial size of the input tensor.
        """
        # Gradients are only needed with respect to the activations, so the
        # input requires grad and the (frozen) weights do not.
        input_tensor = input_tensor.detach().requires_grad_(True)
        with torch.enable_grad():
            logits = self.model(input_tensor)
            if target_class is None:
                target_class = int(logits.argmax(dim=1).item())
            score = logits[0, target_class]
            score.backward()

        weights = self._gradients.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((weights * self._activations).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=input_tensor.shape[-2:], mode='bilinear', align_corners=False)
        cam = cam[0, 0].detach()
        peak = cam.max()
        if peak > 0:
            cam = cam / peak
        return logits.detach(), cam.cpu().numpy().astype(np.float32)


def _jet(values):
    """Jet colormap for an array in [0, 1] → uint8 RGB (no OpenCV/matplotlib needed)."""
    v = np.clip(values, 0.0, 1.0)
    r = np.clip(1.5 - np.abs(4 * v - 3), 0, 1)
    g = np.clip(1.5 - np.abs(4 * v - 2), 0, 1)
    b = np.clip(1.5 - np.abs(4 * v - 1), 0, 1)
    return (np.stack([r, g, b], axis=-1) * 255).astype(np.uint8)


def overlay_heatmap(image, heatmap, size=448, alpha=0.45):
    """Blend a [0, 1] heatmap over a PIL image; returns (overlay, heatmap) PIL images."""
    base = np.asarray(image.convert('RGB').resize((size, size), Image.BILINEAR), dtype=np.float32)
    heat_small = Image.fromarray((heatmap * 255).astype(np.uint8))
    heat = np.asarray(heat_small.resize((size, size), Image.BILINEAR), dtype=np.float32) / 255.0
    colored = _jet(heat).astype(np.float32)
    blended = (alpha * colored + (1 - alpha) * base).astype(np.uint8)
    return Image.fromarray(blended), Image.fromarray(_jet(heat))
