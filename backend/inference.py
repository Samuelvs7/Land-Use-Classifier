"""Model loading and inference.

All checkpoints are loaded once at startup. Each model has its own lock so a
prediction (and its Grad-CAM pass) never interleaves with another request on
the same model.
"""

import logging
import os
import threading
import time

import torch
import torch.nn as nn
from torchvision import models, transforms

from backend.gradcam import GradCAM, get_target_layer
from utils import CLASS_NAMES, IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD

log = logging.getLogger(__name__)

SUPPORTED_ARCHS = ('resnet50', 'efficientnet_b0', 'vit_b_16')

# Static facts about each architecture (no performance numbers here; those come
# from the checkpoints and from results/metrics).
ARCH_INFO = {
    'resnet50': {
        'display_name': 'ResNet-50',
        'family': 'CNN',
        'architecture': 'Deep residual network, 50 layers, bottleneck blocks',
        'gradcam_layer': 'layer4[-1]',
    },
    'efficientnet_b0': {
        'display_name': 'EfficientNet-B0',
        'family': 'CNN',
        'architecture': 'Compound-scaled MBConv blocks with squeeze-and-excitation',
        'gradcam_layer': 'features[-1]',
    },
    'vit_b_16': {
        'display_name': 'ViT-B/16',
        'family': 'Transformer',
        'architecture': 'Vision Transformer, 12 encoder layers, 16×16 patches',
        'gradcam_layer': None,
    },
}


def create_model(arch_name, num_classes):
    """Build the architecture used during training (weights come from the checkpoint)."""
    if arch_name == 'resnet50':
        model = models.resnet50(weights=None)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif arch_name == 'efficientnet_b0':
        model = models.efficientnet_b0(weights=None)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    elif arch_name == 'vit_b_16':
        model = models.vit_b_16(weights=None)
        model.heads.head = nn.Linear(model.heads.head.in_features, num_classes)
    else:
        raise ValueError(f'Unknown architecture: {arch_name}')
    return model


def get_inference_transform():
    """Same preprocessing as the validation/test sets in utils.get_eval_transform()."""
    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


class LoadedModel:
    def __init__(self, arch, model, class_names, checkpoint):
        self.arch = arch
        self.model = model
        self.class_names = class_names
        self.val_accuracy = checkpoint.get('best_val_acc')
        self.parameters = sum(p.numel() for p in model.parameters())
        self.lock = threading.Lock()


class ModelManager:
    """Loads every available checkpoint once and serves predictions."""

    def __init__(self, checkpoint_dir, archs=None, device=None):
        self.checkpoint_dir = checkpoint_dir
        self.device = torch.device(device) if device else torch.device(
            'cuda' if torch.cuda.is_available() else 'cpu')
        self.transform = get_inference_transform()
        self.requested = [a for a in (archs or SUPPORTED_ARCHS) if a in SUPPORTED_ARCHS]
        self.models = {}
        self.load_errors = {}  # arch -> short, user-safe reason
        self.default_model = None
        self._load_all()

    # ── Loading ─────────────────────────────────────────────────────────
    def _load_all(self):
        for arch in self.requested:
            # The training notebook saves identical .pt and .pth copies; accept either.
            candidates = [os.path.join(self.checkpoint_dir, f'{arch}_best{ext}') for ext in ('.pt', '.pth')]
            path = next((p for p in candidates if os.path.isfile(p)), None)
            if path is None:
                self.load_errors[arch] = 'Checkpoint file not found'
                log.warning('Checkpoint not found for %s: expected %s', arch, candidates[0])
                continue
            try:
                self.models[arch] = self._load_one(arch, path)
                log.info('Loaded %s (val_acc=%s) on %s', arch,
                         self.models[arch].val_accuracy, self.device)
            except Exception:  # noqa: BLE001 - one bad checkpoint must not stop the others
                self.load_errors[arch] = 'Checkpoint could not be loaded'
                log.exception('Failed to load %s from %s', arch, path)

        if self.models:
            # The model with the best validation accuracy is the default.
            self.default_model = max(
                self.models, key=lambda a: self.models[a].val_accuracy or 0.0)
            log.info('Default model: %s', self.default_model)
        else:
            log.error('No models loaded from %s', self.checkpoint_dir)

    def _load_one(self, arch, path):
        # weights_only=False: the checkpoints store plain metadata (class names,
        # normalisation) alongside the state dict. Only load trusted files.
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        if 'model_state_dict' in checkpoint:
            state_dict = checkpoint['model_state_dict']
        else:  # a bare state dict saved with torch.save(model.state_dict())
            state_dict, checkpoint = checkpoint, {}
        # Weights saved from nn.DataParallel carry a "module." prefix.
        state_dict = {k.removeprefix('module.'): v for k, v in state_dict.items()}
        class_names = list(checkpoint.get('class_names') or CLASS_NAMES)
        model = create_model(arch, len(class_names))
        model.load_state_dict(state_dict)
        model.to(self.device).eval()
        for param in model.parameters():
            param.requires_grad_(False)
        return LoadedModel(arch, model, class_names, checkpoint)

    # ── Introspection ───────────────────────────────────────────────────
    @property
    def ready(self):
        return bool(self.models)

    def describe(self):
        """Every supported model, loaded or not."""
        out = []
        for arch in SUPPORTED_ARCHS:
            info = ARCH_INFO[arch]
            loaded = self.models.get(arch)
            out.append({
                'name': arch,
                'display_name': info['display_name'],
                'family': info['family'],
                'architecture': info['architecture'],
                'supports_gradcam': info['gradcam_layer'] is not None,
                'gradcam_layer': info['gradcam_layer'],
                'available': loaded is not None,
                'status': 'loaded' if loaded else (
                    self.load_errors.get(arch) or 'Not enabled on this server'),
                'val_accuracy': loaded.val_accuracy if loaded else None,
                'parameters': loaded.parameters if loaded else None,
                'num_classes': len(loaded.class_names) if loaded else None,
                'is_default': arch == self.default_model,
            })
        return out

    # ── Inference ───────────────────────────────────────────────────────
    def predict(self, image, model_name=None, with_gradcam=True, top_k=3):
        """Classify a PIL RGB image.

        Returns (result_dict, heatmap_or_None). Grad-CAM reuses the same forward
        pass as the prediction, so CNNs need only one extra backward pass.
        """
        name = model_name or self.default_model
        loaded = self.models.get(name)
        if loaded is None:
            raise KeyError(name)

        tensor = self.transform(image).unsqueeze(0).to(self.device)
        layer = get_target_layer(loaded.model, name) if with_gradcam else None

        with loaded.lock:
            started = time.perf_counter()
            heatmap = None
            if layer is not None:
                with GradCAM(loaded.model, layer) as cam:
                    logits, heatmap = cam.run(tensor)
            else:
                with torch.inference_mode():
                    logits = loaded.model(tensor)
            probs = torch.softmax(logits.float(), dim=1)[0]
            if self.device.type == 'cuda':
                torch.cuda.synchronize()
            elapsed_ms = (time.perf_counter() - started) * 1000

        k = min(top_k, probs.numel())
        top_p, top_i = probs.topk(k)
        top = [{'class': loaded.class_names[int(i)], 'confidence': round(float(p) * 100, 2)}
               for p, i in zip(top_p.cpu(), top_i.cpu())]

        result = {
            'predicted_class': top[0]['class'],
            'confidence': top[0]['confidence'],
            'top3': top,
            'model_used': name,
            'model_display_name': ARCH_INFO[name]['display_name'],
            'supports_gradcam': ARCH_INFO[name]['gradcam_layer'] is not None,
            'processing_ms': round(elapsed_ms, 1),
            'device': self.device.type,
        }
        return result, heatmap
