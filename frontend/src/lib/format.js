import { CLASS_INFO } from '../data/classes';

export const classLabel = (name) => CLASS_INFO[name]?.label || name;

export const pct = (fraction, digits = 2) =>
  fraction == null ? '—' : `${(fraction * 100).toFixed(digits)}%`;

export const millions = (n) => (n == null ? '—' : `${(n / 1e6).toFixed(1)}M`);

export const ms = (n) => (n == null ? '—' : `${n.toFixed(n < 100 ? 1 : 0)} ms`);

export const bytes = (n) =>
  n < 1024 * 1024 ? `${(n / 1024).toFixed(0)} KB` : `${(n / 1024 / 1024).toFixed(1)} MB`;

// One colour per model, used consistently in every chart.
export const MODEL_COLORS = {
  resnet50: 'var(--c-resnet)',
  efficientnet_b0: 'var(--c-effnet)',
  vit_b_16: 'var(--c-vit)',
};

export const MODEL_ORDER = ['resnet50', 'efficientnet_b0', 'vit_b_16'];

export const MODEL_NAMES = {
  resnet50: 'ResNet-50',
  efficientnet_b0: 'EfficientNet-B0',
  vit_b_16: 'ViT-B/16',
};
