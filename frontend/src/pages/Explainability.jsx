import { useState } from 'react';
import { ArrowRight } from 'lucide-react';
import { resultImageUrl } from '../api';
import { useBackend } from '../context/BackendContext';
import { classLabel } from '../lib/format';
import { href } from '../lib/router';
import { Card, Notice, PageHeader, Resource, Section } from '../components/ui';

const STEPS = [
  ['Forward pass', 'Run the image through the CNN.'],
  ['Gradient', 'Back-propagate the predicted class score.'],
  ['Weights', 'Average the gradient per feature map.'],
  ['Heatmap', 'Weighted sum of feature maps, then ReLU.'],
  ['Overlay', 'Resize and colour it: red = most important.'],
];

export default function Explainability() {
  const { metrics, figures, refresh } = useBackend();
  const camFiles = (figures.gradcam || []).filter((f) => !f.includes('_grid'));
  const samples = [...new Set(camFiles.map((f) => f.replace(/^(resnet50|efficientnet_b0)_gradcam_/, '')))];
  const [active, setActive] = useState(0);
  const current = samples[active];

  return (
    <div className="container page">
      <PageHeader eyebrow="Explainable AI" title="Grad-CAM">
        Highlights the image regions that drove the prediction. Available for ResNet-50 and EfficientNet-B0 (not ViT-B/16).
      </PageHeader>

      <Section title="How it works">
        <ol className="steps">
          {STEPS.map(([title, text], i) => (
            <li key={title}>
              <span className="step-num">{i + 1}</span>
              <div>
                <h3>{title}</h3>
                <p className="muted">{text}</p>
              </div>
            </li>
          ))}
        </ol>
      </Section>

      <Section title="Examples" description="Test images from the evaluation notebook.">
        <Resource state={metrics} label="Grad-CAM results" onRetry={refresh}>
          {samples.length === 0 ? (
            <Notice tone="info">No saved Grad-CAM figures found.</Notice>
          ) : (
            <>
              <div className="tabs" role="tablist" aria-label="Test image">
                {samples.map((s, i) => (
                  <button key={s} role="tab" type="button" aria-selected={i === active} className={i === active ? 'active' : ''} onClick={() => setActive(i)}>
                    {classLabel(s.replace(/_\d+\.png$/, ''))}
                  </button>
                ))}
              </div>
              <div className="grid grid-2">
                {['resnet50', 'efficientnet_b0'].map((arch) => {
                  const file = `${arch}_gradcam_${current}`;
                  return camFiles.includes(file) ? (
                    <Card key={arch} as="figure" className="cam-card">
                      <img src={resultImageUrl('gradcam', file)} alt={`${arch} Grad-CAM`} loading="lazy" />
                      <figcaption>{arch === 'resnet50' ? 'ResNet-50' : 'EfficientNet-B0'}</figcaption>
                    </Card>
                  ) : null;
                })}
              </div>
            </>
          )}
        </Resource>
      </Section>

      <Card className="cta-inline">
        <p>Try Grad-CAM on your own image.</p>
        <a className="btn btn-primary btn-sm" href={href('classify')}>Open workspace <ArrowRight size={14} /></a>
      </Card>
    </div>
  );
}
