import { ArrowRight, ChartColumn, Eye, Layers, ScanSearch } from 'lucide-react';
import { useBackend } from '../context/BackendContext';
import { CLASS_INFO, sampleUrl } from '../data/classes';
import { MODEL_NAMES, MODEL_ORDER, millions, pct } from '../lib/format';
import { href } from '../lib/router';
import { Card, ModelDot, Pill, Section } from '../components/ui';

const MOSAIC = ['harbor', 'freeway', 'agricultural', 'denseresidential', 'storagetanks', 'golfcourse', 'airplane', 'river', 'parkinglot'];

const FEATURES = [
  { icon: ScanSearch, title: 'Classify', text: 'Upload an aerial image, get the land-use class.' },
  { icon: Layers, title: '3 models', text: 'ResNet-50, EfficientNet-B0 and ViT-B/16.' },
  { icon: Eye, title: 'Grad-CAM', text: 'See which regions drove the prediction.' },
  { icon: ChartColumn, title: 'Evaluated', text: 'Scored on a held-out test set.' },
];

export default function Home() {
  const { evaluation } = useBackend();
  const best = evaluation?.best_model;

  return (
    <>
      <section className="hero">
        <div className="container hero-inner">
          <div className="hero-copy">
            <Pill tone="accent">Deep learning · Aerial imagery</Pill>
            <h1>
              Land-use classification
              <br />
              <span className="text-accent">from aerial images.</span>
            </h1>
            <p className="lead">Classify aerial photos into 21 land-use categories with deep learning.</p>
            <div className="hero-actions">
              <a href={href('classify')} className="btn btn-primary btn-lg">
                Classify an image <ArrowRight size={18} aria-hidden="true" />
              </a>
              <a href={href('dashboard')} className="btn btn-secondary btn-lg">
                Dashboard
              </a>
            </div>
            <dl className="hero-facts">
              <div><dt>Classes</dt><dd>21</dd></div>
              <div><dt>Images</dt><dd>2,100</dd></div>
              <div><dt>Models</dt><dd>3</dd></div>
              <div><dt>Best accuracy</dt><dd>{evaluation ? pct(evaluation.best_accuracy) : '—'}</dd></div>
            </dl>
          </div>
          <div className="hero-visual" aria-label="UC Merced aerial image samples">
            <div className="mosaic">
              {MOSAIC.map((name, i) => (
                <figure key={name} className={`mosaic-tile ${i === 4 ? 'focus' : ''}`}>
                  <img src={sampleUrl(name)} alt={CLASS_INFO[name].label} />
                  <figcaption>{CLASS_INFO[name].label}</figcaption>
                </figure>
              ))}
            </div>
          </div>
        </div>
      </section>

      <div className="container">
        <Section>
          <div className="grid grid-4">
            {FEATURES.map(({ icon: Icon, title, text }) => (
              <Card key={title} className="feature">
                <span className="feature-icon"><Icon size={20} aria-hidden="true" /></span>
                <h3>{title}</h3>
                <p className="muted">{text}</p>
              </Card>
            ))}
          </div>
        </Section>

        <Section title="Models" description="Test-set results (315 images).">
          <div className="grid grid-3">
            {MODEL_ORDER.map((name) => {
              const m = evaluation?.models?.[name];
              return (
                <Card key={name} className={`model-card ${best === name ? 'best' : ''}`}>
                  <div className="model-card-head">
                    <h3><ModelDot name={name} /> {MODEL_NAMES[name]}</h3>
                    {best === name && <Pill tone="accent">Best</Pill>}
                  </div>
                  <dl className="kv">
                    <div><dt>Accuracy</dt><dd>{m ? pct(m.accuracy) : '—'}</dd></div>
                    <div><dt>F1</dt><dd>{m ? m.f1_macro.toFixed(4) : '—'}</dd></div>
                    <div><dt>Parameters</dt><dd>{m ? millions(m.total_params) : '—'}</dd></div>
                  </dl>
                </Card>
              );
            })}
          </div>
        </Section>

        <section className="cta-band">
          <h2>Try it on your own image</h2>
          <a href={href('classify')} className="btn btn-primary btn-lg">Open workspace <ArrowRight size={18} /></a>
        </section>
      </div>
    </>
  );
}
