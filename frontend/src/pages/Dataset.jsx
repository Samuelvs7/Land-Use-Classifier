import { useEffect, useMemo, useState } from 'react';
import { X } from 'lucide-react';
import { datasetImageUrl, getJson } from '../api';
import { useBackend } from '../context/BackendContext';
import { CLASS_INFO, CLASS_NAMES, sampleUrl } from '../data/classes';
import { Card, Notice, PageHeader, Section, Stat } from '../components/ui';

const GROUPS = ['All', ...new Set(Object.values(CLASS_INFO).map((c) => c.group))];
const BROWSE_COUNT = 12;

export default function Dataset() {
  const { split } = useBackend();
  const [group, setGroup] = useState('All');
  const [dataset, setDataset] = useState({ loading: true, data: null });
  const [open, setOpen] = useState(null);

  useEffect(() => {
    const controller = new AbortController();
    getJson('/api/dataset', { signal: controller.signal })
      .then((data) => setDataset({ loading: false, data }))
      .catch((err) => err.name !== 'AbortError' && setDataset({ loading: false, data: null }));
    return () => controller.abort();
  }, []);

  useEffect(() => {
    if (!open) return undefined;
    const onKey = (e) => e.key === 'Escape' && setOpen(null);
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [open]);

  const available = dataset.data?.available;
  const counts = useMemo(
    () => Object.fromEntries((dataset.data?.classes || []).map((c) => [c.name, c.image_count])),
    [dataset.data],
  );
  const shown = CLASS_NAMES.filter((c) => group === 'All' || CLASS_INFO[c].group === group);

  return (
    <div className="container page">
      <PageHeader eyebrow="Dataset" title="UC Merced Land Use" />

      <div className="grid grid-4">
        <Stat label="Classes" value="21" />
        <Stat label="Images" value="2,100" hint="100 per class" />
        <Stat label="Tile size" value="256 × 256" />
        <Stat label="Resolution" value="≈0.3 m" />
      </div>

      {split && (
        <Card className="split-bar-card">
          <h3 className="panel-title">Split</h3>
          <div className="split-bar" role="img" aria-label={`Train ${split.train}, validation ${split.val}, test ${split.test}`}>
            <span style={{ flex: split.train }} className="seg-train">Train · {split.train}</span>
            <span style={{ flex: split.val }} className="seg-val">Val · {split.val}</span>
            <span style={{ flex: split.test }} className="seg-test">Test · {split.test}</span>
          </div>
        </Card>
      )}

      {!dataset.loading &&
        (available ? (
          <Notice tone="success" title="Dataset found">Click a class to browse its images.</Notice>
        ) : (
          <Notice tone="info">Showing one sample per class. Add the dataset at <code>../UCMerced_LandUse</code> to browse all images.</Notice>
        ))}

      <Section
        title="Categories"
        actions={
          <div className="segmented" role="radiogroup" aria-label="Category group">
            {GROUPS.map((g) => (
              <button key={g} type="button" role="radio" aria-checked={group === g} className={group === g ? 'active' : ''} onClick={() => setGroup(g)}>
                {g}
              </button>
            ))}
          </div>
        }
      >
        <div className="class-grid">
          {shown.map((name, i) => {
            const info = CLASS_INFO[name];
            const Tag = available ? 'button' : 'div';
            return (
              <Card key={name} as={Tag} className={`class-card ${available ? 'clickable' : ''}`} type={available ? 'button' : undefined} onClick={available ? () => setOpen(name) : undefined}>
                <img src={sampleUrl(name)} alt={`${info.label} sample`} loading="lazy" />
                <div className="class-card-body">
                  <div className="class-card-title">
                    <span className="mono dim">{String(CLASS_NAMES.indexOf(name)).padStart(2, '0')}</span>
                    <h3>{info.label}</h3>
                  </div>
                  <p className="muted small">{info.description}</p>
                  <span className="xsmall dim">
                    {info.group}
                    {counts[name] != null && ` · ${counts[name]} images`}
                  </span>
                </div>
              </Card>
            );
          })}
        </div>
      </Section>

      {open && (
        <div className="modal-backdrop" onClick={() => setOpen(null)}>
          <div className="modal" role="dialog" aria-modal="true" aria-label={`${CLASS_INFO[open].label} images`} onClick={(e) => e.stopPropagation()}>
            <div className="modal-head">
              <h2>{CLASS_INFO[open].label}</h2>
              <button type="button" className="icon-btn" onClick={() => setOpen(null)} aria-label="Close" autoFocus>
                <X size={20} />
              </button>
            </div>
            <div className="modal-grid">
              {Array.from({ length: Math.min(BROWSE_COUNT, counts[open] || 0) }, (_, i) => (
                <img key={i} src={datasetImageUrl(open, i)} alt={`${CLASS_INFO[open].label} image ${i + 1}`} loading="lazy" />
              ))}
            </div>
            <p className="muted xsmall">Showing the first {Math.min(BROWSE_COUNT, counts[open] || 0)} of {counts[open]} images.</p>
          </div>
        </div>
      )}
    </div>
  );
}
