import { useCallback, useEffect, useRef, useState } from 'react';
import {
  Clock, Cpu, Download, ImageOff, ImageUp, LoaderCircle, RefreshCw, ScanSearch, Trash2,
} from 'lucide-react';
import { predict } from '../api';
import { useBackend } from '../context/BackendContext';
import { CLASS_INFO, sampleUrl } from '../data/classes';
import { bytes, classLabel, ms } from '../lib/format';
import { Card, ModelDot, Notice, PageHeader } from '../components/ui';

const SAMPLE_CLASSES = ['airplane', 'harbor', 'freeway', 'storagetanks', 'golfcourse', 'denseresidential', 'beach', 'tenniscourt'];

function extensionOf(name) {
  const i = name.lastIndexOf('.');
  return i >= 0 ? name.slice(i + 1).toLowerCase() : '';
}

function makeThumb(img) {
  try {
    const canvas = document.createElement('canvas');
    canvas.width = canvas.height = 64;
    canvas.getContext('2d').drawImage(img, 0, 0, 64, 64);
    return canvas.toDataURL('image/jpeg', 0.7);
  } catch {
    return null;
  }
}

export default function Classify() {
  const { models, availableModels, modelList, upload, preferredModel, setPreferredModel, addHistory, refresh } = useBackend();

  const [file, setFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState(null);
  const [previewFailed, setPreviewFailed] = useState(false);
  const [fileError, setFileError] = useState(null);
  const [dragActive, setDragActive] = useState(false);
  const [model, setModel] = useState(null);
  const [wantGradcam, setWantGradcam] = useState(true);
  const [phase, setPhase] = useState('idle'); // idle | uploading | processing | done | error
  const [progress, setProgress] = useState(0);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);
  const [opacity, setOpacity] = useState(0.55);

  const inputRef = useRef(null);
  const previewRef = useRef(null);
  const requestRef = useRef(null);

  // Pick the model: explicit preference → server default → first available.
  useEffect(() => {
    if (model && availableModels.some((m) => m.name === model)) return;
    const pick =
      availableModels.find((m) => m.name === preferredModel) ||
      availableModels.find((m) => m.is_default) ||
      availableModels[0];
    setModel(pick ? pick.name : null);
  }, [availableModels, preferredModel, model]);

  // Release the preview object URL whenever it changes or the page unmounts.
  useEffect(() => () => previewUrl && URL.revokeObjectURL(previewUrl), [previewUrl]);

  // Cancel an in-flight request when leaving the page.
  useEffect(() => () => requestRef.current?.abort(), []);

  const busy = phase === 'uploading' || phase === 'processing';
  const selected = modelList.find((m) => m.name === model);

  const acceptFile = useCallback(
    (candidate) => {
      if (!candidate || busy) return;
      const ext = extensionOf(candidate.name);
      if (!upload.extensions.includes(ext)) {
        setFileError(`“${candidate.name}” is not supported. Use ${upload.extensions.map((e) => e.toUpperCase()).join(', ')}.`);
        return;
      }
      if (candidate.size === 0) {
        setFileError('That file is empty.');
        return;
      }
      if (candidate.size > upload.max_mb * 1024 * 1024) {
        setFileError(`That file is ${bytes(candidate.size)}; the limit is ${upload.max_mb} MB.`);
        return;
      }
      setFileError(null);
      setError(null);
      setResult(null);
      setPhase('idle');
      setPreviewFailed(false);
      setFile(candidate);
      setPreviewUrl(URL.createObjectURL(candidate));
    },
    [busy, upload],
  );

  const loadSample = async (name) => {
    try {
      const res = await fetch(sampleUrl(name));
      if (!res.ok) throw new Error();
      const blob = await res.blob();
      acceptFile(new File([blob], `${name}_sample.jpg`, { type: 'image/jpeg' }));
    } catch {
      setFileError('Could not load the sample image.');
    }
  };

  const clearFile = () => {
    if (busy) return;
    setFile(null);
    setPreviewUrl(null);
    setResult(null);
    setError(null);
    setFileError(null);
    setPhase('idle');
    if (inputRef.current) inputRef.current.value = '';
  };

  const onDrop = (e) => {
    e.preventDefault();
    setDragActive(false);
    acceptFile(e.dataTransfer.files?.[0]);
  };

  const classify = async () => {
    if (!file || !model || requestRef.current) return; // guards against double submission
    setError(null);
    setResult(null);
    setProgress(0);
    setPhase('uploading');

    const request = predict({
      file,
      model,
      gradcam: wantGradcam && selected?.supports_gradcam,
      onUploadProgress: (p) => {
        setProgress(p);
        if (p >= 1) setPhase('processing');
      },
    });
    requestRef.current = request;

    try {
      const data = await request.promise;
      setResult(data);
      setPhase('done');
      addHistory({
        id: `${Date.now()}`,
        at: Date.now(),
        predicted: data.predicted_class,
        confidence: data.confidence,
        model: data.model_used,
        modelName: data.model_display_name,
        fileName: file.name,
        thumb: previewRef.current && !previewFailed ? makeThumb(previewRef.current) : null,
      });
    } catch (err) {
      if (err.status === -1) {
        setPhase('idle');
      } else {
        setError(err.message);
        setPhase('error');
        if (err.status === 0 || err.status === 503) refresh();
      }
    } finally {
      requestRef.current = null;
    }
  };

  const cancel = () => requestRef.current?.abort();

  const noModels = !models.loading && availableModels.length === 0;
  const accept = upload.extensions.map((e) => `.${e}`).join(',');

  return (
    <div className="container page">
      <PageHeader eyebrow="Workspace" title="Classify an image" />

      {models.error && (
        <Notice tone="error" title="Server not reachable" action={<button className="btn btn-ghost btn-sm" onClick={refresh}>Retry</button>}>
          Start it with <code>python -m backend.serve</code>.
        </Notice>
      )}
      {!models.error && noModels && (
        <Notice tone="warning" title="No models loaded">
          Add the <code>.pt</code> files to <code>checkpoints/</code> and restart the server.
        </Notice>
      )}

      <div className="workspace">
        {/* ── Left: input ─────────────────────────────────────────── */}
        <div className="workspace-input">
          <Card className="panel">
            <h2 className="panel-title">1. Image</h2>
            {!file ? (
              <div
                className={`dropzone ${dragActive ? 'active' : ''}`}
                onDragOver={(e) => {
                  e.preventDefault();
                  setDragActive(true);
                }}
                onDragLeave={() => setDragActive(false)}
                onDrop={onDrop}
              >
                <ImageUp size={32} aria-hidden="true" />
                <p>
                  <strong>Drag and drop an aerial image</strong>
                  <br />
                  <span className="muted">
                    {upload.extensions.map((e) => e.toUpperCase()).join(', ')} · up to {upload.max_mb} MB
                  </span>
                </p>
                <button type="button" className="btn btn-secondary" onClick={() => inputRef.current?.click()}>
                  Browse files
                </button>
              </div>
            ) : (
              <div className="file-preview">
                <div className="preview-frame">
                  {previewFailed ? (
                    <div className="preview-fallback">
                      <ImageOff size={28} aria-hidden="true" />
                      <span>This browser cannot preview {extensionOf(file.name).toUpperCase()} files. The server can still classify it.</span>
                    </div>
                  ) : (
                    <img ref={previewRef} src={previewUrl} alt={`Preview of ${file.name}`} onError={() => setPreviewFailed(true)} />
                  )}
                </div>
                <div className="file-meta">
                  <div>
                    <div className="file-name" title={file.name}>{file.name}</div>
                    <div className="muted small">{bytes(file.size)}</div>
                  </div>
                  <div className="file-actions">
                    <button type="button" className="btn btn-ghost btn-sm" onClick={() => inputRef.current?.click()} disabled={busy}>
                      <RefreshCw size={14} aria-hidden="true" /> Replace
                    </button>
                    <button type="button" className="btn btn-ghost btn-sm" onClick={clearFile} disabled={busy}>
                      <Trash2 size={14} aria-hidden="true" /> Remove
                    </button>
                  </div>
                </div>
              </div>
            )}
            <input
              ref={inputRef}
              type="file"
              accept={accept}
              className="sr-only"
              aria-label="Choose an aerial image"
              onChange={(e) => {
                acceptFile(e.target.files?.[0]);
                e.target.value = '';
              }}
            />
            {fileError && <Notice tone="error">{fileError}</Notice>}

            <div className="samples">
              <span className="muted small">Or try a sample:</span>
              <div className="sample-strip">
                {SAMPLE_CLASSES.map((name) => (
                  <button key={name} type="button" className="sample-btn" onClick={() => loadSample(name)} disabled={busy} title={CLASS_INFO[name].label}>
                    <img src={sampleUrl(name)} alt={CLASS_INFO[name].label} loading="lazy" />
                  </button>
                ))}
              </div>
            </div>
          </Card>

        </div>

        {/* ── Right: results ──────────────────────────────────────── */}
        <div className="workspace-output" aria-live="polite">
          <Card className="panel">
            <h2 className="panel-title">2. Model</h2>
            {models.loading && !models.data ? (
              <p className="muted">Checking available models…</p>
            ) : (
              <div className="model-options" role="radiogroup" aria-label="Model">
                {modelList.map((m) => (
                  <label key={m.name} className={`model-option ${model === m.name ? 'selected' : ''} ${m.available ? '' : 'disabled'}`}>
                    <input
                      type="radio"
                      name="model"
                      value={m.name}
                      checked={model === m.name}
                      disabled={!m.available || busy}
                      onChange={() => {
                        setModel(m.name);
                        setPreferredModel(m.name);
                      }}
                    />
                    <ModelDot name={m.name} />
                    <span className="model-option-name">{m.display_name}</span>
                    <span className="model-option-meta">
                      {m.available ? (m.supports_gradcam ? 'Grad-CAM' : 'No Grad-CAM') : 'Not loaded'}
                    </span>
                  </label>
                ))}
              </div>
            )}
            <label className={`switch ${selected?.supports_gradcam ? '' : 'disabled'}`}>
              <input
                type="checkbox"
                checked={wantGradcam && !!selected?.supports_gradcam}
                disabled={!selected?.supports_gradcam || busy}
                onChange={(e) => setWantGradcam(e.target.checked)}
              />
              <span className="switch-track" aria-hidden="true" />
              <span>
                Grad-CAM heatmap
                {selected && !selected.supports_gradcam && <span className="muted small"> (not for {selected.display_name})</span>}
              </span>
            </label>

            <div className="classify-actions">
            {busy ? (
              <>
                <div className="progress" aria-live="polite">
                  <div className="progress-label">
                    <LoaderCircle size={16} className="spin" aria-hidden="true" />
                    {phase === 'uploading' ? `Uploading… ${Math.round(progress * 100)}%` : `Running ${selected?.display_name || 'model'}…`}
                  </div>
                  <div className={`progress-track ${phase === 'processing' ? 'indeterminate' : ''}`}>
                    <div className="progress-fill" style={{ width: `${phase === 'uploading' ? progress * 100 : 100}%` }} />
                  </div>
                </div>
                <button type="button" className="btn btn-ghost" onClick={cancel}>
                  Cancel
                </button>
              </>
            ) : (
              <button type="button" className="btn btn-primary btn-lg btn-block" onClick={classify} disabled={!file || !model}>
                <ScanSearch size={18} aria-hidden="true" />
                {result ? 'Classify again' : 'Classify image'}
              </button>
            )}
            </div>
          </Card>

          {phase === 'error' && error && <Notice tone="error" title="Classification failed">{error}</Notice>}

          {!result && phase !== 'error' && (
            <Card className="panel empty-result">
              <ScanSearch size={36} aria-hidden="true" />
              <h3>{busy ? 'Analysing image…' : 'Results appear here'}</h3>
            </Card>
          )}

          {result && (
            <>
              <Card className="panel result-hero">
                <div className="result-main">
                  <p className="eyebrow">Predicted land use</p>
                  <h2 className="result-class">{classLabel(result.predicted_class)}</h2>
                  <p className="muted">{CLASS_INFO[result.predicted_class]?.description}</p>
                  <div className="result-meta">
                    <span><ModelDot name={result.model_used} /> {result.model_display_name}</span>
                    <span><Clock size={14} aria-hidden="true" /> {ms(result.processing_ms)}</span>
                    <span><Cpu size={14} aria-hidden="true" /> {result.device.toUpperCase()}</span>
                    <span className="mono">{result.image_size[0]}×{result.image_size[1]} px</span>
                  </div>
                </div>
                <ConfidenceRing value={result.confidence} />
              </Card>

              <Card className="panel">
                <h3 className="panel-title">Top-3 predictions</h3>
                <ol className="top3">
                  {result.top3.map((p, i) => (
                    <li key={p.class} className={i === 0 ? 'first' : ''}>
                      <div className="top3-row">
                        <span>{classLabel(p.class)}</span>
                        <span className="mono">{p.confidence.toFixed(2)}%</span>
                      </div>
                      <div className="bar-track">
                        <div className="bar-fill" style={{ width: `${Math.max(p.confidence, 0.5)}%` }} />
                      </div>
                    </li>
                  ))}
                </ol>
              </Card>

              <Card className="panel">
                <div className="panel-title-row">
                  <h3 className="panel-title">Grad-CAM explanation</h3>
                  {result.gradcam && (
                    <a className="btn btn-ghost btn-sm" href={`data:image/png;base64,${result.gradcam}`} download={`gradcam_${result.model_used}_${result.predicted_class}.png`}>
                      <Download size={14} aria-hidden="true" /> Download
                    </a>
                  )}
                </div>
                {result.gradcam ? (
                  <>
                    <div className="cam-grid">
                      <figure>
                        <div className="cam-frame">
                          {previewFailed ? (
                            <div className="preview-fallback small"><ImageOff size={20} aria-hidden="true" />Preview unavailable</div>
                          ) : (
                            <img src={previewUrl} alt="Model input (resized to a square)" />
                          )}
                        </div>
                        <figcaption>Input</figcaption>
                      </figure>
                      <figure>
                        <div className="cam-frame">
                          {previewFailed ? (
                            <img src={`data:image/png;base64,${result.gradcam}`} alt="Grad-CAM overlay" />
                          ) : (
                            <>
                              <img src={previewUrl} alt="" aria-hidden="true" />
                              <img className="cam-heat" src={`data:image/png;base64,${result.heatmap}`} alt="Grad-CAM heatmap overlay" style={{ opacity }} />
                            </>
                          )}
                        </div>
                        <figcaption>Grad-CAM</figcaption>
                      </figure>
                    </div>
                    {!previewFailed && (
                      <label className="slider">
                        <span className="small">Heatmap opacity</span>
                        <input type="range" min="0" max="1" step="0.05" value={opacity} onChange={(e) => setOpacity(Number(e.target.value))} />
                        <span className="mono small">{Math.round(opacity * 100)}%</span>
                      </label>
                    )}
                    <div className="cam-scale" aria-hidden="true">
                      <span>low</span>
                      <div className="cam-scale-bar" />
                      <span>high influence</span>
                    </div>
                  </>
                ) : (
                  <p className="muted">
                    {result.supports_gradcam
                      ? 'Grad-CAM was switched off for this run.'
                      : `Not available for ${result.model_display_name}.`}
                  </p>
                )}
              </Card>
            </>
          )}
        </div>
      </div>
    </div>
  );
}

function ConfidenceRing({ value }) {
  const r = 42;
  const c = 2 * Math.PI * r;
  return (
    <div className="ring" role="img" aria-label={`Confidence ${value.toFixed(1)} percent`}>
      <svg viewBox="0 0 100 100">
        <circle cx="50" cy="50" r={r} className="ring-bg" />
        <circle cx="50" cy="50" r={r} className="ring-fg" strokeDasharray={c} strokeDashoffset={c * (1 - value / 100)} />
      </svg>
      <div className="ring-text">
        <span className="ring-value">{value.toFixed(1)}%</span>
        <span className="ring-label">confidence</span>
      </div>
    </div>
  );
}
