import { Activity, Boxes, Database, Gauge, History, ScanSearch, Server, Trash2 } from 'lucide-react';
import { useBackend, useServerStatus } from '../context/BackendContext';
import { MODEL_COLORS, MODEL_ORDER, classLabel, millions, ms, pct } from '../lib/format';
import { href } from '../lib/router';
import { GroupedBarChart, HBarChart } from '../components/Charts';
import { Card, ModelDot, Notice, PageHeader, Pill, Resource, Stat, StatusBadge } from '../components/ui';

const STATUS_HINT = {
  ready: 'All loaded',
  degraded: 'Some missing',
  unavailable: 'No checkpoints found',
  offline: 'Server offline',
  loading: 'Checking…',
};

export default function Dashboard() {
  const { health, modelList, evaluation, metrics, split, history, clearHistory, refresh } = useBackend();
  const status = useServerStatus();
  const names = Object.fromEntries(modelList.map((m) => [m.name, m.display_name]));
  const label = (n) => names[n] || n;

  return (
    <div className="container page">
      <PageHeader
        eyebrow="Dashboard"
        title="Overview"
        actions={
          <a href={href('classify')} className="btn btn-primary">
            <ScanSearch size={16} aria-hidden="true" /> New classification
          </a>
        }
      />

      <div className="grid grid-4">
        <Stat label="Classes" value="21" icon={Boxes} />
        <Stat
          label="Models loaded"
          value={health.data ? `${health.data.models_loaded} / ${health.data.models_expected}` : '—'}
          hint={STATUS_HINT[status]}
          icon={Server}
        />
        <Stat label="Dataset" value="2,100" hint={split ? `${split.train} / ${split.val} / ${split.test} split` : 'images'} icon={Database} />
        <Stat
          label="Best accuracy"
          value={evaluation ? pct(evaluation.best_accuracy) : '—'}
          hint={evaluation ? label(evaluation.best_model) : undefined}
          icon={Gauge}
        />
      </div>

      <div className="grid grid-dash section">
        <Card>
          <div className="panel-title-row">
            <h2 className="panel-title">Model status</h2>
            <StatusBadge />
          </div>
          {health.error ? (
            <Notice tone="error" title="Backend offline" action={<button className="btn btn-ghost btn-sm" onClick={refresh}>Retry</button>}>
              Start it with <code>python -m backend.app</code>.
            </Notice>
          ) : (
            <table className="table">
              <thead>
                <tr><th>Model</th><th>Status</th><th>Val. acc.</th><th>Params</th><th>Grad-CAM</th></tr>
              </thead>
              <tbody>
                {modelList.map((m) => (
                  <tr key={m.name}>
                    <td><ModelDot name={m.name} /> {m.display_name}{m.is_default && <Pill tone="accent">default</Pill>}</td>
                    <td>{m.available ? <Pill tone="success">Loaded</Pill> : <Pill tone="warning">{m.status}</Pill>}</td>
                    <td className="mono">{m.val_accuracy != null ? pct(m.val_accuracy) : '—'}</td>
                    <td className="mono">{millions(m.parameters)}</td>
                    <td>{m.supports_gradcam ? 'Yes' : 'No'}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
          {health.data && <p className="muted xsmall">Device: {health.data.device.toUpperCase()}</p>}
        </Card>

        <Card>
          <div className="panel-title-row">
            <h2 className="panel-title"><History size={16} aria-hidden="true" /> Recent classifications</h2>
            {history.length > 0 && (
              <button type="button" className="btn btn-ghost btn-sm" onClick={clearHistory}>
                <Trash2 size={14} aria-hidden="true" /> Clear
              </button>
            )}
          </div>
          {history.length === 0 ? (
            <div className="empty-inline">
              <Activity size={22} aria-hidden="true" />
              <p className="muted">No classifications yet.</p>
              <a href={href('classify')} className="btn btn-secondary btn-sm">Classify an image</a>
            </div>
          ) : (
            <ul className="history">
              {history.map((h) => (
                <li key={h.id}>
                  {h.thumb ? <img src={h.thumb} alt="" /> : <span className="history-thumb" />}
                  <div className="history-main">
                    <strong>{classLabel(h.predicted)}</strong>
                    <span className="muted xsmall" title={h.fileName}>{h.fileName}</span>
                  </div>
                  <div className="history-side">
                    <span className="mono">{h.confidence.toFixed(1)}%</span>
                    <span className="muted xsmall"><ModelDot name={h.model} /> {h.modelName}</span>
                  </div>
                </li>
              ))}
            </ul>
          )}
        </Card>
      </div>

      <Resource state={metrics} label="evaluation results" onRetry={refresh}>
        {evaluation && (
          <div className="grid grid-2 section">
            <Card>
              <h2 className="panel-title">Test performance</h2>
              <GroupedBarChart
                domain={[0.9, 1]}
                format={(v, precise) => (precise ? pct(v) : `${(v * 100).toFixed(0)}%`)}
                groups={[
                  ['accuracy', 'Accuracy'],
                  ['precision_macro', 'Precision'],
                  ['recall_macro', 'Recall'],
                  ['f1_macro', 'F1'],
                ].map(([key, lbl]) => ({ key, label: lbl, values: Object.fromEntries(MODEL_ORDER.map((n) => [n, evaluation.models[n]?.[key]])) }))}
                series={MODEL_ORDER.map((n) => ({ key: n, label: label(n), color: MODEL_COLORS[n] }))}
              />
            </Card>
            <Card>
              <h2 className="panel-title">Latency</h2>
              <HBarChart
                items={MODEL_ORDER.filter((n) => evaluation.models[n]).map((n) => ({ key: n, label: label(n), value: evaluation.models[n].inference_time_ms, color: MODEL_COLORS[n] }))}
                format={ms}
              />
              <h2 className="panel-title spaced">Parameters</h2>
              <HBarChart
                items={MODEL_ORDER.filter((n) => evaluation.models[n]).map((n) => ({ key: n, label: label(n), value: evaluation.models[n].total_params, color: MODEL_COLORS[n] }))}
                format={millions}
              />
            </Card>
          </div>
        )}
      </Resource>
    </div>
  );
}
