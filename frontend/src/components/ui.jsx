import { CircleAlert, CircleCheck, Info, LoaderCircle, TriangleAlert } from 'lucide-react';
import { useServerStatus } from '../context/BackendContext';
import { MODEL_COLORS } from '../lib/format';

export function PageHeader({ eyebrow, title, children, actions }) {
  return (
    <header className="page-header">
      <div>
        {eyebrow && <p className="eyebrow">{eyebrow}</p>}
        <h1>{title}</h1>
        {children && <p className="lead">{children}</p>}
      </div>
      {actions && <div className="page-header-actions">{actions}</div>}
    </header>
  );
}

export function Section({ title, description, children, actions, id }) {
  return (
    <section className="section" id={id} aria-labelledby={id ? `${id}-title` : undefined}>
      {(title || actions) && (
        <div className="section-head">
          <div>
            {title && <h2 id={id ? `${id}-title` : undefined}>{title}</h2>}
            {description && <p className="muted">{description}</p>}
          </div>
          {actions}
        </div>
      )}
      {children}
    </section>
  );
}

export function Card({ children, className = '', as: Tag = 'div', ...rest }) {
  return (
    <Tag className={`card ${className}`} {...rest}>
      {children}
    </Tag>
  );
}

export function Stat({ label, value, hint, icon: Icon }) {
  return (
    <Card className="stat">
      <div className="stat-top">
        <span className="stat-label">{label}</span>
        {Icon && <Icon size={16} aria-hidden="true" className="stat-icon" />}
      </div>
      <div className="stat-value">{value}</div>
      {hint && <div className="stat-hint">{hint}</div>}
    </Card>
  );
}

const NOTICE_ICONS = { info: Info, warning: TriangleAlert, error: CircleAlert, success: CircleCheck };

export function Notice({ tone = 'info', title, children, action }) {
  const Icon = NOTICE_ICONS[tone];
  return (
    <div className={`notice notice-${tone}`} role={tone === 'error' ? 'alert' : 'status'}>
      <Icon size={18} aria-hidden="true" />
      <div className="notice-body">
        {title && <strong>{title}</strong>}
        {children && <div>{children}</div>}
      </div>
      {action}
    </div>
  );
}

export function Spinner({ label = 'Loading…' }) {
  return (
    <div className="spinner-row" role="status">
      <LoaderCircle size={18} className="spin" aria-hidden="true" />
      <span>{label}</span>
    </div>
  );
}

/** Renders loading / error states for a resource and children when ready. */
export function Resource({ state, label, children, onRetry }) {
  if (state.loading && !state.data) return <Spinner label={`Loading ${label}…`} />;
  if (state.error)
    return (
      <Notice
        tone="error"
        title={`Could not load ${label}`}
        action={
          onRetry && (
            <button type="button" className="btn btn-ghost btn-sm" onClick={() => onRetry()}>
              Retry
            </button>
          )
        }
      >
        {state.error.message}
      </Notice>
    );
  return children;
}

const STATUS_TEXT = {
  ready: 'All models online',
  degraded: 'Some models offline',
  unavailable: 'No models loaded',
  offline: 'Server offline',
  loading: 'Connecting…',
};

export function StatusBadge({ compact = false }) {
  const status = useServerStatus();
  return (
    <span className={`status status-${status}`} title={STATUS_TEXT[status]}>
      <span className="status-dot" aria-hidden="true" />
      <span className={compact ? 'sr-only-sm' : ''}>{STATUS_TEXT[status]}</span>
    </span>
  );
}

export function Pill({ children, tone = 'neutral' }) {
  return <span className={`pill pill-${tone}`}>{children}</span>;
}

export function ModelDot({ name }) {
  return <span className="model-dot" style={{ background: MODEL_COLORS[name] || 'var(--c-muted)' }} aria-hidden="true" />;
}
