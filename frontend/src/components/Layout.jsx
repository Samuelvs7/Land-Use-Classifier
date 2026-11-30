import { useEffect, useState } from 'react';
import { Menu, X } from 'lucide-react';
import { ROUTES, href } from '../lib/router';
import { StatusBadge } from './ui';

export function Logo() {
  return (
    <a href={href('home')} className="logo" aria-label="AeroClassify home">
      <svg viewBox="0 0 32 32" width="26" height="26" aria-hidden="true">
        <rect width="32" height="32" rx="8" fill="var(--surface-2)" />
        <g fill="none" stroke="var(--accent)" strokeWidth="2">
          <rect x="7" y="7" width="8" height="8" rx="1.5" />
          <rect x="17" y="7" width="8" height="8" rx="1.5" opacity=".55" />
          <rect x="7" y="17" width="8" height="8" rx="1.5" opacity=".55" />
          <rect x="17" y="17" width="8" height="8" rx="1.5" />
        </g>
      </svg>
      <span>AeroClassify</span>
    </a>
  );
}

export function Navbar({ route }) {
  const [open, setOpen] = useState(false);

  useEffect(() => setOpen(false), [route]);

  useEffect(() => {
    if (!open) return undefined;
    const onKey = (e) => e.key === 'Escape' && setOpen(false);
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [open]);

  return (
    <header className="navbar">
      <div className="navbar-inner container">
        <Logo />
        <nav id="main-nav" className={`nav-links ${open ? 'open' : ''}`} aria-label="Main">
          {ROUTES.map((r) => (
            <a key={r.id} href={href(r.id)} className={route === r.id ? 'active' : ''} aria-current={route === r.id ? 'page' : undefined}>
              {r.label}
            </a>
          ))}
        </nav>
        <div className="navbar-right">
          <StatusBadge compact />
          <a href={href('classify')} className="btn btn-primary btn-sm nav-cta">
            Classify image
          </a>
          <button
            type="button"
            className="icon-btn nav-toggle"
            aria-label={open ? 'Close menu' : 'Open menu'}
            aria-expanded={open}
            aria-controls="main-nav"
            onClick={() => setOpen((o) => !o)}
          >
            {open ? <X size={20} /> : <Menu size={20} />}
          </button>
        </div>
      </div>
    </header>
  );
}

export function Footer() {
  return (
    <footer className="footer">
      <div className="container footer-inner">
        <div className="footer-brand">
          <Logo />
          <p className="muted small">Land-use classification from aerial imagery.</p>
        </div>
        <div className="footer-cols">
          <div>
            <h4>Platform</h4>
            <a href={href('dashboard')}>Dashboard</a>
            <a href={href('classify')}>Classify</a>
            <a href={href('explainability')}>Explainability</a>
            <a href={href('dataset')}>Dataset</a>
          </div>
          <div>
            <h4>Source</h4>
            <a href="https://github.com/Samuelvs7/Land-Use-Classifier" target="_blank" rel="noreferrer">
              GitHub repository
            </a>
            <a href="http://weegee.vision.ucmerced.edu/datasets/landuse.html" target="_blank" rel="noreferrer">
              UC Merced dataset
            </a>
          </div>
        </div>
      </div>
    </footer>
  );
}
