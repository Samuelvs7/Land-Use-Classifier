import { useEffect, useState } from 'react';

// Minimal hash router: "#/classify" → "classify". Works with any static host
// and with Flask's SPA fallback, without adding a routing dependency.
export const ROUTES = [
  { id: 'home', label: 'Overview' },
  { id: 'dashboard', label: 'Dashboard' },
  { id: 'classify', label: 'Classify' },
  { id: 'explainability', label: 'Explainability' },
  { id: 'dataset', label: 'Dataset' },
];

const VALID = new Set(ROUTES.map((r) => r.id));

function current() {
  const id = window.location.hash.replace(/^#\/?/, '').split(/[/?]/)[0];
  return VALID.has(id) ? id : 'home';
}

export function useRoute() {
  const [route, setRoute] = useState(current);
  useEffect(() => {
    const onChange = () => setRoute(current());
    window.addEventListener('hashchange', onChange);
    return () => window.removeEventListener('hashchange', onChange);
  }, []);
  return route;
}

export const href = (id) => `#/${id === 'home' ? '' : id}`;
