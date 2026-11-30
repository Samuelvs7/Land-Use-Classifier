import { useEffect, useRef } from 'react';
import { BackendProvider } from './context/BackendContext';
import { ROUTES, useRoute } from './lib/router';
import { Footer, Navbar } from './components/Layout';
import Home from './pages/Home';
import Dashboard from './pages/Dashboard';
import Classify from './pages/Classify';
import Explainability from './pages/Explainability';
import Dataset from './pages/Dataset';

const PAGES = {
  home: Home,
  dashboard: Dashboard,
  classify: Classify,
  explainability: Explainability,
  dataset: Dataset,
};

export default function App() {
  const route = useRoute();
  const mainRef = useRef(null);
  const first = useRef(true);
  const Page = PAGES[route];

  // On navigation: scroll to top, update the title and move focus for screen readers.
  useEffect(() => {
    const label = ROUTES.find((r) => r.id === route)?.label;
    document.title = route === 'home' ? 'AeroClassify — Land Use Intelligence' : `${label} · AeroClassify`;
    if (first.current) {
      first.current = false;
      return;
    }
    window.scrollTo(0, 0);
    mainRef.current?.focus({ preventScroll: true });
  }, [route]);

  return (
    <BackendProvider>
      <a href="#main" className="skip-link" onClick={(e) => { e.preventDefault(); mainRef.current?.focus(); }}>
        Skip to content
      </a>
      <Navbar route={route} />
      <main id="main" ref={mainRef} tabIndex={-1}>
        <Page />
      </main>
      <Footer />
    </BackendProvider>
  );
}
