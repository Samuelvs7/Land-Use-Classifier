import { useEffect, useRef, useState } from 'react';

/** Track an element's width so charts keep a constant text size at any width. */
function useWidth(fallback = 640) {
  const ref = useRef(null);
  const [width, setWidth] = useState(fallback);
  useEffect(() => {
    const el = ref.current;
    if (!el) return undefined;
    const update = () => setWidth(Math.max(280, Math.round(el.clientWidth)));
    update();
    const observer = new ResizeObserver(update);
    observer.observe(el);
    return () => observer.disconnect();
  }, []);
  return [ref, width];
}

/**
 * Grouped vertical bars: one group per metric, one bar per series.
 * `domain` sets the y-axis range; when it does not start at 0 a note is shown,
 * so small differences are visible without being misleading.
 */
export function GroupedBarChart({ groups, series, domain = [0, 1], format = (v) => v, height = 260 }) {
  const [lo, hi] = domain;
  const [ref, width] = useWidth();
  const pad = { top: 16, right: 12, bottom: 40, left: 48 };
  const innerW = width - pad.left - pad.right;
  const innerH = height - pad.top - pad.bottom;
  const groupW = innerW / groups.length;
  const barW = Math.max(6, Math.min(36, (groupW - 24) / series.length - 4));
  const y = (v) => pad.top + innerH - ((Math.max(lo, Math.min(hi, v)) - lo) / (hi - lo)) * innerH;
  const ticks = Array.from({ length: 6 }, (_, i) => lo + ((hi - lo) * i) / 5);
  const [hover, setHover] = useState(null);

  return (
    <figure className="chart" ref={ref}>
      <svg viewBox={`0 0 ${width} ${height}`} role="img" aria-label="Grouped bar chart">
        {ticks.map((t) => (
          <g key={t}>
            <line x1={pad.left} x2={width - pad.right} y1={y(t)} y2={y(t)} className="grid-line" />
            <text x={pad.left - 8} y={y(t)} className="axis-label" textAnchor="end" dominantBaseline="middle">
              {format(t)}
            </text>
          </g>
        ))}
        {groups.map((g, gi) => {
          const gx = pad.left + gi * groupW + (groupW - barW * series.length - 4 * (series.length - 1)) / 2;
          return (
            <g key={g.key}>
              {series.map((s, si) => {
                const v = g.values[s.key];
                if (v == null) return null;
                const x = gx + si * (barW + 4);
                const active = hover && hover.g === g.key && hover.s === s.key;
                return (
                  <g key={s.key}>
                    <rect
                      x={x}
                      y={y(v)}
                      width={barW}
                      height={pad.top + innerH - y(v)}
                      rx="3"
                      fill={s.color}
                      opacity={hover && !active ? 0.45 : 1}
                      onMouseEnter={() => setHover({ g: g.key, s: s.key })}
                      onMouseLeave={() => setHover(null)}
                    >
                      <title>{`${s.label} · ${g.label}: ${format(v, true)}`}</title>
                    </rect>
                    {active && (
                      <text x={x + barW / 2} y={y(v) - 6} textAnchor="middle" className="bar-value">
                        {format(v, true)}
                      </text>
                    )}
                  </g>
                );
              })}
              <text x={pad.left + gi * groupW + groupW / 2} y={height - 14} textAnchor="middle" className="axis-label strong">
                {g.label}
              </text>
            </g>
          );
        })}
      </svg>
      <Legend series={series} />
      {lo !== 0 && <figcaption className="chart-note">Y-axis starts at {format(lo)} to make differences visible.</figcaption>}
    </figure>
  );
}

/** Horizontal bars, one per item. Good for latency / parameter comparisons. */
export function HBarChart({ items, format = (v) => v, max }) {
  const top = max ?? Math.max(...items.map((i) => i.value)) * 1.1;
  return (
    <ul className="hbars">
      {items.map((item) => (
        <li key={item.key}>
          <div className="hbar-label">
            <span>{item.label}</span>
            <span className="mono">{format(item.value)}</span>
          </div>
          <div className="hbar-track">
            <div className="hbar-fill" style={{ width: `${(item.value / top) * 100}%`, background: item.color }} />
          </div>
        </li>
      ))}
    </ul>
  );
}

function Legend({ series }) {
  return (
    <ul className="legend">
      {series.map((s) => (
        <li key={s.key}>
          <span className={`legend-swatch ${s.dashed ? 'dashed' : ''}`} style={{ '--swatch': s.color }} />
          {s.label}
        </li>
      ))}
    </ul>
  );
}
