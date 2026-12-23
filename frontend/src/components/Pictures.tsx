import React from "react";

/** Blue for negative, orange for positive, like the weight lines. */
function shade(v: number, peak: number): string {
  const a = Math.min(1, Math.abs(v) / (peak || 1));
  return `rgba(${v < 0 ? "59,130,246" : "245,158,11"},${a.toFixed(3)})`;
}

/** A small 2-D array drawn as coloured squares. */
export const Grid: React.FC<{ rows: number[][]; cell?: number; title?: string }> = ({ rows, cell = 5, title }) => {
  const peak = Math.max(1e-8, ...rows.flat().map(Math.abs));
  return (
    <svg className="grid-pic" width={(rows[0]?.length ?? 0) * cell} height={rows.length * cell}>
      {title && <title>{title}</title>}
      {rows.map((row, r) =>
        row.map((v, c) => <rect key={`${r}:${c}`} x={c * cell} y={r * cell} width={cell} height={cell} fill={shade(v, peak)} />)
      )}
    </svg>
  );
};

/** What a CNN or LSTM/GRU layer produced for the last input. */
export const LayerPictures: React.FC<{ maps?: number[][][]; timeline?: number[][] }> = ({ maps, timeline }) => (
  <>
    {maps && (
      <div className="row-wrap pic-row">
        {maps.map((m, i) => (
          <Grid key={i} rows={m} cell={Math.max(3, Math.floor(34 / m.length))} title={`What filter ${i} saw`} />
        ))}
      </div>
    )}
    {timeline && (
      <div className="pic-row">
        <Grid rows={timeline} cell={Math.max(4, Math.min(14, Math.floor(160 / (timeline[0]?.length || 1))))}
          title="Each row is one unit; left to right is each step of the input" />
      </div>
    )}
  </>
);

/** Click squares to draw the input of a picture model. */
export const PixelGrid: React.FC<{
  width: number;
  values: number[];
  height: number;
  onChange: (values: number[]) => void;
}> = ({ width, height, values, onChange }) => (
  <div className="pixel-grid" style={{ gridTemplateColumns: `repeat(${width}, 1fr)` }} role="group" aria-label="Input picture">
    {Array.from({ length: width * height }, (_, k) => (
      <button type="button" key={k} className={values[k] ? "on" : ""} aria-pressed={!!values[k]}
        aria-label={`Pixel row ${Math.floor(k / width)} column ${k % width}`}
        onClick={() => onChange(Array.from({ length: width * height }, (_, i) => (i === k ? (values[i] ? 0 : 1) : values[i] ?? 0)))} />
    ))}
  </div>
);
