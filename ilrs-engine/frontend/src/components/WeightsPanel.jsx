// Weights panel. Sliders hold RAW weights; the displayed percentages are
// re-normalised live (w_i / Σw) so the profile always sums to 1 — exactly the
// normalisation the backend applies. Re-scoring is triggered on change.

const NAMES = {
  DCR: 'Confidentiality',
  IPR: 'IP exposure',
  PLR: 'Privacy',
  RCR: 'Regulatory',
  TDR: 'Third-party',
}

const DIMS = ['DCR', 'IPR', 'PLR', 'RCR', 'TDR']

export function normalise(raw) {
  const total = DIMS.reduce((s, d) => s + (raw[d] || 0), 0)
  if (total <= 0) return Object.fromEntries(DIMS.map((d) => [d, 0.2]))
  return Object.fromEntries(DIMS.map((d) => [d, (raw[d] || 0) / total]))
}

export default function WeightsPanel({ weights, onChange, onReset, onSaveDefault, busy }) {
  const norm = normalise(weights)

  return (
    <div className="card">
      <h2>Weights (wᵢ)</h2>
      {DIMS.map((d) => (
        <div className="weight-row" key={d}>
          <label htmlFor={`w-${d}`}>
            <strong>{d}</strong> <span className="muted">{NAMES[d]}</span>
          </label>
          <input
            id={`w-${d}`}
            type="range"
            min="0"
            max="100"
            step="1"
            value={Math.round((weights[d] || 0) * 100)}
            onChange={(e) => onChange({ ...weights, [d]: Number(e.target.value) / 100 })}
          />
          <span className="weight-val">{(norm[d] * 100).toFixed(1)}%</span>
        </div>
      ))}
      <div className="weights-foot">
        <span className="muted">
          Normalised to sum to 1 · Σ = {(DIMS.reduce((s, d) => s + norm[d], 0)).toFixed(2)}
        </span>
        <span style={{ display: 'flex', gap: 8 }}>
          <button className="ghost" onClick={onReset} disabled={busy}>Reset</button>
          <button className="ghost" onClick={onSaveDefault} disabled={busy}>
            Save as default
          </button>
        </span>
      </div>
    </div>
  )
}
