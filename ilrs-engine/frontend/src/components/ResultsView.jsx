// Results: the overall ILRS as a hero figure, the five sub-scores as a
// single-hue horizontal bar chart, and a breakdown table showing WHY.
//
// Chart design notes:
//  * The five sub-scores are one measure across five categories -> the job is
//    "compare magnitude", so the colour job is SEQUENTIAL (one hue), not
//    categorical. One series => no legend box; the title names it.
//  * Values are direct-labelled on every bar, which also satisfies the relief
//    rule and keeps identity off colour-alone.
//  * The breakdown table is the table view (accessibility fallback).

import {
  Bar, BarChart, CartesianGrid, Cell, ResponsiveContainer, Tooltip, XAxis, YAxis,
} from 'recharts'

// Risk bands ship with a LABEL, never colour alone (status colours are reserved).
export function band(score) {
  if (score >= 75) return { label: 'Critical', color: 'var(--critical)' }
  if (score >= 50) return { label: 'Serious', color: 'var(--serious)' }
  if (score >= 25) return { label: 'Moderate', color: 'var(--warning)' }
  return { label: 'Low', color: 'var(--good)' }
}

function Tip({ active, payload }) {
  if (!active || !payload?.length) return null
  const row = payload[0].payload
  return (
    <div className="tip">
      <div className="tip-name">{row.name}</div>
      <div className="muted">
        Sub-score {row.subscore} · weight {(row.weight * 100).toFixed(1)}%
      </div>
      <div className="muted">Contributes {row.weighted_contribution} to ILRS</div>
    </div>
  )
}

export default function ResultsView({ result }) {
  if (!result) {
    return (
      <div className="card">
        <div className="empty">Configure a deployment and score it to see results.</div>
      </div>
    )
  }

  const b = band(result.ilrs)
  const data = result.breakdown

  return (
    <>
      <div className="card">
        <h2>Information Leakage Risk Score</h2>
        <div className="hero">
          <span className="hero-value">{result.ilrs.toFixed(1)}</span>
          <span className="hero-max">/ 100</span>
          <span className="band" style={{ color: b.color }}>
            <span className="dot" style={{ background: b.color }} aria-hidden="true" />
            {b.label} risk
          </span>
        </div>
        {/* Meter: the score against its limit, same ramp as the bars. */}
        <div className="meter" role="img"
             aria-label={`ILRS ${result.ilrs.toFixed(1)} out of 100, ${b.label} risk`}>
          <span style={{ width: `${result.ilrs}%` }} />
        </div>
        <div className="hero-sub">
          Weighted across five dimensions · residual floor {result.floor}/100 enforced
        </div>
      </div>

      <div className="card">
        <h2>Risk sub-scores (0–100)</h2>
        <ResponsiveContainer width="100%" height={260}>
          <BarChart data={data} layout="vertical"
                    margin={{ top: 4, right: 44, bottom: 4, left: 8 }}
                    barCategoryGap={6}>
            <CartesianGrid horizontal={false} stroke="var(--grid)" />
            <XAxis type="number" domain={[0, 100]} tick={{ fill: 'var(--text-muted)', fontSize: 12 }}
                   stroke="var(--axis)" />
            <YAxis type="category" dataKey="dimension" width={44}
                   tick={{ fill: 'var(--text-secondary)', fontSize: 12 }}
                   stroke="var(--axis)" />
            <Tooltip content={<Tip />} cursor={{ fill: 'var(--grid)', opacity: 0.4 }} />
            <Bar dataKey="subscore" fill="var(--series-1)" radius={[0, 4, 4, 0]}
                 isAnimationActive={false}
                 label={{ position: 'right', fill: 'var(--text-secondary)', fontSize: 12 }}>
              {data.map((row) => <Cell key={row.dimension} />)}
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      </div>

      <div className="card">
        <h2>Breakdown — why this score</h2>
        <table>
          <thead>
            <tr>
              <th>Dimension</th>
              <th className="num">Sub-score</th>
              <th className="num">Weight</th>
              <th className="num">Contribution</th>
              <th className="num">Share</th>
            </tr>
          </thead>
          <tbody>
            {data.map((row) => (
              <tr key={row.dimension}>
                <td>
                  <strong>{row.dimension}</strong>{' '}
                  <span className="muted">{row.name}</span>
                </td>
                <td className="num">{row.subscore.toFixed(1)}</td>
                <td className="num">{(row.weight * 100).toFixed(1)}%</td>
                <td className="num">{row.weighted_contribution.toFixed(2)}</td>
                <td className="num">{row.contribution_pct.toFixed(1)}%</td>
              </tr>
            ))}
          </tbody>
          <tfoot>
            <tr>
              <td><strong>ILRS</strong> <span className="muted">Σ wᵢ × Rᵢ</span></td>
              <td className="num muted">—</td>
              <td className="num">100%</td>
              <td className="num"><strong>{result.ilrs.toFixed(2)}</strong></td>
              <td className="num muted">—</td>
            </tr>
          </tfoot>
        </table>
      </div>
    </>
  )
}
