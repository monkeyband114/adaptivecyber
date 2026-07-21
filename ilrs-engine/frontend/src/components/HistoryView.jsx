// History of persisted assessments (GET /api/assessments).

import { band } from './ResultsView.jsx'

const ARCH = {
  public_llm: 'Public LLM',
  private_llm: 'Private LLM',
  rag: 'RAG',
  federated: 'Federated',
}

export default function HistoryView({ assessments, onRefresh }) {
  return (
    <div className="card">
      <h2>Saved assessments</h2>
      {!assessments?.length ? (
        <div className="empty">
          No saved assessments yet. Score a deployment and choose “Save to history”.
        </div>
      ) : (
        <table>
          <thead>
            <tr>
              <th>Name</th>
              <th>Architecture</th>
              <th className="num">ILRS</th>
              <th>Band</th>
              <th className="num">DCR</th>
              <th className="num">IPR</th>
              <th className="num">PLR</th>
              <th className="num">RCR</th>
              <th className="num">TDR</th>
              <th>Created</th>
            </tr>
          </thead>
          <tbody>
            {assessments.map((a) => {
              const b = band(a.ilrs)
              return (
                <tr key={a.id}>
                  <td>{a.label || <span className="muted">Untitled #{a.id}</span>}</td>
                  <td>{ARCH[a.architecture] || a.architecture}</td>
                  <td className="num"><strong>{a.ilrs.toFixed(1)}</strong></td>
                  <td>
                    <span className="band" style={{ color: b.color }}>
                      <span className="dot" style={{ background: b.color }} aria-hidden="true" />
                      {b.label}
                    </span>
                  </td>
                  {['DCR', 'IPR', 'PLR', 'RCR', 'TDR'].map((d) => (
                    <td className="num muted" key={d}>{a.subscores[d].toFixed(0)}</td>
                  ))}
                  <td className="muted">
                    {new Date(a.created_at).toLocaleString()}
                  </td>
                </tr>
              )
            })}
          </tbody>
        </table>
      )}
      <div className="weights-foot">
        <span className="muted">{assessments?.length || 0} assessment(s)</span>
        <button className="ghost" onClick={onRefresh}>Refresh</button>
      </div>
    </div>
  )
}
