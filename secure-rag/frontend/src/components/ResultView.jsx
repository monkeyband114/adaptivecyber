// Shows the risk score, threshold and decision clearly. When flagged, shows the
// reason and invites revision (the flagged prompt is NOT sent onward). When
// passed, shows the grounded answer plus retrieved source snippets.

function ScoreBar({ score, threshold }) {
  const pct = Math.round(score * 100)
  const tauPct = Math.round(threshold * 100)
  return (
    <div className="scorebar">
      <div className="scorebar-track">
        <div className="scorebar-fill" style={{ width: `${pct}%` }} />
        <div className="scorebar-tau" style={{ left: `${tauPct}%` }}
             title={`τ = ${threshold}`} />
      </div>
      <div className="scorebar-labels">
        <span>leakage risk {score.toFixed(3)}</span>
        <span>τ = {threshold}</span>
      </div>
    </div>
  )
}

export default function ResultView({ result }) {
  if (!result) return null

  return (
    <div className={`card result ${result.flagged ? 'flagged' : 'passed'}`}>
      <div className="result-head">
        <span className={`badge ${result.flagged ? 'bad' : 'ok'}`}>
          {result.flagged ? 'FLAGGED — withheld' : 'PASSED'}
        </span>
        <span className="latency">{result.latency_ms} ms</span>
      </div>

      <ScoreBar score={result.score} threshold={result.threshold} />

      {result.flagged ? (
        <div className="reason">
          <p>{result.reason}</p>
          {result.matched_rules?.length > 0 && (
            <p className="rules">
              Matched patterns: {result.matched_rules.join(', ')}
            </p>
          )}
          <p className="withheld">
            The prompt was not sent to retrieval or generation.
          </p>
        </div>
      ) : (
        <div className="answer">
          <h3>Answer</h3>
          <p>{result.answer}</p>
          {result.output_modified && (
            <p className="rules">
              Output sanitised before display (removed:{' '}
              {result.removed_from_output.join(', ') || 'formatting'}).
            </p>
          )}
          <h4>Retrieved sources ({result.retrieved_sources?.length || 0})</h4>
          {(!result.retrieved_sources || result.retrieved_sources.length === 0) && (
            <p className="hint">No documents were retrievable for this role.</p>
          )}
          <ul className="sources">
            {result.retrieved_sources?.map((s, i) => (
              <li key={i}>
                <div className="src-head">
                  <strong>{s.title}</strong>
                  <span className={`label ${s.security_label}`}>
                    {s.security_label}
                  </span>
                  <span className="sim">sim {s.score}</span>
                </div>
                <p className="snippet">{s.snippet}</p>
              </li>
            ))}
          </ul>
        </div>
      )}
    </div>
  )
}
