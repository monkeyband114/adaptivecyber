// Shows the ILRS architecture recommendation that justifies using this private
// deployment. Pulled from /api/recommendation, which calls ilrs-engine through
// the integration adapter — this is the visible assessment -> runtime link.

export default function RecommendationPanel({ rec }) {
  if (!rec)
    return (
      <div className="card">
        <h2>ILRS recommendation</h2>
        <p className="hint">Loading architecture assessment…</p>
      </div>
    );

  return (
    <div className="card">
      <h2>ILRS recommendation</h2>
      <p className="rec-line">{rec.recommendation}</p>
      <table className="rec-table">
        <thead>
          <tr>
            <th>Architecture</th>
            <th>ILRS</th>
          </tr>
        </thead>
        <tbody>
          {rec.candidates?.map((c) => (
            <tr
              key={c.architecture}
              className={c.architecture === rec.recommended ? "best" : ""}>
              <td>
                {c.architecture}
                {c.architecture === rec.recommended ? " ★" : ""}
              </td>
              <td>{c.ilrs.toFixed(1)}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <p className="hint">
        Scored by ilrs-engine via the integration adapter. Lower is safer;
        secure-rag realises the recommended architecture.
      </p>
    </div>
  );
}
