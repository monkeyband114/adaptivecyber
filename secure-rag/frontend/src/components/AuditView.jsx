// Small admin view of the audit log + a reindex button. Admin actions require
// the admin token (matches the backend X-Admin-Token gate).

export default function AuditView({
  audit, onRefresh, onReindex, adminToken, setAdminToken,
}) {
  return (
    <div className="card">
      <h2>Audit log (admin)</h2>
      <label className="field">
        <span>Admin token</span>
        <input value={adminToken} onChange={(e) => setAdminToken(e.target.value)} />
      </label>
      <div className="btnrow">
        <button onClick={onRefresh}>Refresh audit</button>
        <button onClick={onReindex} className="secondary">Rebuild index</button>
      </div>
      {audit && (
        <>
          <p className="hint">{audit.total} decisions logged</p>
          <table className="audit-table">
            <thead>
              <tr><th>time</th><th>role</th><th>score</th><th>decision</th></tr>
            </thead>
            <tbody>
              {audit.entries?.map((e) => (
                <tr key={e.id}>
                  <td title={e.created_at}>{e.created_at?.slice(11, 19)}</td>
                  <td>{e.role}</td>
                  <td>{e.score}</td>
                  <td className={e.decision === 'FLAG' ? 'bad' : 'ok'}>
                    {e.decision}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
          <p className="hint">
            Prompts are stored as SHA-256 hashes + a redacted preview (LLM02).
          </p>
        </>
      )}
    </div>
  )
}
