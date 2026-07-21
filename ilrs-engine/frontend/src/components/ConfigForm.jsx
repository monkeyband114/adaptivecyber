// Deployment-configuration form. The field list is driven entirely by the
// schema returned from /api/health, so the UI cannot drift from the backend.

const LABELS = {
  architecture: 'Architecture',
  data_sensitivity: 'Data sensitivity',
  provider_retention: 'Provider data retention',
  regulatory_exposure: 'Regulatory exposure',
  third_party_degree: 'Third-party dependency',
  rag_doc_access_control: 'RAG document access control',
  pseudonymisation: 'Pseudonymisation applied',
  encryption_in_transit: 'Encryption in transit',
  encryption_at_rest: 'Encryption at rest',
  finetune_proprietary: 'Fine-tuned on proprietary data',
  prompt_contains_ip: 'Prompts contain IP',
  data_residency_controlled: 'Data residency controlled',
  human_review: 'Human review of outputs',
}

// Pretty-print enum values: "gdpr_sector" -> "GDPR + sector".
function optionLabel(value) {
  const special = {
    public_llm: 'Public LLM',
    private_llm: 'Private LLM',
    rag: 'RAG',
    federated: 'Federated learning',
    gdpr: 'GDPR',
    gdpr_sector: 'GDPR + sector',
    'n/a': 'Not applicable',
    federated_partners: 'Federation partners',
  }
  if (special[value]) return special[value]
  return value.charAt(0).toUpperCase() + value.slice(1)
}

export default function ConfigForm({ schema, config, onChange, onScore, onSave, busy }) {
  if (!schema) return null

  const selects = schema.fields.filter((f) => f.kind !== 'boolean')
  const booleans = schema.fields.filter((f) => f.kind === 'boolean')
  const isRag = config.architecture === 'rag'

  const set = (name, value) => onChange({ ...config, [name]: value })

  return (
    <div className="card">
      <h2>Deployment configuration</h2>

      {selects.map((f) => {
        // RAG access control is a RAG-only lever; disable it elsewhere so the
        // UI mirrors the labelling rule rather than offering a dead control.
        const disabled = f.name === 'rag_doc_access_control' && !isRag
        const values = f.name === 'rag_doc_access_control' && isRag
          ? f.values.filter((v) => v !== 'n/a')
          : f.values
        return (
          <div className="field" key={f.name}>
            <label htmlFor={f.name}>{LABELS[f.name] || f.name}</label>
            <select
              id={f.name}
              value={disabled ? 'n/a' : config[f.name]}
              disabled={disabled}
              onChange={(e) => set(f.name, e.target.value)}
            >
              {values.map((v) => (
                <option key={v} value={v}>{optionLabel(v)}</option>
              ))}
            </select>
            {disabled && <div className="hint">Applies to RAG deployments only.</div>}
          </div>
        )
      })}

      <div className="field">
        <label>Controls &amp; mitigations</label>
        <div className="checks">
          {booleans.map((f) => (
            <label className="check" key={f.name} title={f.description}>
              <input
                type="checkbox"
                checked={!!config[f.name]}
                onChange={(e) => set(f.name, e.target.checked)}
              />
              <span>{LABELS[f.name] || f.name}</span>
            </label>
          ))}
        </div>
      </div>

      <div className="field">
        <label htmlFor="assessment-label">Assessment name (optional)</label>
        <input
          id="assessment-label"
          type="text"
          placeholder="e.g. Q3 vendor review"
          value={config.__label || ''}
          onChange={(e) => set('__label', e.target.value)}
        />
      </div>

      <button className="primary" onClick={onScore} disabled={busy}>
        {busy ? 'Scoring…' : 'Score deployment'}
      </button>
      <div style={{ height: 8 }} />
      <button className="ghost" style={{ width: '100%' }} onClick={onSave} disabled={busy}>
        Save to history
      </button>
    </div>
  )
}
