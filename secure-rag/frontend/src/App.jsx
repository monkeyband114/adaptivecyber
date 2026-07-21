import { useEffect, useState } from 'react'
import {
  getHealth, queryPrompt, getRecommendation, getAudit, rebuildIndex,
} from './api'
import PromptConsole from './components/PromptConsole.jsx'
import ResultView from './components/ResultView.jsx'
import RecommendationPanel from './components/RecommendationPanel.jsx'
import AuditView from './components/AuditView.jsx'

const ROLES = ['employee', 'engineer', 'hr', 'finance', 'admin']

export default function App() {
  const [health, setHealth] = useState(null)
  const [role, setRole] = useState('employee')
  const [prompt, setPrompt] = useState('')
  const [result, setResult] = useState(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [rec, setRec] = useState(null)
  const [adminToken, setAdminToken] = useState('dev-admin-token')
  const [audit, setAudit] = useState(null)

  useEffect(() => { getHealth().then(setHealth).catch(() => {}) }, [])
  useEffect(() => { getRecommendation().then(setRec).catch(() => {}) }, [])

  async function onSubmit() {
    setError(''); setResult(null); setBusy(true)
    try {
      setResult(await queryPrompt(prompt, role))
    } catch (e) {
      setError(e.message)
    } finally {
      setBusy(false)
    }
  }

  async function refreshAudit() {
    try { setAudit(await getAudit(adminToken)) }
    catch (e) { setError(e.message) }
  }

  async function onReindex() {
    setError('')
    try {
      const r = await rebuildIndex(adminToken)
      alert(`Reindexed: ${r.n_chunks} chunks from ${r.n_docs} docs`)
    } catch (e) { setError(e.message) }
  }

  return (
    <div className="app">
      <header>
        <h1>secure-rag</h1>
        <p className="sub">
          Private LLM + RAG behind a prompt-inspection security middleware.
          Every prompt is scored for information-leakage risk before it can
          reach retrieval or generation.
        </p>
        {health && (
          <div className="status">
            <span className={health.classifier_loaded ? 'ok' : 'bad'}>
              classifier {health.classifier_loaded ? 'ready' : 'not trained'}
            </span>
            <span className={health.index_built ? 'ok' : 'bad'}>
              index {health.index_built ? 'built' : 'missing'}
            </span>
            <span>τ = {health.tau}</span>
            <span>LLM: {health.llm_model} ({health.gen_mode})</span>
          </div>
        )}
      </header>

      {error && <div className="error">{error}</div>}

      <div className="grid">
        <section className="col">
          <PromptConsole
            prompt={prompt} setPrompt={setPrompt}
            role={role} setRole={setRole} roles={ROLES}
            onSubmit={onSubmit} busy={busy}
          />
          <ResultView result={result} />
        </section>

        <aside className="col">
          <RecommendationPanel rec={rec} />
          <AuditView
            audit={audit} onRefresh={refreshAudit} onReindex={onReindex}
            adminToken={adminToken} setAdminToken={setAdminToken}
          />
        </aside>
      </div>

      <footer>
        Residual-risk control — reduces, never eliminates, leakage risk. All
        decisions are audited. Synthetic/public data only.
      </footer>
    </div>
  )
}
