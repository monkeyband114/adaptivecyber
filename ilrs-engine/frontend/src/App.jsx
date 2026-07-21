import { useCallback, useEffect, useState } from 'react'
import ConfigForm from './components/ConfigForm.jsx'
import HistoryView from './components/HistoryView.jsx'
import ResultsView from './components/ResultsView.jsx'
import WeightsPanel from './components/WeightsPanel.jsx'
import {
  getHealth, getWeights, listAssessments, putWeights, saveAssessment, scoreConfig,
} from './api.js'

const DEFAULT_CONFIG = {
  architecture: 'public_llm',
  data_sensitivity: 'internal',
  third_party_degree: 'single',
  rag_doc_access_control: 'n/a',
  provider_retention: 'unknown',
  regulatory_exposure: 'none',
  pseudonymisation: false,
  encryption_in_transit: true,
  encryption_at_rest: true,
  finetune_proprietary: false,
  prompt_contains_ip: false,
  data_residency_controlled: false,
  human_review: false,
}

// Strip UI-only keys (e.g. __label) before sending a config to the API.
const cleanConfig = (cfg) =>
  Object.fromEntries(Object.entries(cfg).filter(([k]) => !k.startsWith('__')))

export default function App() {
  const [schema, setSchema] = useState(null)
  const [config, setConfig] = useState(DEFAULT_CONFIG)
  const [weights, setWeights] = useState(null)
  const [defaultWeights, setDefaultWeights] = useState(null)
  const [result, setResult] = useState(null)
  const [assessments, setAssessments] = useState([])
  const [tab, setTab] = useState('assess')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState(null)

  // Bootstrap: schema + stored default weight profile.
  useEffect(() => {
    (async () => {
      try {
        const health = await getHealth()
        setSchema(health.schema)
        if (!health.model_loaded) {
          setError('Model artefact not loaded. Run `python -m ilrs.train` in backend/.')
        }
        const w = await getWeights()
        setWeights(w.weights)
        setDefaultWeights(w.weights)
      } catch (e) {
        setError(`Cannot reach the API — is the Flask backend running? (${e.message})`)
      }
    })()
  }, [])

  const runScore = useCallback(async (cfg, w) => {
    setBusy(true)
    setError(null)
    try {
      setResult(await scoreConfig(cleanConfig(cfg), w))
    } catch (e) {
      setError(e.message)
    } finally {
      setBusy(false)
    }
  }, [])

  // Re-score automatically when weights move and a result is already on screen,
  // so the weights panel feels live.
  useEffect(() => {
    if (result && weights) runScore(config, weights)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [weights])

  const onSave = async () => {
    setBusy(true)
    setError(null)
    try {
      await saveAssessment(cleanConfig(config), weights, config.__label || '')
      setAssessments((await listAssessments()).assessments)
      setTab('history')
    } catch (e) {
      setError(e.message)
    } finally {
      setBusy(false)
    }
  }

  const refreshHistory = async () => {
    try {
      setAssessments((await listAssessments()).assessments)
    } catch (e) {
      setError(e.message)
    }
  }

  useEffect(() => { if (tab === 'history') refreshHistory() }, [tab])

  return (
    <div className="app">
      <header className="header">
        <h1>Information Leakage Risk Score</h1>
        <p>
          Quantifies the information-leakage risk of an LLM deployment as one
          comparable 0–100 score, predicted by a supervised model across five
          weighted dimensions.
        </p>
      </header>

      {error && <div className="notice error" style={{ marginBottom: 16 }}>{error}</div>}

      <div className="tabs" role="tablist">
        <button className="tab" role="tab" aria-selected={tab === 'assess'}
                onClick={() => setTab('assess')}>Assess</button>
        <button className="tab" role="tab" aria-selected={tab === 'history'}
                onClick={() => setTab('history')}>History</button>
      </div>

      {tab === 'assess' ? (
        <div className="layout">
          <div>
            <ConfigForm
              schema={schema}
              config={config}
              onChange={setConfig}
              onScore={() => runScore(config, weights)}
              onSave={onSave}
              busy={busy}
            />
          </div>
          <div>
            <ResultsView result={result} />
            {weights && (
              <WeightsPanel
                weights={weights}
                busy={busy}
                onChange={setWeights}
                onReset={() => setWeights(defaultWeights)}
                onSaveDefault={async () => {
                  const saved = await putWeights(weights)
                  setDefaultWeights(saved.weights)
                  setWeights(saved.weights)
                }}
              />
            )}
          </div>
        </div>
      ) : (
        <HistoryView assessments={assessments} onRefresh={refreshHistory} />
      )}
    </div>
  )
}
