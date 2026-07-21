// Thin API client. All URLs are relative — the Vite dev server proxies /api to
// the Flask backend (see vite.config.js), so no host is hard-coded here.

async function request(path, { method = 'GET', body } = {}) {
  const res = await fetch(path, {
    method,
    headers: body ? { 'Content-Type': 'application/json' } : undefined,
    body: body ? JSON.stringify(body) : undefined,
  })
  const data = await res.json().catch(() => ({}))
  if (!res.ok) throw new Error(data.error || `${method} ${path} failed (${res.status})`)
  return data
}

export const getHealth = () => request('/api/health')
export const scoreConfig = (config, weights) =>
  request('/api/score', { method: 'POST', body: { config, weights } })
export const getWeights = () => request('/api/weights')
export const putWeights = (weights) =>
  request('/api/weights', { method: 'PUT', body: { weights } })
export const saveAssessment = (config, weights, label) =>
  request('/api/assessments', { method: 'POST', body: { config, weights, label } })
export const listAssessments = () => request('/api/assessments')
