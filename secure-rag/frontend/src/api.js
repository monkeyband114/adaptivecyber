// Thin API client. URLs are relative — the Vite dev server proxies /api to the
// Flask backend (see vite.config.js), so no host is hard-coded here. Same
// convention as ilrs-engine's frontend/src/api.js.

async function request(path, { method = 'GET', body, headers } = {}) {
  const res = await fetch(path, {
    method,
    headers: {
      ...(body ? { 'Content-Type': 'application/json' } : {}),
      ...(headers || {}),
    },
    body: body ? JSON.stringify(body) : undefined,
  })
  const data = await res.json().catch(() => ({}))
  if (!res.ok) throw new Error(data.error || `${method} ${path} failed (${res.status})`)
  return data
}

export const getHealth = () => request('/api/health')
export const inspectPrompt = (prompt, role) =>
  request('/api/inspect', { method: 'POST', body: { prompt, role } })
export const queryPrompt = (prompt, role) =>
  request('/api/query', { method: 'POST', body: { prompt, role } })
export const getRecommendation = () => request('/api/recommendation')
export const getAudit = (token, limit = 25) =>
  request(`/api/audit?limit=${limit}`, { headers: { 'X-Admin-Token': token } })
export const rebuildIndex = (token) =>
  request('/api/ingest', { method: 'POST', headers: { 'X-Admin-Token': token } })
