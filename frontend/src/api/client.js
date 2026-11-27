/**
 * API Client — QTroute
 *
 * Endpoints:
 * - POST /api/v1/ingest          — Upload file
 * - GET  /api/v1/ingest/files    — File list
 * - GET  /api/v1/stats           — System stats
 * - POST /api/v1/query           — Query (non-streaming)
 * - POST /api/v1/query/stream    — Query (SSE streaming)
 * - GET  /api/v1/tree/description — Description tree structure
 * - GET  /api/v1/tree/query       — Query tree structure
 */
import axios from 'axios'

const client = axios.create({
  baseURL: '/api/v1',
  timeout: 120000,
})

export default client

/* ─── Ingest ─────────────────────────────────── */

export async function uploadFile(file, onProgress) {
  const fd = new FormData()
  fd.append('file', file)
  return client.post('/ingest', fd, {
    headers: { 'Content-Type': 'multipart/form-data' },
    onUploadProgress: onProgress,
      })
}

export async function getFiles() {
  return client.get('/ingest/files')
}

export async function getStats() {
  return client.get('/stats')
}

/* ─── Query ───────────────────────────────────── */

export async function submitQuery(query, scenario = null, mode = 'report') {
  return client.post('/query', { query, scenario, mode })
}

export async function submitQueryStream(query, onEvent, scenario = null, mode = 'report') {
  const resp = await fetch('/api/v1/query/stream', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ query, scenario, mode }),
  })
  if (!resp.ok) throw new Error('HTTP ' + resp.status)
  const reader = resp.body.getReader()
  const decoder = new TextDecoder()
  let buffer = ''
  while (true) {
    const { done, value } = await reader.read()
    if (done) break
    buffer += decoder.decode(value, { stream: true })
    const lines = buffer.split('\n')
    buffer = lines.pop() || ''
    for (const line of lines) {
      if (!line.startsWith('data: ')) continue
      onEvent(JSON.parse(line.slice(6)))
    }
  }
}

/* ─── Tree ────────────────────────────────────── */

export async function getDescriptionTree() {
  return client.get('/tree/description')
}

export async function getQueryTree(queryId) {
  return client.get(`/tree/query/${queryId}`)
}

/* ─── History ─────────────────────────────────── */

export async function getHistory(limit = 50) {
  return client.get(`/history?limit=${limit}`)
}

