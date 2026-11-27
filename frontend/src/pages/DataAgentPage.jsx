import React, { useState, useEffect, useRef, useCallback } from 'react'
import { uploadFile, getFiles, getStats } from '../api/client.js'

/**
 * Data Agent Page — Data Pipeline
 *
 * Shows:
 * 1. File upload
 * 2. File list + status
 * 3. Description tree preview
 * 4. System stats
 */
export default function DataAgentPage() {
  const [files, setFiles] = useState([])
  const [stats, setStats] = useState(null)
  const [uploading, setUploading] = useState(false)
  const [uploadProgress, setUploadProgress] = useState(0)
  const [selectedFile, setSelectedFile] = useState(null)
  const [treePreview, setTreePreview] = useState(null)
  const [error, setError] = useState(null)
  const fileInputRef = useRef(null)

  const fetchData = useCallback(async () => {
    try {
      const [s, f] = await Promise.all([getStats(), getFiles()])
      setStats(s.data)
      setFiles(f.data.files || [])
      setError(null)
    } catch (err) {
      setError(`Could not load DataAgent state: ${err.message}`)
    }
  }, [])

  useEffect(() => {
    fetchData()
    const interval = setInterval(fetchData, 3000)
    return () => clearInterval(interval)
  }, [fetchData])

  const handleUpload = async (e) => {
    const file = e.target.files[0]
    if (!file) return
    setUploading(true)
    setUploadProgress(0)
    setTreePreview(null)

    try {
      const res = await uploadFile(file, (progress) => {
        if (progress.total) {
          setUploadProgress(Math.round((progress.loaded / progress.total) * 100))
        }
      })
      // Show tree preview if available
      if (res.data?.tree) {
        setTreePreview(res.data.tree)
      }
      await fetchData()
    } catch (err) {
      setError(`Upload failed: ${err.message}`)
    } finally {
      setUploading(false)
      setUploadProgress(0)
    }
  }

  const handleSelectFile = async (file) => {
    setSelectedFile(file)
    try {
      const res = await getFiles()
      const f = (res.data.files || []).find((x) => x.name === file.name)
      if (f?.tree && f.tree.length > 0) {
        // Single root: use directly; multiple: wrap in virtual root
        if (f.tree.length === 1) {
          setTreePreview(f.tree[0])
        } else {
          setTreePreview({
            node_id: 'virtual_root',
            description: f.name,
            modality: 'text',
            source_file: f.path,
            children: f.tree,
          })
        }
      }
    } catch (err) {
      setError(`Could not load selected file tree: ${err.message}`)
    }
  }

  return (
    <main className="w-full max-w-full">
      {error && <div role="alert" className="mx-8 mt-6 rounded border border-red-300 bg-red-50 p-4 text-red-800">{error}</div>}
      {/* Hero */}
      <section className="px-6 md:px-10 xl:px-16 pt-10 md:pt-14 pb-8 md:pb-10 border-b border-ink-100">
        <div className="max-w-screen-2xl mx-auto">
          <h1 className="font-display text-4xl md:text-5xl font-bold leading-[1.1] tracking-tight text-ink-900">
            Data Pipeline
            <span className="text-ink-300 text-2xl font-normal ml-2">ingest → describe → index</span>
          </h1>
          <p className="mt-4 text-sm text-ink-500 max-w-2xl">
            Ingest multi-source heterogeneous data (CSV, GeoJSON, PDF, Image, TXT). Each file automatically generates a description subtree, registered to HNSW + BM25 retrieval index.
          </p>

          {/* Upload area */}
          <div className="mt-8">
            <input
              ref={fileInputRef}
              type="file"
              onChange={handleUpload}
              accept=".csv,.tsv,.xlsx,.geojson,.json,.pdf,.png,.jpg,.jpeg,.tif,.txt,.md"
              className="hidden"
            />
            <button
              onClick={() => fileInputRef.current?.click()}
              disabled={uploading}
              className="btn-primary w-full md:w-auto"
            >
              {uploading ? `Uploading ${uploadProgress}%` : 'Upload File'}
            </button>
          </div>

          {/* Upload progress */}
          {uploading && (
            <div className="mt-3 h-1 bg-ink-100 max-w-md">
              <div className="h-full bg-ink-900 transition-all" style={{ width: `${uploadProgress}%` }} />
            </div>
          )}
        </div>
      </section>

      {/* Stats Bar */}
      {stats && (
        <section className="px-6 md:px-10 xl:px-16 py-6 border-b border-ink-100 bg-white">
          <div className="max-w-screen-2xl mx-auto flex flex-wrap gap-8">
            {[
              { label: 'Files', value: stats.total_files || files.length },
              { label: 'Nodes', value: stats.total_nodes || stats.total_description_nodes || 0 },
              { label: 'Communities', value: stats.total_communities || 0 },
              { label: 'BM25 Size', value: stats.bm25_size || stats.index_stats?.bm25_size || 0 },
            ].map((s) => (
              <div key={s.label}>
                <div className="text-2xl font-mono font-bold text-ink-900">{s.value}</div>
                <div className="text-[10px] font-mono text-ink-400 uppercase tracking-wider">{s.label}</div>
              </div>
            ))}
          </div>
        </section>
      )}

      {/* Content */}
      <section className="px-6 md:px-10 xl:px-16 py-10 md:py-12">
        <div className="max-w-screen-2xl mx-auto grid grid-cols-1 lg:grid-cols-2 gap-8">
          {/* File List */}
          <div>
            <div className="flex items-center gap-3 mb-4">
              <span className="text-[10px] font-mono text-ink-400 uppercase tracking-widest">Files</span>
              <div className="flex-1 h-px bg-ink-100" />
              <span className="text-[10px] font-mono text-ink-300">{files.length}</span>
            </div>
            <div className="space-y-1">
              {files.length === 0 ? (
                <div className="card-sharp p-8 text-center">
                  <span className="text-xs text-ink-400">No files uploaded yet</span>
                </div>
              ) : (
                files.map((file, idx) => (
                  <div
                    key={idx}
                    className={`flex items-center gap-3 px-3 py-2 cursor-pointer transition-colors ${
                      selectedFile?.name === file.name ? 'bg-ink-900 text-white' : 'hover:bg-ink-50'
                    }`}
                    onClick={() => handleSelectFile(file)}
                  >
                    <FileIcon name={file.name} />
                    <span className={`text-xs font-mono flex-1 truncate ${
                      selectedFile?.name === file.name ? 'text-white' : 'text-ink-700'
                    }`}>
                      {file.name}
                    </span>
                    <StatusBadge status={file.status || 'processed'} />
                    {file.node_count && (
                      <span className={`text-[9px] font-mono ${
                        selectedFile?.name === file.name ? 'text-ink-300' : 'text-ink-400'
                      }`}>
                        {file.node_count} nodes
                      </span>
                    )}
                  </div>
                ))
              )}
            </div>
          </div>

          {/* Tree Preview */}
          <div>
            <div className="flex items-center gap-3 mb-4">
              <span className="text-[10px] font-mono text-ink-400 uppercase tracking-widest">Description Tree</span>
              <div className="flex-1 h-px bg-ink-100" />
            </div>
            <div className="card-sharp p-4 min-h-[300px] max-h-[500px] overflow-y-auto">
              {treePreview ? (
                <TreeNode node={treePreview} depth={0} />
              ) : (
                <div className="flex items-center justify-center h-full">
                  <span className="text-xs text-ink-400">Select a file to preview its description tree</span>
                </div>
              )}
            </div>
          </div>
        </div>
      </section>
    </main>
  )
}

/* ─── Helpers ────────────────────────────────────── */

function FileIcon({ name }) {
  const ext = name.split('.').pop()?.toLowerCase()
  const colors = {
    csv: 'text-emerald-600',
    tsv: 'text-emerald-600',
    xlsx: 'text-emerald-600',
    geojson: 'text-blue-600',
    json: 'text-blue-600',
    pdf: 'text-rose-600',
    png: 'text-violet-600',
    jpg: 'text-violet-600',
    txt: 'text-ink-500',
    md: 'text-ink-500',
  }
  return <span className={`text-xs font-mono ${colors[ext] || 'text-ink-400'}`}>{ext}</span>
}

function StatusBadge({ status }) {
  const colors = {
    processed: 'tag-green',
    processing: 'tag-yellow',
    pending: 'tag',
    error: 'bg-rose-50 text-rose-600 text-[10px] font-mono px-1.5 py-0.5',
  }
  return <span className={colors[status] || 'tag'}>{status}</span>
}

function TreeNode({ node, depth }) {
  const [expanded, setExpanded] = useState(depth < 2)
  const hasChildren = node.children && node.children.length > 0
  const modalityColors = { geo: 'bg-emerald-100 text-emerald-700', image: 'bg-violet-100 text-violet-700', text: 'bg-blue-100 text-blue-700' }
  const mc = modalityColors[node.modality] || 'bg-ink-100 text-ink-600'

  return (
    <div>
      <div
        className={`flex items-center gap-2 py-1.5 px-2 cursor-pointer rounded transition-colors ${
          depth === 0 ? 'bg-ink-50/50 font-medium' : 'hover:bg-ink-50'
        }`}
        onClick={() => setExpanded(!expanded)}
        style={{ paddingLeft: `${depth * 16 + 4}px` }}
      >
        {hasChildren ? (
          <svg className={`w-3.5 h-3.5 text-ink-400 transition-transform flex-shrink-0 ${expanded ? 'rotate-90' : ''}`} fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2}>
            <path strokeLinecap="round" strokeLinejoin="round" d="M9 5l7 7-7 7" />
          </svg>
        ) : (
          <span className="w-3.5 flex items-center justify-center flex-shrink-0">
            <span className="w-2 h-2 rounded-full bg-ink-200" />
          </span>
        )}
        <span className={`text-[9px] font-mono px-1.5 py-0.5 rounded flex-shrink-0 ${mc}`}>{node.modality || 'text'}</span>
        <span className="text-[11px] text-ink-800 truncate flex-1" title={node.description}>
          {node.description?.slice(0, 80) || node.node_id || 'node'}
        </span>
        {hasChildren && (
          <span className="text-[9px] font-mono text-ink-300 flex-shrink-0">{node.children.length}</span>
        )}
      </div>
      {expanded && hasChildren && (
        <div>
          {node.children.map((child, i) => (
            <TreeNode key={child.node_id || i} node={child} depth={depth + 1} />
          ))}
        </div>
      )}
    </div>
  )
}

