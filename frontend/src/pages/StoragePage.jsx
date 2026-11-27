import React, { useState, useEffect, useCallback } from 'react'
import { getStats, getDescriptionTree } from '../api/client.js'

/**
 * Storage Page — Storage layer visualization
 *
 * Shows:
 * 1. Description tree structure
 * 2. Community detection
 * 3. Index statistics
 */
export default function StoragePage() {
  const [stats, setStats] = useState(null)
  const [tree, setTree] = useState(null)
  const [loading, setLoading] = useState(false)
  const [selectedNode, setSelectedNode] = useState(null)
  const [error, setError] = useState(null)

  const fetchData = useCallback(async () => {
    try {
      const [s, t] = await Promise.all([getStats(), getDescriptionTree()])
      setStats(s.data)
      setTree(t.data)
      setError(null)
    } catch (err) {
      setError(`Could not load storage state: ${err.message}`)
    }
  }, [])

  useEffect(() => {
    fetchData()
  }, [fetchData])

  return (
    <main className="w-full max-w-full">
      {error && <div role="alert" className="mx-8 mt-6 rounded border border-red-300 bg-red-50 p-4 text-red-800">{error}</div>}
      {/* Hero */}
      <section className="px-6 md:px-10 xl:px-16 pt-10 md:pt-14 pb-8 md:pb-10 border-b border-ink-100">
        <div className="max-w-screen-2xl mx-auto">
          <h1 className="font-display text-4xl md:text-5xl font-bold leading-[1.1] tracking-tight text-ink-900">
            Storage
            <span className="text-ink-300 text-2xl font-normal ml-2">description tree + indices</span>
          </h1>
          <p className="mt-4 text-sm text-ink-500 max-w-2xl">
            View description tree structure, community detection, and retrieval index status.
          </p>
          <button
            onClick={fetchData}
            className="mt-6 btn-ghost border border-ink-200"
          >
            Refresh
          </button>
        </div>
      </section>

      {/* Stats */}
      {stats && (
        <section className="px-6 md:px-10 xl:px-16 py-6 border-b border-ink-100 bg-white">
          <div className="max-w-screen-2xl mx-auto grid grid-cols-2 md:grid-cols-4 gap-6">
            {[
              { label: 'Total Nodes', value: stats.total_nodes || stats.total_description_nodes || 0 },
              { label: 'Communities', value: stats.total_communities || 0 },
              { label: 'BM25 Docs', value: stats.bm25_size || stats.index_stats?.bm25_size || 0 },
              { label: 'HNSW Vectors', value: Object.values(stats.index_stats?.hnsw_sizes || {}).reduce((a, b) => a + b, 0) },
            ].map((s) => (
              <div key={s.label} className="card-sharp p-4">
                <div className="text-2xl font-mono font-bold text-ink-900">{s.value}</div>
                <div className="text-[10px] font-mono text-ink-400 uppercase tracking-wider mt-1">{s.label}</div>
              </div>
            ))}
          </div>
        </section>
      )}

      {/* Tree View */}
      <section className="px-6 md:px-10 xl:px-16 py-10 md:py-12">
        <div className="max-w-screen-2xl mx-auto grid grid-cols-1 lg:grid-cols-3 gap-8">
          {/* Tree Structure */}
          <div className="lg:col-span-2">
            <div className="flex items-center gap-3 mb-4">
              <span className="text-[10px] font-mono text-ink-400 uppercase tracking-widest">Description Tree</span>
              <div className="flex-1 h-px bg-ink-100" />
            </div>
            <div className="card-sharp p-4 min-h-[400px] max-h-[600px] overflow-y-auto">
              {tree ? (
                tree.roots ? (
                  tree.roots.map((root, i) => (
                    <TreeNode key={i} node={root} depth={0} onSelect={setSelectedNode} />
                  ))
                ) : (
                  <TreeNode node={tree} depth={0} onSelect={setSelectedNode} />
                )
              ) : (
                <div className="flex items-center justify-center h-full">
                  <span className="text-xs text-ink-400">No tree data. Upload files first.</span>
                </div>
              )}
            </div>
          </div>

          {/* Node Detail */}
          <div>
            <div className="flex items-center gap-3 mb-4">
              <span className="text-[10px] font-mono text-ink-400 uppercase tracking-widest">Node Detail</span>
              <div className="flex-1 h-px bg-ink-100" />
            </div>
            <div className="card-sharp p-4 min-h-[300px]">
              {selectedNode ? (
                <div className="space-y-3">
                  <div>
                    <div className="text-[9px] font-mono text-ink-400 uppercase">ID</div>
                    <div className="text-xs font-mono text-ink-700">{selectedNode.node_id}</div>
                  </div>
                  <div>
                    <div className="text-[9px] font-mono text-ink-400 uppercase">Modality</div>
                    <div className="mt-1">
                      <span className={`tag-${selectedNode.modality === 'geo' ? 'emerald' : selectedNode.modality === 'image' ? 'violet' : 'blue'}`}>
                        {selectedNode.modality || 'text'}
                      </span>
                    </div>
                  </div>
                  <div>
                    <div className="text-[9px] font-mono text-ink-400 uppercase">Description</div>
                    <div className="text-[10px] text-ink-700 bg-ink-50 p-2 mt-1 whitespace-pre-wrap leading-relaxed">
                      {selectedNode.description}
                    </div>
                  </div>
                  {selectedNode.source_file && (
                    <div>
                      <div className="text-[9px] font-mono text-ink-400 uppercase">Source</div>
                      <div className="text-[10px] font-mono text-ink-600 truncate">{selectedNode.source_file}</div>
                    </div>
                  )}
                  {selectedNode.children && selectedNode.children.length > 0 && (
                    <div>
                      <div className="text-[9px] font-mono text-ink-400 uppercase">Children</div>
                      <div className="text-[10px] font-mono text-ink-500">{selectedNode.children.length} nodes</div>
                    </div>
                  )}
                </div>
              ) : (
                <div className="flex items-center justify-center h-full">
                  <span className="text-xs text-ink-400">Select a node to view details</span>
                </div>
              )}
            </div>
          </div>
        </div>
      </section>
    </main>
  )
}

/* ─── Tree Node ────────────────────────────────────── */

function TreeNode({ node, depth, onSelect }) {
  const [expanded, setExpanded] = useState(depth < 1)
  const hasChildren = node.children && node.children.length > 0
  const modalityColors = { geo: 'bg-emerald-100 text-emerald-700', image: 'bg-violet-100 text-violet-700', text: 'bg-blue-100 text-blue-700' }
  const mc = modalityColors[node.modality] || 'bg-ink-100 text-ink-600'

  return (
    <div className="relative">
      {/* Connection line */}
      {depth > 0 && (
        <div className="absolute left-0 top-0 bottom-0 w-px bg-ink-100" style={{ left: `${(depth - 1) * 20 + 8}px` }} />
      )}
      <div
        className={`flex items-center gap-2 py-1.5 px-2 cursor-pointer rounded transition-colors ${
          depth === 0 ? 'bg-ink-50/50 font-medium' : 'hover:bg-ink-50'
        }`}
        onClick={() => { onSelect?.(node); setExpanded(!expanded) }}
        style={{ paddingLeft: `${depth * 20 + 4}px` }}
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
            <TreeNode key={child.node_id || i} node={child} depth={depth + 1} onSelect={onSelect} />
          ))}
        </div>
      )}
    </div>
  )
}

