import React, { useState, useRef, useCallback, useEffect } from 'react'
import { submitQueryStream, getHistory, getQueryTree } from '../api/client.js'

/**
 * Query Page — Tree-RAG Query interface
 *
 * Shows:
 * 1. Query input
 * 2. Query Tree Real-time execution visualization (tree + node status)
 * 3. Evidence chain
 * 4. Final answer
 */

// ─── Node status config ───
const STATUS_CONFIG = {
  pending:    { label: 'pending',  color: 'bg-ink-300',    border: 'border-ink-200',    icon: '○' },
  running:    { label: 'running',  color: 'bg-blue-500',    border: 'border-blue-300',   icon: '◉', animate: true },
  done:       { label: 'done',     color: 'bg-green-500',   border: 'border-green-300',  icon: '✓' },
  complete:   { label: 'complete', color: 'bg-emerald-500', border: 'border-emerald-300', icon: '✓' },
  waiting:    { label: 'waiting',  color: 'bg-amber-400',   border: 'border-amber-300',   icon: '…' },
  pruned:     { label: 'pruned',   color: 'bg-slate-400',   border: 'border-slate-300',   icon: '⊘' },
  deleted:    { label: 'deleted',  color: 'bg-rose-400',    border: 'border-rose-200',   icon: '✕' },
}

const ACTION_CONFIG = {
  ADD_CHILD: { label: 'ADD CHILD', style: 'bg-blue-50 text-blue-700 border-blue-200' },
  UPDATE_NODE: { label: 'UPDATE NODE', style: 'bg-violet-50 text-violet-700 border-violet-200' },
  CONTINUE: { label: 'CONTINUE', style: 'bg-amber-50 text-amber-700 border-amber-200' },
  COMPLETE: { label: 'COMPLETE', style: 'bg-emerald-50 text-emerald-700 border-emerald-200' },
  PRUNE: { label: 'PRUNE', style: 'bg-slate-100 text-slate-700 border-slate-300' },
}

const MODALITY_COLORS = {
  text:   'tag-blue',
  geo:    'tag-green',
  image:  'tag-purple',
}

const STAGE_LABELS = {
  planning: 'Planning the query tree',
  tree_execution: 'Executing query tree branches',
  retrieval: 'Searching the description tree',
  tool_execution: 'Running the selected data tool',
  follow_up_candidates: 'Checking for required follow-up branches',
  tree_decision: 'Applying the JEV tree decision',
  jev_decision: 'Applying the JEV tree decision',
  answer_generation: 'Preparing the final answer',
  completed: 'Query completed',
  failed: 'Query failed',
  algorithm_execution: 'Running algorithm',
}

export default function QueryPage() {
  const [query, setQuery] = useState('')
  const [queryMode, setQueryMode] = useState('fast')
  const [scenarioText, setScenarioText] = useState('')
  const [answer, setAnswer] = useState('')
  const [treeData, setTreeData] = useState(null)
  const [evidence, setEvidence] = useState([])
  const [nodeDetails, setNodeDetails] = useState({})  // nodeId -> {retrieved, tool, toolResult, summary}
  const [decisions, setDecisions] = useState([])
  const [queryStage, setQueryStage] = useState(null)
  const [nodeStages, setNodeStages] = useState({})
  const [descriptionTreeCatalog, setDescriptionTreeCatalog] = useState(null)
  const [descriptionTreePaths, setDescriptionTreePaths] = useState([])
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState(null)
  const [stats, setStats] = useState({ rounds: 0, nodesTotal: 0, nodesDone: 0 })
  const [history, setHistory] = useState([])
  const [showHistory, setShowHistory] = useState(false)
  const abortRef = useRef(null)
  const treeRef = useRef(null)

  // Auto-scroll to running node
  useEffect(() => {
    if (treeRef.current && treeData) {
      const running = treeRef.current.querySelector('[data-status="running"]')
      if (running) running.scrollIntoView({ behavior: 'smooth', block: 'nearest' })
    }
  }, [treeData])

  const submitQuery = async () => {
    if (!query.trim() || loading) return
    setLoading(true)
    setError(null)
    setAnswer('')
    setTreeData(null)
    setEvidence([])
    setNodeDetails({})
    setDecisions([])
    setQueryStage({ stage: 'planning', state: 'started' })
    setNodeStages({})
    setDescriptionTreeCatalog(null)
    setDescriptionTreePaths([])
    setStats({ rounds: 0, nodesTotal: 0, nodesDone: 0 })

    try {
      let scenario = null
      if (scenarioText.trim()) {
        try {
          scenario = JSON.parse(scenarioText)
          if (!scenario || typeof scenario !== 'object' || Array.isArray(scenario)) {
            throw new Error('Scenario must be a JSON object')
          }
        } catch (parseError) {
          throw new Error(`Invalid prediction scenario JSON: ${parseError.message}`)
        }
      }
      await submitQueryStream(query, (event) => {
        const { event: type, data } = event

        switch (type) {
          case 'query_started':
            setQueryStage({ stage: 'planning', state: 'started', ...data })
            break

          case 'query_stage':
            setQueryStage(data)
            break

          case 'description_tree_catalog':
            setDescriptionTreeCatalog(data)
            break

          case 'description_tree':
            setDescriptionTreePaths(prev => [
              ...prev.filter(item => item.query_node_id !== data.query_node_id),
              data,
            ])
            break

          case 'node_stage':
            setNodeStages(prev => ({
              ...prev,
              [data.node_id]: { stage: data.stage, state: data.state, elapsed_ms: data.elapsed_ms },
            }))
            break

          case 'error':
            throw new Error(data?.message || 'Query execution failed')

          case 'planning':
            setQueryStage(prev => ({ ...(prev || {}), stage: 'planning', state: 'running' }))
            setStats(s => ({ ...s, rounds: s.rounds + 1 }))
            break

          case 'tree':
            setTreeData(data)
            countNodes(data)
            break

          case 'node_added':
            setTreeData(prev => addNodeToTree(prev, data.parent_id, data.node))
            setStats(s => ({ ...s, nodesTotal: s.nodesTotal + 1 }))
            break

          case 'node_deleted':
            setTreeData(prev => updateNodeStatus(prev, data.node_id, 'pruned'))
            break

          case 'node_start':
            setTreeData(prev => updateNodeStatus(prev, data.node_id, 'running'))
            setNodeDetails(prev => ({
              ...prev,
              [data.node_id]: { query: data.query, modality: data.modality }
            }))
            break

          case 'node_retrieve':
            setDescriptionTreePaths(prev => prev.some(item => item.query_node_id === data.node_id)
              ? prev
              : [...prev, {
                  query_node_id: data.node_id,
                  retrieval_method: 'description-tree retrieval',
                  match_count: data.retrieved_count ?? data.retrieved_nodes?.length ?? 0,
                  empty: !data.retrieved_nodes?.length,
                  matches: (data.retrieved_nodes || []).map(item => ({
                    node_id: item.id,
                    description: item.label || item.id,
                    path: [{ node_id: item.id, description: item.label || item.id }],
                    pointers: [],
                  })),
                }])
            setNodeDetails(prev => ({
              ...prev,
              [data.node_id]: {
                ...(prev[data.node_id] || {}),
                retrieved: data.retrieved_nodes,
                retrievedCount: data.retrieved_nodes?.length || 0,
              }
            }))
            break

          case 'history':
            // History loaded - handled by history panel
            break

          case 'node_tool':
            setNodeDetails(prev => ({
              ...prev,
              [data.node_id]: {
                ...(prev[data.node_id] || {}),
                tool: data.tool,
                toolResult: data.result,
              }
            }))
            break

          case 'node_done':
            setTreeData(prev => updateNodeStatus(prev, data.node_id, 'done'))
            setNodeDetails(prev => ({
              ...prev,
              [data.node_id]: {
                ...(prev[data.node_id] || {}),
                summary: data.summary,
              }
            }))
            break

          case 'node_result':
            setNodeDetails(prev => ({
              ...prev,
              [data.node_id]: {
                ...(prev[data.node_id] || {}),
                summary: data.summary,
                tool: data.tool || prev[data.node_id]?.tool,
                toolStatus: data.tool_status || prev[data.node_id]?.toolStatus,
                evidenceIds: data.evidence_ids || [],
                error: data.error || '',
                evidenceGaps: data.evidence_gaps || [],
                jevTreeDecision: data.jev_tree_decision || null,
                decisionModel: data.decision_model || data.jev_tree_decision?.decision_model || '',
              }
            }))
            break

          case 'node_decision': {
            const cfg = ACTION_CONFIG[data.action]
            setDecisions(prev => [{
              ...data,
              label: cfg?.label || data.action,
              receivedAt: new Date().toLocaleTimeString(),
            }, ...prev].slice(0, 30))
            if (data.tree) {
              setTreeData(data.tree)
              countNodes(data.tree)
            } else {
              setTreeData(prev => updateTreeDecision(prev, data.node_id, data.status, data.action, data.reason))
            }
            setStats(s => ({ ...s, rounds: s.rounds + 1 }))
            break
          }

          case 'judge':
            setStats(s => ({ ...s, rounds: s.rounds + 1 }))
            // Apply judge results
            if (data.decisions) {
              setTreeData(prev => {
                let next = prev
                for (const [nodeId, decision] of Object.entries(data.decisions)) {
                  if (decision === 'DELETE') {
                    next = updateNodeStatus(next, nodeId, 'deleted')
                  }
                }
                return next
              })
            }
            // Add child nodes
            if (data.add_children && data.add_children.length > 0) {
              setTreeData(prev => addChildNodes(prev, data.add_children))
            }
            break

          case 'evidence':
            setEvidence(prev => prev.some(item => item.evidence_id === data.evidence_id)
              ? prev
              : [...prev, data])
            break

          case 'answer':
            setAnswer(data.answer || data.text || '')
            break

          case 'done':
            setStats(s => ({ ...s, rounds: s.rounds + 1 }))
            break

          default:
            break
        }
      }, scenario, queryMode)
    } catch (e) {
      setError(e.message)
    } finally {
      setLoading(false)
    }
  }

  const countNodes = (node) => {
    let total = 0, done = 0
    const walk = (n) => {
      if (!n) return
      total++
      if (['done', 'complete', 'pruned', 'deleted'].includes(n.status)) done++
      if (n.children) n.children.forEach(walk)
    }
    walk(node)
    setStats(s => ({ ...s, nodesTotal: total, nodesDone: done }))
  }

  const handleKeyDown = (e) => { if (e.key === 'Enter' && !loading) submitQuery() }

  const loadHistory = useCallback(async () => {
    try {
      const res = await getHistory(50)
      setHistory(res.data.queries || [])
    } catch (err) {
      setError(`Could not load query history: ${err.message}`)
    }
  }, [])

  const openHistoryQuery = async (item) => {
    setQuery(item.query_text || '')
    setShowHistory(false)
    setLoading(false)
    setError(null)
    setAnswer(item.answer || '')
    setEvidence([])
    setNodeDetails({})
    setDecisions([])
    setQueryStage(null)
    setNodeStages({})
    setDescriptionTreeCatalog(null)
    setDescriptionTreePaths([])
    setStats({ rounds: item.rounds || 0, nodesTotal: 0, nodesDone: 0 })
    try {
      const response = await getQueryTree(item.query_id)
      const savedTree = response.data
      setTreeData(savedTree)
      countNodes(savedTree)
    } catch (e) {
      setTreeData(null)
      setError(`Could not load saved query tree: ${e.message}`)
    }
  }

  useEffect(() => { loadHistory() }, [loadHistory])

  return (
    <main className="w-full max-w-full">
      {/* Hero + Search */}
      <section className="px-6 md:px-10 xl:px-16 pt-10 md:pt-14 pb-8 md:pb-10 border-b border-ink-100">
        <div className="max-w-screen-2xl mx-auto">
          <h1 className="font-display text-4xl md:text-5xl font-bold leading-[1.1] tracking-tight text-ink-900">
            Ask Your City
          </h1>
          <div className="mt-6 flex gap-2 max-w-6xl">
            <input
              type="text"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              onKeyDown={handleKeyDown}
              placeholder="Ask about urban data, facilities, infrastructure..."
              className="flex-1 input-sharp"
              disabled={loading}
            />
            <button onClick={submitQuery} disabled={loading} className="btn-primary">
              {loading ? (
                <span className="flex items-center gap-2">
                  <span className="w-3 h-3 border-2 border-white/40 border-t-white rounded-full animate-spin" />
                  Running
                </span>
              ) : 'Ask'}
            </button>
          </div>
          <div className="mt-3 flex items-center gap-4 text-sm text-ink-600">
            <span>Response mode</span>
            <label className="flex items-center gap-1.5"><input type="radio" name="query-mode" value="fast" checked={queryMode === 'fast'} onChange={() => setQueryMode('fast')} disabled={loading} />Quick answer</label>
            <label className="flex items-center gap-1.5"><input type="radio" name="query-mode" value="report" checked={queryMode === 'report'} onChange={() => setQueryMode('report')} disabled={loading} />Detailed reasoning</label>
          </div>
          <details className="mt-3 max-w-6xl">
            <summary className="cursor-pointer text-xs text-ink-500">Prediction scenario (optional JSON)</summary>
            <textarea
              value={scenarioText}
              onChange={(e) => setScenarioText(e.target.value)}
              placeholder={'{"target":"target_column","baseline":{"feature_a":10},"scenario":{"feature_a":15}}'}
              className="mt-2 min-h-24 w-full input-sharp font-mono text-xs"
              disabled={loading}
              aria-label="Prediction scenario JSON"
            />
            <p className="mt-1 text-[11px] text-ink-400">Use a labeled training table and its exact feature names. Include target, baseline, and scenario values; leave blank for ordinary queries.</p>
          </details>
          {/* History button */}
          <div className="mt-4 flex items-center gap-3">
            <button
              onClick={() => { setShowHistory(!showHistory); loadHistory() }}
              className="text-[11px] text-ink-400 hover:text-ink-900 border border-ink-200 hover:border-ink-400 px-3 py-1.5 transition-colors"
            >
              History ({history.length})
            </button>
          </div>

          {/* Quick suggestions */}
          <div className="mt-4 flex gap-2 flex-wrap">
            {[
              'kindergartens in Singapore',
              'T2000 transport hub details',
              'which facilities are crowded?',
              'what is in Ang Mo Kio area?',
            ].map((q) => (
              <button
                key={q}
                onClick={() => !loading && setQuery(q)}
                className="text-[11px] text-ink-400 hover:text-ink-900 border border-ink-200 hover:border-ink-400 px-3 py-1.5 transition-colors"
              >
                {q}
              </button>
            ))}
          </div>
        </div>
      </section>

      {/* History Panel */}
      {showHistory && (
        <section className="px-6 md:px-10 xl:px-16 py-6 border-b border-ink-100 bg-white">
          <div className="max-w-screen-2xl mx-auto">
            <div className="flex items-center gap-3 mb-3">
              <span className="text-[10px] font-mono text-ink-400 uppercase tracking-widest">Query History</span>
              <div className="flex-1 h-px bg-ink-100" />
              <button onClick={() => setShowHistory(false)} className="text-[10px] text-ink-400 hover:text-ink-900">close</button>
            </div>
            <div className="space-y-1 max-h-48 overflow-y-auto">
              {history.length === 0 ? (
                <div className="text-xs text-ink-400 py-2">No history yet</div>
              ) : (
                history.map((h) => (
                  <div
                    key={h.query_id}
                    className="flex items-center gap-3 px-3 py-2 hover:bg-ink-50 cursor-pointer transition-colors"
                    onClick={() => openHistoryQuery(h)}
                  >
                    <span className="text-[9px] font-mono text-ink-300 w-16 truncate">{h.created_at?.slice(5, 16)}</span>
                    <span className="text-[11px] text-ink-700 flex-1 truncate">{h.query_text}</span>
                    <span className="text-[9px] font-mono text-ink-400">{h.rounds} rounds</span>
                    <span className="text-[9px] font-mono text-ink-400">{h.evidence_count} evi</span>
                  </div>
                ))
              )}
            </div>
          </div>
        </section>
      )}

      {/* Results */}
      <section className="px-6 md:px-10 xl:px-16 py-10 md:py-12">
        <div className="max-w-screen-2xl mx-auto">
          {error && (
            <div className="card-sharp p-4 border-rose/30 bg-rose/5 mb-8">
              <span className="text-xs text-ink-900">{error}</span>
            </div>
          )}

          {/* Progress Bar */}
          {loading && stats.nodesTotal > 0 && (
            <div className="mb-8">
              <div className="flex items-center justify-between mb-2">
                <span className="text-[10px] font-mono text-ink-400 uppercase tracking-widest">
                  Tree Execution Progress
                </span>
                <span className="text-[10px] font-mono text-ink-500">
                  {stats.nodesDone}/{stats.nodesTotal} nodes · {stats.rounds} rounds
                </span>
              </div>
              <div className="h-1.5 bg-ink-100 rounded-full overflow-hidden">
                <div
                  className="h-full bg-gradient-to-r from-blue-500 to-green-500 transition-all duration-500 ease-out"
                  style={{ width: `${stats.nodesTotal > 0 ? (stats.nodesDone / stats.nodesTotal) * 100 : 0}%` }}
                />
              </div>
            </div>
          )}

          {(queryStage || Object.keys(nodeStages).length > 0) && (
            <div className="mb-6 border border-ink-200 bg-white px-4 py-3">
              <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
                <span className="text-[10px] font-mono text-ink-400 uppercase tracking-widest">Current stage</span>
                <span className="text-xs font-medium text-ink-800">
                  {STAGE_LABELS[queryStage?.stage] || queryStage?.stage || 'Waiting'}
                </span>
                <span className="text-[10px] font-mono text-ink-400">{queryStage?.state || ''}</span>
                {queryStage?.planned_nodes != null && <span className="text-[10px] font-mono text-ink-400">{queryStage.planned_nodes} planned nodes</span>}
                {queryStage?.completed_nodes != null && <span className="text-[10px] font-mono text-ink-400">{queryStage.completed_nodes} completed branches</span>}
              </div>
              {Object.keys(nodeStages).length > 0 && (
                <div className="mt-2 flex flex-wrap gap-2">
                  {Object.entries(nodeStages).map(([nodeId, item]) => (
                    <span key={nodeId} className="border border-ink-100 bg-ink-50 px-2 py-1 text-[9px] font-mono text-ink-600">
                      {nodeId} · {STAGE_LABELS[item.stage] || item.stage} · {item.state}
                    </span>
                  ))}
                </div>
              )}
            </div>
          )}

          {decisions.length > 0 && (
            <div className="mb-6 border border-ink-200 bg-white rounded overflow-hidden">
              <div className="flex items-center gap-3 px-4 py-3 border-b border-ink-100">
                <span className="text-[10px] font-mono text-ink-500 uppercase tracking-widest">JEV · Live Decisions</span>
                <span className="tag">event-driven control</span>
                <span className="ml-auto text-[9px] font-mono text-ink-400">{decisions.length} decisions</span>
              </div>
              <div className="max-h-52 overflow-y-auto divide-y divide-ink-50">
                {decisions.map((item, index) => {
                  const cfg = ACTION_CONFIG[item.action] || ACTION_CONFIG.COMPLETE
                  return (
                    <div key={`${item.node_id}-${index}`} className="flex items-start gap-3 px-4 py-2.5">
                      <span className={`shrink-0 border px-2 py-0.5 text-[9px] font-mono ${cfg.style}`}>{cfg.label}</span>
                      <div className="min-w-0 flex-1">
                        <div className="text-[10px] font-mono text-ink-700 truncate">{item.node_id} · {item.reason || 'No reason provided'}</div>
                        {item.decision_model && <div className="text-[9px] text-ink-400 mt-0.5">{item.decision_model}</div>}
                      </div>
                      <span className="text-[9px] font-mono text-ink-300">{item.receivedAt}</span>
                    </div>
                  )
                })}
              </div>
            </div>
          )}

          {(descriptionTreeCatalog || descriptionTreePaths.length > 0) && (
            <section className="mb-6 border border-emerald-200 bg-white">
              <div className="flex flex-wrap items-center gap-3 border-b border-emerald-100 px-4 py-3">
                <span className="text-[10px] font-mono text-emerald-700 uppercase tracking-widest">Description Tree · Live retrieval</span>
                {descriptionTreeCatalog && <span className="text-[10px] font-mono text-ink-500">{descriptionTreeCatalog.node_count} nodes · {descriptionTreeCatalog.root_count} roots</span>}
                {descriptionTreeCatalog?.retrieval_method && <span className="ml-auto text-[9px] font-mono text-ink-400">{descriptionTreeCatalog.retrieval_method}</span>}
              </div>
              {descriptionTreeCatalog?.roots?.length > 0 && (
                <div className="border-b border-ink-100 px-4 py-2 text-[10px] text-ink-500">
                  Tree roots: {descriptionTreeCatalog.roots.map(root => root.source_file || root.description || root.node_id).join(' · ')}
                  {descriptionTreeCatalog.roots_truncated ? ' · …' : ''}
                </div>
              )}
              <div className="divide-y divide-ink-100">
                {descriptionTreePaths.map(branch => (
                  <div key={branch.query_node_id} className="px-4 py-3">
                    <div className="mb-2 flex flex-wrap items-center gap-2">
                      <span className="text-[9px] font-mono text-ink-400">Query node {branch.query_node_id}</span>
                      <span className="text-[9px] font-mono text-ink-400">{branch.retrieval_method}</span>
                      <span className="text-[9px] font-mono text-emerald-700">{branch.match_count} matches</span>
                    </div>
                    {branch.empty ? (
                      <div className="text-[10px] text-ink-500">No description-tree nodes were retrieved for this branch.</div>
                    ) : (
                      <div className="space-y-2">
                        {(branch.matches || []).map(match => (
                          <div key={`${branch.query_node_id}-${match.node_id}`} className="border border-ink-100 bg-ink-50/50 p-2.5">
                            <div className="mb-1 flex flex-wrap items-center gap-2 text-[10px] font-mono text-ink-700">
                              {(match.path || []).map((part, index) => (
                                <React.Fragment key={part.node_id}>
                                  {index > 0 && <span className="text-ink-300">›</span>}
                                  <span title={part.description}>{part.source_file || part.description || part.node_id}</span>
                                </React.Fragment>
                              ))}
                              {Number.isFinite(match.score) && <span className="ml-auto text-emerald-700">score {match.score.toFixed(3)}</span>}
                            </div>
                            <div className="text-[10px] leading-relaxed text-ink-600">{match.description}</div>
                            {match.pointers?.length > 0 && <div className="mt-1 text-[9px] font-mono text-ink-400">{match.pointers.map(pointer => pointer.path || pointer.column || pointer.field || pointer.type).join(' · ')}</div>}
                          </div>
                        ))}
                      </div>
                    )}
                  </div>
                ))}
              </div>
            </section>
          )}

          {(treeData || answer || evidence.length > 0) ? (
            <div className="grid grid-cols-1 xl:grid-cols-12 gap-6 xl:gap-8 items-start">
              {treeData && (
                <div className="xl:col-span-7 min-w-0" ref={treeRef}>
                  <div className="flex items-center gap-3 mb-4">
                    <span className="text-[10px] font-mono text-ink-400 uppercase tracking-widest">Query Tree</span>
                    <div className="flex-1 h-px bg-ink-100" />
                    <span className="text-[10px] font-mono text-ink-400">{stats.nodesDone}/{stats.nodesTotal} nodes</span>
                  </div>
                  <div className="border border-ink-200 bg-white rounded overflow-hidden">
                    <TreeNode
                      node={nodeData(treeData)}
                      details={nodeDetails[treeData.node_id]}
                      depth={0}
                      isRoot
                      nodeDetails={nodeDetails}
                    />
                  </div>
                </div>
              )}

              <div className={`${treeData ? 'xl:col-span-5' : 'xl:col-span-12'} min-w-0 space-y-6`}>
                {answer && (
                  <div>
                    <div className="flex items-center gap-3 mb-2">
                      <span className="text-[10px] font-mono text-purple-500 uppercase tracking-widest">Answer</span>
                      <div className="flex-1 h-px bg-ink-100" />
                    </div>
                    <div className="card-sharp p-6 border-purple-200 bg-purple-50/30">
                      <p className="text-sm text-ink-900 leading-relaxed whitespace-pre-wrap">{answer}</p>
                    </div>
                  </div>
                )}

                {evidence.length > 0 && (
                  <div>
                    <div className="flex items-center gap-3 mb-4">
                      <span className="text-[10px] font-mono text-ink-400 uppercase tracking-widest">Evidence ({evidence.length})</span>
                      <div className="flex-1 h-px bg-ink-100" />
                    </div>
                    <div className="space-y-2">
                      {evidence.map((ev, idx) => (
                        <EvidenceCard key={idx} evidence={ev} index={idx} />
                      ))}
                    </div>
                  </div>
                )}
              </div>
            </div>
          ) : (
            !error && !loading && (
              <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
                {[
                  { label: 'Data Query', q: 'T2000 transport hub details', icon: 'D' },
                  { label: 'Spatial', q: 'kindergarten distribution by region', icon: 'G' },
                  { label: 'Status', q: 'which facilities are crowded?', icon: 'S' },
                ].map((item) => (
                  <div
                    key={item.label}
                    className="card-sharp p-5 flex flex-col gap-2 group hover:bg-ink-900 transition-colors duration-300 cursor-pointer"
                    onClick={() => setQuery(item.q)}
                  >
                    <div className="w-10 h-10 border border-ink-200 group-hover:border-ink-700 flex items-center justify-center transition-colors">
                      <span className="text-sm font-mono text-ink-400 group-hover:text-ink-300 transition-colors">{item.icon}</span>
                    </div>
                    <span className="text-sm font-medium text-ink-900 group-hover:text-white transition-colors">{item.label}</span>
                    <span className="text-[10px] text-ink-400 group-hover:text-ink-300 transition-colors leading-relaxed">{item.q}</span>
                  </div>
                ))}
              </div>
            )
          )}
        </div>
      </section>
    </main>
  )
}

// ─── Legend ───────────────────────────────────────
function Legend({ color, label }) {
  return (
    <div className="flex items-center gap-1">
      <div className={`w-2 h-2 rounded-full ${color}`} />
      <span className="text-[9px] font-mono text-ink-400">{label}</span>
    </div>
  )
}

// ─── Tree Node (recursive) ────────────────────────
function TreeNode({ node, details, depth, isRoot, isLast, nodeDetails }) {
  const [expanded, setExpanded] = useState(depth < 2)  // Default expand first 2 layers
  const cfg = STATUS_CONFIG[node.status] || STATUS_CONFIG.pending
  const hasChildren = node.children && node.children.length > 0
  const hasDetails = Boolean(
    (details && (details.retrieved || details.tool || details.summary || details.error || details.evidenceGaps?.length)) ||
    node.decisionReason || node.evidenceIds?.length || node.activation_condition || node.possible_outcomes?.length || node.outcome_routes?.length
  )

  return (
    <div className="relative" data-status={node.status}>
      {/* Node body */}
      <div className={`border ${cfg.border} ${['deleted', 'pruned'].includes(node.status) ? 'opacity-65' : ''} bg-white mb-1 transition-all duration-300`}>
        {/* Header */}
        <div
          className="flex items-center gap-2 px-3 py-2 cursor-pointer hover:bg-ink-50/50 transition-colors"
          onClick={() => hasDetails && setExpanded(!expanded)}
        >
          {/* Status dot */}
          <div className={`w-2.5 h-2.5 rounded-full shrink-0 ${cfg.color} ${cfg.animate ? 'animate-pulse' : ''}`} />

          {/* Root node marker */}
          {isRoot && <span className="text-[9px] font-mono text-ink-400 uppercase">root</span>}

          {/* Query text */}
          <span className={`text-[11px] font-mono flex-1 truncate ${['deleted', 'pruned'].includes(node.status) ? 'text-ink-500' : 'text-ink-800'}`}>
            {node.query}
          </span>

          {/* Modality tag */}
          {node.modality && (
            <span className={MODALITY_COLORS[node.modality] || 'tag'}>
              {node.modality}
            </span>
          )}

          {/* Status label */}
          <span className="text-[9px] font-mono text-ink-400">{cfg.label}</span>

          {!isRoot && (
            <span className={`border px-1.5 py-0.5 text-[8px] font-mono ${node.execution_policy === 'always' ? 'border-green-200 text-green-700 bg-green-50' : 'border-amber-200 text-amber-700 bg-amber-50'}`}>
              {node.execution_policy === 'always' ? 'Required' : 'Conditional'}
            </span>
          )}

          {node.treeDecision && ACTION_CONFIG[node.treeDecision] && (
            <span className={`border px-1.5 py-0.5 text-[8px] font-mono ${ACTION_CONFIG[node.treeDecision].style}`}>
              {ACTION_CONFIG[node.treeDecision].label}
            </span>
          )}

          {/* Expand arrow */}
          {hasDetails && (
            <svg className={`w-3 h-3 text-ink-300 transition-transform duration-200 ${expanded ? 'rotate-180' : ''}`} fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2}>
              <path strokeLinecap="round" strokeLinejoin="round" d="M19 9l-7 7-7-7" />
            </svg>
          )}
        </div>

        {/* Detail panel */}
        {expanded && hasDetails && (
            <div className="px-3 pb-3 space-y-2 border-t border-ink-50 pt-2">
            {node.activation_condition && (
              <div>
                <div className="text-[9px] font-mono text-ink-400 uppercase mb-1">Activation condition</div>
                <div className="text-[10px] font-mono text-amber-800 bg-amber-50 p-2 whitespace-pre-wrap">{node.activation_condition}</div>
              </div>
            )}
            {node.possible_outcomes?.length > 0 && (
              <div>
                <div className="text-[9px] font-mono text-ink-400 uppercase mb-1">Possible outcomes / next path</div>
                <ul className="text-[10px] font-mono text-ink-700 bg-ink-50 p-2 space-y-1 list-disc pl-5">
                  {node.possible_outcomes.map((outcome, index) => <li key={index}>{outcome}</li>)}
                </ul>
              </div>
            )}
            {node.outcome_routes?.length > 0 && (
              <div>
                <div className="text-[9px] font-mono text-ink-400 uppercase mb-1">Declared result → path</div>
                <div className="space-y-1">
                  {node.outcome_routes.map((route) => {
                    const childQueries = (route.child_ids || []).map((id) =>
                      (node.children || []).find((child) => child.node_id === id)?.query || id
                    )
                    return (
                      <div key={route.route_id} className="text-[10px] font-mono text-ink-700 bg-blue-50 p-2">
                        <span className="font-semibold">{route.outcome}</span>
                        <span> → {childQueries.length ? childQueries.join('; ') : 'finish this branch'}</span>
                      </div>
                    )
                  })}
                </div>
              </div>
            )}
            {(details?.decisionReason || node.decisionReason) && (
              <div>
                <div className="text-[9px] font-mono text-ink-400 uppercase mb-1">GeoPlan decision</div>
                <div className="text-[10px] font-mono text-ink-700 bg-amber-50 p-2 whitespace-pre-wrap">
                  {details?.decisionReason || node.decisionReason}
                </div>
              </div>
            )}
            {(details?.evidenceIds?.length || node.evidenceIds?.length) > 0 && (
              <div className="text-[9px] font-mono text-ink-400">Evidence IDs: {(details?.evidenceIds || node.evidenceIds).join(', ')}</div>
            )}
            {details?.toolStatus && <div className="text-[9px] font-mono text-ink-400">Tool status: {details.toolStatus}</div>}
            {(details?.jevTreeDecision || node.treeDecision) && (
              <div className="text-[10px] font-mono text-indigo-800 bg-indigo-50 p-2 whitespace-pre-wrap">
                GeoPlan decision: {details?.jevTreeDecision?.action || node.treeDecision}
                {(details?.decisionModel || details?.jevTreeDecision?.decision_model) ? ` · ${details?.decisionModel || details?.jevTreeDecision?.decision_model}` : ''}
                {details?.jevTreeDecision?.selected_route_id ? ` · route ${details.jevTreeDecision.selected_route_id}` : ''}
                {details?.jevTreeDecision?.reason ? ` — ${details.jevTreeDecision.reason}` : ''}
              </div>
            )}
            {details?.error && (
              <div className="text-[10px] font-mono text-rose-700 bg-rose-50 p-2 whitespace-pre-wrap">Execution error: {details.error}</div>
            )}
            {details?.evidenceGaps?.length > 0 && (
              <div className="text-[10px] font-mono text-amber-800 bg-amber-50 p-2 whitespace-pre-wrap">
                Evidence gaps: {details.evidenceGaps.join('; ')}
              </div>
            )}
            {details?.retrieved && details.retrieved.length > 0 && (
              <div>
                <div className="text-[9px] font-mono text-ink-400 uppercase mb-1">
                  Retrieved ({details.retrievedCount || details.retrieved.length})
                </div>
                <div className="text-[10px] font-mono text-ink-600 bg-ink-50 p-2 max-h-24 overflow-y-auto leading-relaxed space-y-0.5">
                  {details.retrieved.map((r, i) => (
                    <div key={i} className="truncate" title={typeof r === 'string' ? r : r.label}>
                      {typeof r === 'string' ? r : r.label || r.id}
                    </div>
                  ))}
                </div>
              </div>
            )}
            {details?.tool && (
              <div>
                <div className="text-[9px] font-mono text-ink-400 uppercase mb-1">
                  Tool: {details.tool}
                </div>
                <div className="text-[10px] font-mono text-ink-700 bg-ink-50 p-2 max-h-24 overflow-y-auto whitespace-pre-wrap">
                  {typeof details.toolResult === 'string'
                    ? details.toolResult
                    : JSON.stringify(details.toolResult, null, 2)}
                </div>
              </div>
            )}
            {details?.summary && (
              <div>
                <div className="text-[9px] font-mono text-ink-400 uppercase mb-1">Summary</div>
                <div className="text-[10px] font-mono text-green-700 bg-green-50 p-2 whitespace-pre-wrap">
                  {details.summary}
                </div>
              </div>
            )}
          </div>
        )}
      </div>

      {/* Child nodes */}
      {hasChildren && (
        <div className="ml-6 pl-3 border-l border-ink-100">
          {node.children.map((child, i) => (
            <TreeNode
              key={child.node_id}
              node={nodeData(child)}
              details={nodeDetails?.[child.node_id]}
              depth={depth + 1}
              isLast={i === node.children.length - 1}
              nodeDetails={nodeDetails}
            />
          ))}
        </div>
      )}
    </div>
  )
}

// ─── Evidence Card ───────────────────────────────
function EvidenceCard({ evidence, index }) {
  const [expanded, setExpanded] = useState(false)
  const score = evidence.score || 0
  const scorePct = (score * 100).toFixed(0)
  const scoreColor = score >= 0.8 ? 'bg-green-500' : score >= 0.5 ? 'bg-yellow-500' : 'bg-rose-500'

  return (
    <div className="border border-ink-100 bg-white/80 overflow-hidden">
      <div
        className="flex items-center gap-2 px-2.5 py-1.5 cursor-pointer hover:bg-ink-50 transition-colors"
        onClick={() => setExpanded(!expanded)}
      >
        <span className="text-[9px] font-mono text-ink-400 w-4">{index + 1}</span>
        <span className={`w-1.5 h-1.5 rounded-full ${scoreColor}`} />
        <span className="text-[9px] font-mono text-ink-500 truncate flex-1">
          {evidence.node_id || evidence.source || 'evidence'}
        </span>
        <span className="tag">{evidence.modality || evidence.type || 'text'}</span>
        <span className="text-[9px] font-mono text-ink-600 w-10 text-right">{scorePct}%</span>
        <svg className={`w-3 h-3 text-ink-300 transition-transform ${expanded ? 'rotate-180' : ''}`} fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2}>
          <path strokeLinecap="round" strokeLinejoin="round" d="M19 9l-7 7-7-7" />
        </svg>
      </div>
      <div className="h-0.5 bg-ink-50">
        <div className={`h-full ${scoreColor}`} style={{ width: `${scorePct}%` }} />
      </div>
      {expanded && (
        <div className="px-2.5 py-2 space-y-2">
          <div className="text-[10px] font-mono text-ink-700 bg-ink-50 p-2 whitespace-pre-wrap break-all leading-relaxed">
            {evidence.summary || evidence.description || evidence.content || evidence.text || JSON.stringify(evidence)}
          </div>
          {evidence.source_nodes?.length > 0 && (
            <div className="text-[9px] font-mono text-ink-400">Description nodes: {evidence.source_nodes.join(', ')}</div>
          )}
          {evidence.source_file && (
            <div className="flex gap-3 text-[8px] font-mono text-ink-400">
              <span>file: {evidence.source_file}</span>
            </div>
          )}
        </div>
      )}
    </div>
  )
}

// ─── Utility Functions ────────────────────────────

// Normalize node data (compatible with backend format)
function nodeData(node) {
  return {
    node_id: node.node_id,
    query: node.query || '',
    target: node.target || '',
    modality: node.modality || 'text',
    status: node.status || 'pending',
    treeDecision: node.tree_decision || node.treeDecision || '',
    decisionReason: node.decision_reason || node.decisionReason || '',
    evidenceIds: node.evidence_ids || node.evidenceIds || [],
    execution_policy: node.execution_policy || 'always',
    activation_condition: node.activation_condition || '',
    possible_outcomes: node.possible_outcomes || [],
    outcome_routes: node.outcome_routes || [],
    children: node.children || [],
  }
}

// Update node status in tree (deep copy)
function updateNodeStatus(tree, nodeId, status) {
  if (!tree) return tree
  const walk = (node) => {
    if (node.node_id === nodeId) {
      return { ...node, status }
    }
    if (node.children) {
      return {
        ...node,
        children: node.children.map(walk)
      }
    }
    return node
  }
  return walk(tree)
}

function updateTreeDecision(tree, nodeId, status, action, reason) {
  if (!tree) return tree
  const walk = (node) => {
    if (node.node_id === nodeId) {
      return {
        ...node,
        status: status || node.status,
        tree_decision: action,
        decision_reason: reason,
      }
    }
    return { ...node, children: (node.children || []).map(walk) }
  }
  return walk(tree)
}

// Add child nodes to tree
function addChildNodes(tree, newChildren) {
  if (!tree || !newChildren) return tree
  const walk = (node) => {
    if (node.children) {
      const updatedChildren = node.children.map(walk)
      // Check if new child nodes to add under this node
      const additions = newChildren.filter(nc => nc.parent_id === node.node_id)
      if (additions.length > 0) {
        return {
          ...node,
          children: [
            ...updatedChildren,
            ...additions.map(a => nodeData(a))
          ]
        }
      }
      return { ...node, children: updatedChildren }
    }
    return node
  }
  return walk(tree)
}

// Dynamically add single node to tree
function addNodeToTree(tree, parent_id, new_node) {
  if (!tree || !new_node) return tree
  const walk = (node) => {
    if (node.node_id === parent_id) {
      return {
        ...node,
        children: [...(node.children || []), nodeData(new_node)],
      }
    }
    if (node.children) {
      return { ...node, children: node.children.map(walk) }
    }
    return node
  }
  return walk(tree)
}

// Dynamically remove single node
function removeNodeFromTree(tree, node_id) {
  if (!tree) return tree
  const walk = (node) => {
    if (node.node_id === node_id) return null
    if (node.children) {
      const filtered = node.children.map(walk).filter(Boolean)
      return { ...node, children: filtered }
    }
    return node
  }
  return walk(tree)
}

