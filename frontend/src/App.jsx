import React, { useState } from 'react'
import DataAgentPage from './pages/DataAgentPage.jsx'
import StoragePage from './pages/StoragePage.jsx'
import QueryPage from './pages/QueryPage.jsx'

const PAGES = [
  { id: 'data-agent', label: 'Pipeline', icon: '⬡' },
  { id: 'storage', label: 'Storage', icon: '▤' },
  { id: 'query', label: 'Query', icon: '?' },
]

export default function App() {
  const [activePage, setActivePage] = useState('data-agent')

  return (
    <div className="flex flex-col h-screen bg-paper-50">
      {/* Header */}
      <header className="shrink-0 flex items-center justify-between px-6 py-3 border-b border-ink-100 bg-white">
        <div className="flex items-center gap-3">
          <div className="w-8 h-8 bg-ink-900 flex items-center justify-center">
            <span className="text-white text-[10px] font-bold tracking-tight">QT</span>
          </div>
          <span className="text-sm font-semibold text-ink-900 tracking-tight">
            QTroute
          </span>
        </div>
        <nav className="flex items-center gap-1">
          {PAGES.map((p) => (
            <button
              key={p.id}
              onClick={() => setActivePage(p.id)}
              className={`px-4 py-2 text-xs font-medium transition-all flex items-center gap-2 ${
                activePage === p.id
                  ? 'bg-ink-900 text-white'
                  : 'text-ink-500 hover:text-ink-900 hover:bg-ink-50'
              }`}
            >
              <span className="text-[10px]">{p.icon}</span>
              {p.label}
            </button>
          ))}
        </nav>
        <div className="flex items-center gap-2">
          <div className="w-1.5 h-1.5 bg-lime rounded-full animate-pulse" />
          <span className="text-[10px] font-mono text-ink-400">LIVE</span>
        </div>
      </header>

      {/* Main Content */}
      <main className="flex-1 overflow-y-auto overflow-x-hidden">
        {activePage === 'data-agent' && <DataAgentPage />}
        {activePage === 'storage' && <StoragePage />}
        {activePage === 'query' && <QueryPage />}
      </main>
    </div>
  )
}

