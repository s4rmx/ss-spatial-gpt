import { useEffect, useState } from 'react'
import { Link, useNavigate } from 'react-router-dom'
import { Plus, CheckCircle, AlertCircle, Loader, Clock, MessageSquare, ClipboardList, GitCompare } from 'lucide-react'
import CompareScansDrawer from '../components/CompareScansDrawer'

interface Run {
  run_id: string
  stage: string
  percent: number
  message: string
  target_label?: string
  query?: string
  total_frames?: number
  instances_count?: number
  elapsed_seconds?: number
  mtime: number
  scan_date?: string | null
  has_report?: boolean
  report_status?: string
}

function StatusBadge({ stage, percent }: { stage: string; percent: number }) {
  if (stage === 'done' || stage === 'ready') {
    return <span className="flex items-center gap-1 text-green-400 text-xs"><CheckCircle size={12} /> Ready</span>
  }
  if (stage === 'error') return <span className="flex items-center gap-1 text-red-400 text-xs"><AlertCircle size={12} /> Error</span>
  if (stage === 'init' || stage === 'unknown') return <span className="flex items-center gap-1 text-muted text-xs"><Clock size={12} /> Pending</span>
  return (
    <span className="flex items-center gap-1 text-accent text-xs">
      <Loader size={12} className="animate-spin" />
      {percent}%
    </span>
  )
}

function NewRunModal({
  onClose,
  onStart,
}: {
  onClose: () => void
  onStart: (input: string, query: string, scanDate: string) => void
}) {
  const [input, setInput] = useState('')
  const [query, setQuery] = useState('')
  const [scanDate, setScanDate] = useState(() => new Date().toISOString().slice(0, 10))

  return (
    <div className="fixed inset-0 bg-black/60 flex items-center justify-center z-50" onClick={onClose}>
      <div className="bg-surface-1 border border-border rounded-xl p-6 w-full max-w-lg shadow-2xl" onClick={e => e.stopPropagation()}>
        <h2 className="text-slate-100 font-semibold text-lg mb-1">New Run</h2>
        <p className="text-muted text-xs mb-4">
          Bootstraps frames only. Open the run and use <strong>Chat</strong> to count, locate, or generate reports.
        </p>

        <label className="block text-muted text-sm mb-1">Input path</label>
        <input
          className="w-full bg-surface border border-border rounded-lg px-3 py-2 text-sm text-slate-200 mb-3 focus:outline-none focus:border-accent"
          placeholder="/path/to/video.mp4 or /path/to/frames/"
          value={input}
          onChange={e => setInput(e.target.value)}
        />

        <label className="block text-muted text-sm mb-1">Scan date</label>
        <input
          type="date"
          className="w-full bg-surface border border-border rounded-lg px-3 py-2 text-sm text-slate-200 mb-3 focus:outline-none focus:border-accent"
          value={scanDate}
          onChange={e => setScanDate(e.target.value)}
        />

        <label className="block text-muted text-sm mb-1">Optional seed query</label>
        <textarea
          className="w-full bg-surface border border-border rounded-lg px-3 py-2 text-sm text-slate-200 mb-4 focus:outline-none focus:border-accent resize-none"
          rows={2}
          placeholder="e.g. How many mobile cranes? (parsed only — analysis via Chat)"
          value={query}
          onChange={e => setQuery(e.target.value)}
        />

        <div className="flex justify-end gap-3">
          <button onClick={onClose} className="px-4 py-2 text-sm text-muted hover:text-slate-200 transition-colors">
            Cancel
          </button>
          <button
            onClick={() => { if (input) { onStart(input, query, scanDate); onClose() } }}
            disabled={!input}
            className="px-4 py-2 text-sm bg-accent text-surface font-semibold rounded-lg hover:bg-sky-400 transition-colors disabled:opacity-40"
          >
            Bootstrap Run
          </button>
        </div>
      </div>
    </div>
  )
}

export default function Dashboard() {
  const navigate = useNavigate()
  const [runs, setRuns] = useState<Run[]>([])
  const [showModal, setShowModal] = useState(false)
  const [loading, setLoading] = useState(true)
  const [overallPct, setOverallPct] = useState<number | null>(null)
  const [atRisk, setAtRisk] = useState<number | null>(null)
  const [compareOpen, setCompareOpen] = useState(false)

  const fetchRuns = () =>
    fetch('/api/runs').then(r => r.json()).then(setRuns).catch(console.error).finally(() => setLoading(false))

  const fetchProgressSummary = () =>
    fetch('/api/workplan/progress')
      .then(r => r.json())
      .then(d => {
        const latest = d?.latest
        setOverallPct(latest?.overall_pct ?? null)
        setAtRisk(latest?.at_risk_count ?? null)
      })
      .catch(() => {
        setOverallPct(null)
        setAtRisk(null)
      })

  useEffect(() => {
    fetchRuns()
    fetchProgressSummary()
    const id = setInterval(() => {
      fetchRuns()
      fetchProgressSummary()
    }, 5000)
    return () => clearInterval(id)
  }, [])

  const startRun = async (inputPath: string, query: string, scanDate: string) => {
    const res = await fetch('/api/runs', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        input_path: inputPath,
        query: query || null,
        scan_date: scanDate || null,
      }),
    })
    const data = await res.json()
    if (data?.run_id) {
      navigate(`/runs/${data.run_id}`)
      return
    }
    fetchRuns()
  }

  const withReport = runs.filter(r => r.has_report).length
  const readyRuns = runs.filter(r => r.stage === 'done' || r.stage === 'ready').length

  return (
    <div className="p-6">
      <div className="flex items-center justify-between mb-6">
        <div>
          <h1 className="text-xl font-semibold text-slate-100">Dashboard</h1>
          <p className="text-muted text-sm mt-0.5">Bootstrap a scan, chat to analyze, track schedule on Workplan</p>
        </div>
        <button
          onClick={() => setShowModal(true)}
          className="flex items-center gap-2 bg-accent text-surface text-sm font-semibold px-4 py-2 rounded-lg hover:bg-sky-400 transition-colors"
        >
          <Plus size={16} /> New Run
        </button>
      </div>

      <div className="grid grid-cols-2 sm:grid-cols-4 gap-4 mb-6">
        <Link
          to="/workplan"
          className="bg-surface-1 border border-border rounded-xl p-4 hover:border-accent/40 transition-colors"
        >
          <div className="text-2xl font-bold text-accent">
            {overallPct != null ? `${overallPct}%` : '—'}
          </div>
          <div className="text-muted text-xs mt-1">Schedule progress</div>
        </Link>
        <Link
          to="/workplan"
          className="bg-surface-1 border border-border rounded-xl p-4 hover:border-accent/40 transition-colors"
        >
          <div className="text-2xl font-bold text-amber-400">
            {atRisk != null ? atRisk : '—'}
          </div>
          <div className="text-muted text-xs mt-1">At-risk milestones</div>
        </Link>
        <div className="bg-surface-1 border border-border rounded-xl p-4">
          <div className="text-2xl font-bold text-slate-200">{readyRuns}</div>
          <div className="text-muted text-xs mt-1">Ready scans</div>
          <div className="text-[10px] text-muted mt-1">{withReport} with site report</div>
        </div>
        <button
          type="button"
          onClick={() => setCompareOpen(true)}
          className="text-left bg-violet-500/15 border border-violet-400/50 rounded-xl p-4 hover:bg-violet-500/25 hover:border-violet-300/70 transition-colors"
        >
          <div className="flex items-center gap-2 text-violet-300">
            <GitCompare size={22} />
            <span className="text-lg font-bold">Compare</span>
          </div>
          <div className="text-violet-200/80 text-xs mt-1">Compare scans — change analysis</div>
        </button>
      </div>

      <div className="mb-4">
        <Link
          to="/workplan"
          className="inline-flex items-center gap-1.5 text-xs text-accent hover:underline"
        >
          <ClipboardList size={12} /> Open workplan — upload schedule & assess progress
        </Link>
      </div>

      <div className="bg-surface-1 border border-border rounded-xl overflow-hidden">
        <div className="px-4 py-3 border-b border-border text-sm font-medium text-muted grid grid-cols-12 gap-2">
          <span className="col-span-3">Run</span>
          <span className="col-span-3">Scan date</span>
          <span className="col-span-2">Report</span>
          <span className="col-span-2">Seed</span>
          <span className="col-span-2">Ready</span>
        </div>
        {loading && <div className="px-4 py-8 text-center text-muted text-sm">Loading runs…</div>}
        {!loading && runs.length === 0 && (
          <div className="px-4 py-12 text-center text-muted text-sm space-y-2">
            <p>No runs yet. Click <strong className="text-slate-200">New Run</strong> to bootstrap frames.</p>
            <p className="text-xs flex items-center justify-center gap-1.5">
              <MessageSquare size={12} /> Chat opens on the run page after you create one.
            </p>
          </div>
        )}
        {runs.map(run => (
          <div
            key={run.run_id}
            className="px-4 py-3 border-b border-border hover:bg-surface-2 transition-colors grid grid-cols-12 gap-2 items-center"
          >
            <Link to={`/runs/${run.run_id}`} className="col-span-3 text-sm text-accent font-mono truncate hover:underline">
              {run.run_id}
            </Link>
            <div className="col-span-3" onClick={e => e.stopPropagation()}>
              <input
                type="date"
                className="bg-surface border border-border rounded-md px-2 py-1 text-sm text-slate-200 focus:outline-none focus:border-accent w-full max-w-[11rem]"
                value={run.scan_date || ''}
                title="Scan date of this site walk"
                onChange={async e => {
                  const next = e.target.value
                  setRuns(prev => prev.map(r => r.run_id === run.run_id ? { ...r, scan_date: next } : r))
                  try {
                    const res = await fetch(`/api/runs/${run.run_id}/scan-date`, {
                      method: 'PATCH',
                      headers: { 'Content-Type': 'application/json' },
                      body: JSON.stringify({ scan_date: next }),
                    })
                    if (!res.ok) {
                      const body = await res.json().catch(() => ({}))
                      throw new Error(body.detail || 'Failed to update scan date')
                    }
                  } catch (err) {
                    console.error(err)
                    fetchRuns()
                  }
                }}
              />
            </div>
            <Link to={`/runs/${run.run_id}`} className="col-span-2 text-xs">
              {run.has_report ? (
                <span className="text-green-400">Site report</span>
              ) : (
                <span className="text-muted">No report</span>
              )}
            </Link>
            <Link to={`/runs/${run.run_id}`} className="col-span-2 text-sm text-muted truncate">
              {run.query || '—'}
            </Link>
            <Link to={`/runs/${run.run_id}`} className="col-span-2">
              <StatusBadge stage={run.stage} percent={run.percent} />
            </Link>
          </div>
        ))}
      </div>

      {showModal && <NewRunModal onClose={() => setShowModal(false)} onStart={startRun} />}
      <CompareScansDrawer
        open={compareOpen}
        onClose={() => setCompareOpen(false)}
        runs={runs.map(r => ({
          run_id: r.run_id,
          scan_date: r.scan_date,
          has_report: r.has_report,
        }))}
      />
    </div>
  )
}
