import { useEffect, useState } from 'react'
import { Loader, Sparkles, X } from 'lucide-react'
import ChangeInsights, { type ChangeAnalysis } from './ChangeInsights'

export interface CompareRunOption {
  run_id: string
  scan_date?: string | null
  has_report?: boolean
}

interface CompareIndexEntry {
  cmp_id: string
  earlier_run_id?: string
  later_run_id?: string
  earlier_scan_date?: string | null
  later_scan_date?: string | null
  status?: string
  created_at?: string
  summary?: string
}

interface Props {
  open: boolean
  onClose: () => void
  runs: CompareRunOption[]
}

export default function CompareScansDrawer({ open, onClose, runs }: Props) {
  const reportRuns = runs.filter(r => r.has_report)
  const [runA, setRunA] = useState('')
  const [runB, setRunB] = useState('')
  const [past, setPast] = useState<CompareIndexEntry[]>([])
  const [analysis, setAnalysis] = useState<ChangeAnalysis | null>(null)
  const [loadingList, setLoadingList] = useState(false)
  const [generating, setGenerating] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const fetchPast = () => {
    setLoadingList(true)
    fetch('/api/compare')
      .then(r => r.json())
      .then(d => setPast(d.comparisons || []))
      .catch(() => setPast([]))
      .finally(() => setLoadingList(false))
  }

  useEffect(() => {
    if (!open) return
    fetchPast()
  }, [open])

  useEffect(() => {
    if (!open) return
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose()
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [open, onClose])

  // Prefill when there are at least two report runs
  useEffect(() => {
    if (!open || reportRuns.length < 2) return
    if (!runA) setRunA(reportRuns[0].run_id)
    if (!runB) {
      const second = reportRuns.find(r => r.run_id !== reportRuns[0].run_id)
      if (second) setRunB(second.run_id)
    }
  }, [open, reportRuns, runA, runB])

  const loadComparison = async (cmpId: string) => {
    setError(null)
    try {
      const res = await fetch(`/api/compare/${encodeURIComponent(cmpId)}`)
      const body = await res.json().catch(() => ({}))
      if (!res.ok) throw new Error(body.detail || 'Failed to load comparison')
      setAnalysis(body)
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err))
    }
  }

  const generate = async () => {
    if (!runA || !runB || runA === runB) {
      setError('Select two different scans with site reports')
      return
    }
    setGenerating(true)
    setError(null)
    try {
      const res = await fetch('/api/compare', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ run_id_a: runA, run_id_b: runB }),
      })
      const body = await res.json().catch(() => ({}))
      if (!res.ok) throw new Error(typeof body.detail === 'string' ? body.detail : 'Compare failed')
      setAnalysis(body)
      fetchPast()
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err))
    } finally {
      setGenerating(false)
    }
  }

  if (!open) return null

  return (
    <div className="fixed inset-0 z-50 flex justify-end">
      <button
        type="button"
        aria-label="Close compare panel"
        className="absolute inset-0 bg-black/50"
        onClick={onClose}
      />
      <aside className="relative w-full max-w-xl md:w-1/2 h-full bg-surface-1 border-l border-border shadow-2xl flex flex-col overflow-hidden">
        <div className="flex items-center gap-2 px-4 py-3 border-b border-border shrink-0">
          <h2 className="text-slate-100 font-semibold text-base mr-auto">Compare scans</h2>
          <button
            type="button"
            onClick={onClose}
            className="p-1.5 rounded-lg text-muted hover:text-slate-200 hover:bg-surface"
            aria-label="Close"
          >
            <X size={18} />
          </button>
        </div>

        <div className="flex-1 overflow-y-auto p-4 space-y-5">
          <section className="space-y-2">
            <h3 className="text-xs font-medium text-muted uppercase tracking-wide">New comparison</h3>
            {reportRuns.length < 2 ? (
              <p className="text-xs text-muted">
                Need at least two runs with site reports. Generate a full site report on each scan first.
              </p>
            ) : (
              <>
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
                  <label className="block text-xs text-muted">
                    Scan A
                    <select
                      className="mt-1 w-full bg-surface border border-border rounded-lg px-3 py-2 text-sm text-slate-200 focus:outline-none focus:border-accent"
                      value={runA}
                      onChange={e => setRunA(e.target.value)}
                    >
                      {reportRuns.map(r => (
                        <option key={r.run_id} value={r.run_id}>
                          {r.run_id}{r.scan_date ? ` · ${r.scan_date}` : ''}
                        </option>
                      ))}
                    </select>
                  </label>
                  <label className="block text-xs text-muted">
                    Scan B
                    <select
                      className="mt-1 w-full bg-surface border border-border rounded-lg px-3 py-2 text-sm text-slate-200 focus:outline-none focus:border-accent"
                      value={runB}
                      onChange={e => setRunB(e.target.value)}
                    >
                      {reportRuns.map(r => (
                        <option key={r.run_id} value={r.run_id}>
                          {r.run_id}{r.scan_date ? ` · ${r.scan_date}` : ''}
                        </option>
                      ))}
                    </select>
                  </label>
                </div>
                <p className="text-[11px] text-muted">
                  Walks are ordered by scan date automatically (earlier → later). Text-only analysis — no images sent.
                </p>
                <button
                  type="button"
                  disabled={generating || !runA || !runB || runA === runB}
                  onClick={generate}
                  className="flex items-center gap-1.5 text-sm bg-violet-500 text-white font-semibold px-3 py-2 rounded-lg hover:bg-violet-400 disabled:opacity-40"
                >
                  {generating ? <Loader size={14} className="animate-spin" /> : <Sparkles size={14} />}
                  Generate change analysis
                </button>
              </>
            )}
          </section>

          <section className="space-y-2">
            <h3 className="text-xs font-medium text-muted uppercase tracking-wide">Past comparisons</h3>
            {loadingList && <p className="text-xs text-muted">Loading…</p>}
            {!loadingList && past.length === 0 && (
              <p className="text-xs text-muted">No comparisons yet.</p>
            )}
            <div className="space-y-1.5 max-h-40 overflow-y-auto">
              {past.map(p => (
                <button
                  key={p.cmp_id}
                  type="button"
                  onClick={() => loadComparison(p.cmp_id)}
                  className={`w-full text-left px-3 py-2 rounded-lg border transition-colors ${
                    analysis?.cmp_id === p.cmp_id
                      ? 'border-violet-400/60 bg-violet-500/10'
                      : 'border-border bg-surface hover:border-violet-400/40'
                  }`}
                >
                  <div className="text-xs text-slate-200 font-medium truncate">
                    {p.earlier_run_id}
                    {p.earlier_scan_date ? ` · ${p.earlier_scan_date}` : ''}
                    {' → '}
                    {p.later_run_id}
                    {p.later_scan_date ? ` · ${p.later_scan_date}` : ''}
                  </div>
                  {p.summary && (
                    <div className="text-[11px] text-muted mt-0.5 line-clamp-2">{p.summary}</div>
                  )}
                </button>
              ))}
            </div>
          </section>

          {error && (
            <div className="text-xs text-red-300 bg-red-500/10 border border-red-500/30 rounded-lg px-3 py-2">
              {error}
            </div>
          )}

          {generating && (
            <div className="flex items-center gap-2 text-sm text-muted">
              <Loader size={14} className="animate-spin" /> Comparing site reports…
            </div>
          )}

          {analysis && !generating && (
            <section className="border-t border-border pt-4">
              <ChangeInsights analysis={analysis} />
            </section>
          )}
        </div>
      </aside>
    </div>
  )
}
