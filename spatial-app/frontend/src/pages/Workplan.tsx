import { useEffect, useMemo, useRef, useState } from 'react'
import { Loader, Save, Sparkles, Upload, X } from 'lucide-react'
import ProgressInsights, {
  OverallProgressBar,
  type ProgressAssessment,
  type ProgressMilestone,
} from '../components/ProgressInsights'

interface Milestone {
  id: string
  name: string
  start_date?: string | null
  end_date?: string | null
  start_week?: number | null
  end_week?: number | null
  duration_weeks?: number | null
  description?: string
  check_criteria?: string[]
  expected_signals?: string[]
  manual_status?: string | null
  manual_progress_pct?: number | null
}

interface Workplan {
  version?: number
  source_filename?: string | null
  updated_at?: string | null
  expanded_at?: string | null
  milestones: Milestone[]
}

interface RunOption {
  run_id: string
  has_report?: boolean
  scan_date?: string | null
}

const DAY_MS = 86_400_000
const ROW_H = 36
const LABEL_W = 148
const CHART_PAD_TOP = 36
const CHART_PAD_BOTTOM = 16

const BAR_FILL: Record<string, string> = {
  completed: '#34d399',
  in_progress: '#38bdf8',
  at_risk: '#fbbf24',
  not_observed: '#64748b',
  not_started: '#475569',
}

const STATUS_COLOR: Record<string, string> = {
  completed: 'bg-green-500/20 text-green-300',
  in_progress: 'bg-sky-500/20 text-sky-300',
  at_risk: 'bg-amber-500/20 text-amber-300',
  not_observed: 'bg-slate-500/20 text-slate-300',
  not_started: 'bg-surface text-muted',
}

function criteriaToText(list?: string[]) {
  return (list || []).join('\n')
}

function textToList(text: string) {
  return text.split(/\n|,/).map(s => s.trim()).filter(Boolean)
}

function parseISO(d?: string | null): number | null {
  if (!d) return null
  const t = Date.parse(d)
  return Number.isNaN(t) ? null : t
}

function addDays(ts: number, days: number) {
  return ts + days * DAY_MS
}

function startOfMonth(ts: number) {
  const d = new Date(ts)
  return Date.UTC(d.getUTCFullYear(), d.getUTCMonth(), 1)
}

function nextMonth(ts: number) {
  const d = new Date(ts)
  return Date.UTC(d.getUTCFullYear(), d.getUTCMonth() + 1, 1)
}

function formatMonth(ts: number) {
  return new Date(ts).toLocaleDateString(undefined, { month: 'short', year: '2-digit', timeZone: 'UTC' })
}

function weeksBetween(start?: string | null, end?: string | null): number | null {
  const a = parseISO(start)
  const b = parseISO(end)
  if (a == null || b == null || b < a) return null
  return Math.max(1, Math.round((b - a) / (7 * DAY_MS)))
}

function clamp01(x: number) {
  return Math.max(0, Math.min(1, x))
}

type LayoutBar = {
  m: Milestone
  row: number
  x0: number
  x1: number
  midX: number
  midY: number
  status?: string
  progressPct?: number
}

function buildTimeline(milestones: Milestone[]) {
  const dated = milestones
    .map(m => ({ m, s: parseISO(m.start_date), e: parseISO(m.end_date) }))
    .filter(x => x.s != null && x.e != null) as { m: Milestone; s: number; e: number }[]

  if (!dated.length) {
    const now = Date.now()
    const rangeStart = startOfMonth(now)
    const rangeEnd = nextMonth(addDays(now, 90))
    return {
      rangeStart,
      rangeEnd,
      span: rangeEnd - rangeStart,
      months: [] as { start: number; end: number; label: string }[],
      bars: [] as LayoutBar[],
    }
  }

  let min = Math.min(...dated.map(d => d.s))
  let max = Math.max(...dated.map(d => d.e))
  min = startOfMonth(addDays(min, -7))
  max = nextMonth(addDays(max, 14))
  const span = Math.max(DAY_MS, max - min)

  const months: { start: number; end: number; label: string }[] = []
  for (let t = min; t < max; t = nextMonth(t)) {
    const end = Math.min(nextMonth(t), max)
    months.push({ start: t, end, label: formatMonth(t) })
  }

  // Sort rows by start date for readability
  const sorted = [...dated].sort((a, b) => a.s - b.s || a.e - b.e)
  const bars: LayoutBar[] = sorted.map((d, row) => {
    const x0 = clamp01((d.s - min) / span)
    const x1 = clamp01((d.e - min) / span)
    const midX = (x0 + x1) / 2
    const midY = CHART_PAD_TOP + row * ROW_H + ROW_H / 2
    return { m: d.m, row, x0, x1: Math.max(x1, x0 + 0.012), midX, midY }
  })

  return { rangeStart: min, rangeEnd: max, months, bars, span }
}

function webPath(
  a: LayoutBar,
  b: LayoutBar,
  width: number,
): string {
  const x1 = a.midX * width
  const y1 = a.midY
  const x2 = b.midX * width
  const y2 = b.midY
  const cx = (x1 + x2) / 2
  const cy = Math.min(y1, y2) - 18 - Math.abs(y2 - y1) * 0.08
  return `M ${x1} ${y1} Q ${cx} ${cy} ${x2} ${y2}`
}

export default function Workplan() {
  const [plan, setPlan] = useState<Workplan>({ milestones: [] })
  const [loading, setLoading] = useState(true)
  const [saving, setSaving] = useState(false)
  const [expanding, setExpanding] = useState(false)
  const [assessing, setAssessing] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [notice, setNotice] = useState<string | null>(null)
  const [runs, setRuns] = useState<RunOption[]>([])
  const [selectedRun, setSelectedRun] = useState('')
  const [progress, setProgress] = useState<ProgressAssessment | null>(null)
  const [selectedId, setSelectedId] = useState<string | null>(null)
  const [chartWidth, setChartWidth] = useState(800)
  const fileRef = useRef<HTMLInputElement>(null)
  const chartRef = useRef<HTMLDivElement>(null)

  const fetchPlan = async () => {
    setLoading(true)
    try {
      const r = await fetch('/api/workplan')
      const data = await r.json()
      setPlan({ milestones: [], ...data })
    } catch (e: any) {
      setError(e.message || 'Failed to load workplan')
    } finally {
      setLoading(false)
    }
  }

  const fetchRuns = async () => {
    try {
      const r = await fetch('/api/runs')
      const data: RunOption[] = await r.json()
      setRuns(Array.isArray(data) ? data : [])
    } catch { /* ignore */ }
  }

  const fetchProgress = async (runId: string) => {
    if (!runId) { setProgress(null); return }
    try {
      const r = await fetch(`/api/runs/${encodeURIComponent(runId)}/progress`)
      if (!r.ok) { setProgress(null); return }
      const data = await r.json()
      if (data.status === 'not_assessed') {
        setProgress(null)
        return
      }
      setProgress(data)
    } catch { setProgress(null) }
  }

  useEffect(() => {
    fetchPlan()
    fetchRuns()
    const onFocus = () => fetchRuns()
    window.addEventListener('focus', onFocus)
    const id = window.setInterval(fetchRuns, 5000)
    return () => {
      window.removeEventListener('focus', onFocus)
      window.clearInterval(id)
    }
  }, [])

  // Auto-pick only when nothing selected yet — do not override user choice on poll.
  useEffect(() => {
    if (selectedRun) return
    const withReport = runs.filter(x => x.has_report)
    if (withReport.length) setSelectedRun(withReport[0].run_id)
  }, [runs, selectedRun])

  useEffect(() => { if (selectedRun) fetchProgress(selectedRun) }, [selectedRun])

  useEffect(() => {
    const el = chartRef.current
    if (!el) return
    const ro = new ResizeObserver(() => setChartWidth(el.clientWidth))
    ro.observe(el)
    setChartWidth(el.clientWidth)
    return () => ro.disconnect()
  }, [plan.milestones.length, loading])

  const progressById = useMemo(() => {
    const map = new Map<string, ProgressMilestone>()
    for (const p of progress?.milestones || []) map.set(p.id, p)
    return map
  }, [progress])

  const timeline = useMemo(() => buildTimeline(plan.milestones), [plan.milestones])

  const bars = useMemo(() => {
    return timeline.bars.map(b => {
      const p = progressById.get(b.m.id)
      return {
        ...b,
        status: p?.status,
        progressPct: p?.progress_pct,
      }
    })
  }, [timeline.bars, progressById])

  const chartHeight = CHART_PAD_TOP + Math.max(1, bars.length) * ROW_H + CHART_PAD_BOTTOM

  const selected = plan.milestones.find(m => m.id === selectedId) || null
  const selectedProgress = selectedId ? progressById.get(selectedId) : undefined

  const scanMarkerX = useMemo(() => {
    // Prefer live run scan_date (editable on Dashboard / Run Detail), not the cached assessment.
    const live = runs.find(r => r.run_id === selectedRun)?.scan_date
    const sd = live || progress?.scan_date
    const t = parseISO(sd)
    if (t == null || !timeline.span) return null
    return clamp01((t - timeline.rangeStart) / timeline.span)
  }, [progress, selectedRun, runs, timeline])

  const liveScanDate = runs.find(r => r.run_id === selectedRun)?.scan_date || progress?.scan_date || null

  const updateMilestone = (id: string, patch: Partial<Milestone>) => {
    setPlan(p => ({
      ...p,
      milestones: p.milestones.map(m => {
        if (m.id !== id) return m
        const next = { ...m, ...patch }
        if ('start_date' in patch || 'end_date' in patch) {
          next.duration_weeks = weeksBetween(next.start_date, next.end_date)
        }
        return next
      }),
    }))
  }

  const onUpload = async (file: File) => {
    setError(null); setNotice(null)
    const fd = new FormData()
    fd.append('file', file)
    try {
      const r = await fetch('/api/workplan/upload', { method: 'POST', body: fd })
      const data = await r.json()
      if (!r.ok) throw new Error(data.detail || 'Upload failed')
      setPlan(data)
      setSelectedId(null)
      setNotice(`Loaded ${data.milestones?.length || 0} milestones from ${file.name}`)
      setProgress(null)
    } catch (e: any) {
      setError(e.message || 'Upload failed')
    }
  }

  const onSave = async () => {
    setSaving(true); setError(null); setNotice(null)
    try {
      const r = await fetch('/api/workplan', {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(plan),
      })
      const data = await r.json()
      if (!r.ok) throw new Error(data.detail || 'Save failed')
      setPlan(data)
      setNotice('Workplan saved')
    } catch (e: any) {
      setError(e.message || 'Save failed')
    } finally {
      setSaving(false)
    }
  }

  const onExpand = async (force = false) => {
    setExpanding(true); setError(null); setNotice(null)
    try {
      const saveRes = await fetch('/api/workplan', {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(plan),
      })
      if (!saveRes.ok) {
        const d = await saveRes.json()
        throw new Error(d.detail || 'Save before expand failed')
      }
      const r = await fetch('/api/workplan/expand', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ force }),
      })
      const data = await r.json()
      if (!r.ok) throw new Error(typeof data.detail === 'string' ? data.detail : 'AI expand failed')
      setPlan(data)
      setNotice(force
        ? 'AI rewrote descriptions and check criteria'
        : 'AI filled empty descriptions and check criteria')
    } catch (e: any) {
      setError(e.message || 'AI expand failed')
    } finally {
      setExpanding(false)
    }
  }

  const onAssess = async () => {
    if (!selectedRun) return
    setAssessing(true); setError(null); setNotice(null)
    try {
      await fetch('/api/workplan', {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(plan),
      })
      const r = await fetch('/api/workplan/assess', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ run_id: selectedRun }),
      })
      const data = await r.json()
      if (!r.ok) throw new Error(typeof data.detail === 'string' ? data.detail : 'Assess failed')
      await fetchProgress(selectedRun)
      setNotice(`Progress assessed against ${selectedRun}`)
    } catch (e: any) {
      setError(e.message || 'Assess failed')
    } finally {
      setAssessing(false)
    }
  }

  const reportRuns = runs.filter(r => r.has_report)
  const hasMilestones = plan.milestones.length > 0

  return (
    <div className="p-6 h-full flex flex-col min-h-0">
      <div className="flex flex-wrap items-start justify-between gap-4 mb-4 shrink-0">
        <div>
          <h1 className="text-xl font-semibold text-slate-100">Workplan</h1>
          <p className="text-muted text-sm mt-0.5">
            Calendar timeline · select a bar to edit · Fill with AI for descriptions
          </p>
          {plan.source_filename && (
            <p className="text-muted text-xs mt-1">Source: {plan.source_filename}</p>
          )}
        </div>
        <div className="flex flex-wrap gap-2">
          <input
            ref={fileRef}
            type="file"
            accept=".csv,text/csv"
            className="hidden"
            onChange={e => {
              const f = e.target.files?.[0]
              if (f) onUpload(f)
              e.target.value = ''
            }}
          />
          <button
            type="button"
            onClick={() => fileRef.current?.click()}
            className="flex items-center gap-1.5 text-sm border border-border px-3 py-2 rounded-lg text-slate-200 hover:border-accent"
          >
            <Upload size={14} /> Upload CSV
          </button>
          <button
            type="button"
            disabled={!hasMilestones || expanding}
            onClick={() => onExpand(false)}
            title="AI fills empty descriptions, check criteria, and signals only — keeps your existing text. Dates are never changed."
            className="flex items-center gap-1.5 text-sm bg-accent/15 text-accent border border-accent/30 px-3 py-2 rounded-lg hover:bg-accent/25 disabled:opacity-40"
          >
            {expanding ? <Loader size={14} className="animate-spin" /> : <Sparkles size={14} />}
            Fill with AI
          </button>
          <button
            type="button"
            disabled={!hasMilestones || expanding}
            onClick={() => onExpand(true)}
            title="AI rewrites descriptions, check criteria, and signals for every milestone — overwrites existing text. Dates are never changed."
            className="text-sm text-muted hover:text-accent px-2 py-2 disabled:opacity-40"
          >
            Rewrite all
          </button>
          <button
            type="button"
            disabled={!hasMilestones || saving}
            onClick={onSave}
            className="flex items-center gap-1.5 text-sm bg-accent text-surface font-semibold px-3 py-2 rounded-lg disabled:opacity-40"
          >
            {saving ? <Loader size={14} className="animate-spin" /> : <Save size={14} />}
            Save
          </button>
        </div>
      </div>

      {error && (
        <div className="mb-3 text-sm text-red-300 border border-red-500/30 bg-red-500/10 rounded-lg px-3 py-2 shrink-0">
          {error}
        </div>
      )}
      {notice && (
        <div className="mb-3 text-sm text-accent border border-accent/30 bg-accent/10 rounded-lg px-3 py-2 shrink-0">
          {notice}
        </div>
      )}

      {loading ? (
        <div className="text-muted text-sm py-12 text-center">Loading workplan…</div>
      ) : !hasMilestones ? (
        <div className="border border-dashed border-border rounded-xl p-10 text-center">
          <p className="text-slate-200 text-sm mb-2">No workplan yet</p>
          <p className="text-muted text-xs mb-4 max-w-md mx-auto">
            Upload a schedule CSV, then click a milestone on the timeline to edit dates and details.
          </p>
          <button
            type="button"
            onClick={() => fileRef.current?.click()}
            className="inline-flex items-center gap-1.5 text-sm bg-accent text-surface font-semibold px-4 py-2 rounded-lg"
          >
            <Upload size={14} /> Upload schedule CSV
          </button>
        </div>
      ) : (
        <div className="flex-1 min-h-0 flex flex-col gap-4">
          {progress && (
            <div className="border border-border rounded-xl bg-surface-1 px-4 py-3 shrink-0">
              <OverallProgressBar
                pct={progress.overall_pct}
                large
                label={`Schedule progress${liveScanDate ? ` · as of ${liveScanDate}` : ''}`}
              />
            </div>
          )}

          {/* Calendar + Gantt web */}
          <div className="border border-border rounded-xl overflow-hidden bg-[#0c1220] shrink-0">
            <div className="flex border-b border-border/80">
              <div
                className="shrink-0 border-r border-border/80 px-3 py-2 text-[10px] uppercase tracking-wider text-muted flex items-end"
                style={{ width: LABEL_W }}
              >
                Milestone
              </div>
              <div className="flex-1 relative min-w-0" style={{ height: CHART_PAD_TOP }}>
                {/* Month calendar header */}
                <div className="absolute inset-0 flex">
                  {timeline.months.map(mo => {
                    const left = clamp01((mo.start - timeline.rangeStart) / (timeline.span || 1)) * 100
                    const width = clamp01((mo.end - mo.start) / (timeline.span || 1)) * 100
                    return (
                      <div
                        key={mo.start}
                        className="absolute top-0 bottom-0 border-l border-white/5 flex flex-col justify-end pb-1.5 px-1.5"
                        style={{ left: `${left}%`, width: `${width}%` }}
                      >
                        <span className="text-[10px] text-slate-400 font-medium truncate">{mo.label}</span>
                      </div>
                    )
                  })}
                </div>
              </div>
            </div>

            <div className="flex max-h-[min(52vh,520px)] overflow-auto">
              {/* Row labels */}
              <div className="shrink-0 border-r border-border/80" style={{ width: LABEL_W }}>
                <div style={{ height: CHART_PAD_TOP }} />
                {bars.map(b => (
                  <button
                    key={b.m.id}
                    type="button"
                    onClick={() => setSelectedId(b.m.id === selectedId ? null : b.m.id)}
                    className={`w-full text-left px-3 truncate text-xs transition-colors ${
                      selectedId === b.m.id
                        ? 'bg-accent/15 text-accent'
                        : 'text-slate-300 hover:bg-white/5'
                    }`}
                    style={{ height: ROW_H }}
                    title={b.m.name}
                  >
                    {b.m.name}
                  </button>
                ))}
                <div style={{ height: CHART_PAD_BOTTOM }} />
              </div>

              {/* Chart canvas */}
              <div ref={chartRef} className="relative flex-1 min-w-[640px]" style={{ height: chartHeight }}>
                {/* Month grid lines */}
                {timeline.months.map(mo => {
                  const left = clamp01((mo.start - timeline.rangeStart) / (timeline.span || 1)) * 100
                  return (
                    <div
                      key={`g-${mo.start}`}
                      className="absolute top-0 bottom-0 border-l border-white/[0.04]"
                      style={{ left: `${left}%` }}
                    />
                  )
                })}

                {/* Today / today-ish guide across full height — only months already drawn */}
                {/* Web of schedule links */}
                <svg
                  className="absolute inset-0 pointer-events-none"
                  width={chartWidth}
                  height={chartHeight}
                >
                  <defs>
                    <linearGradient id="webStroke" x1="0%" y1="0%" x2="100%" y2="0%">
                      <stop offset="0%" stopColor="#38bdf8" stopOpacity="0.05" />
                      <stop offset="50%" stopColor="#38bdf8" stopOpacity="0.35" />
                      <stop offset="100%" stopColor="#a78bfa" stopOpacity="0.05" />
                    </linearGradient>
                  </defs>
                  {bars.slice(0, -1).map((a, i) => {
                    const b = bars[i + 1]
                    const active = selectedId === a.m.id || selectedId === b.m.id
                    return (
                      <path
                        key={`${a.m.id}-${b.m.id}`}
                        d={webPath(a, b, chartWidth)}
                        fill="none"
                        stroke={active ? '#38bdf8' : 'url(#webStroke)'}
                        strokeWidth={active ? 1.6 : 1}
                        strokeOpacity={active ? 0.7 : 0.45}
                      />
                    )
                  })}
                </svg>

                {/* Scan date marker */}
                {scanMarkerX != null && (
                  <div
                    className="absolute top-0 bottom-0 w-px bg-amber-400/70 z-10"
                    style={{ left: `${scanMarkerX * 100}%` }}
                    title={`Scan date${liveScanDate ? `: ${liveScanDate}` : ''}`}
                  >
                    <span className="absolute top-1 left-1 text-[9px] text-amber-300 whitespace-nowrap">
                      scan{liveScanDate ? ` ${liveScanDate.slice(5)}` : ''}
                    </span>
                  </div>
                )}

                {/* Gantt bars */}
                {bars.map(b => {
                  const active = selectedId === b.m.id
                  const color = BAR_FILL[b.status || ''] || (active ? '#38bdf8' : '#1d4ed8')
                  const left = b.x0 * 100
                  const width = Math.max(0.8, (b.x1 - b.x0) * 100)
                  return (
                    <button
                      key={b.m.id}
                      type="button"
                      onClick={() => setSelectedId(active ? null : b.m.id)}
                      className={`absolute rounded-md border transition-all text-left overflow-hidden group ${
                        active
                          ? 'border-sky-300/80 shadow-[0_0_20px_rgba(56,189,248,0.35)] z-20'
                          : 'border-sky-500/20 hover:border-sky-400/50 z-10'
                      }`}
                      style={{
                        top: CHART_PAD_TOP + b.row * ROW_H + 7,
                        height: ROW_H - 14,
                        left: `${left}%`,
                        width: `${width}%`,
                        background: `linear-gradient(90deg, ${color}cc, ${color}66)`,
                      }}
                      title={`${b.m.name}\n${b.m.start_date || '?'} → ${b.m.end_date || '?'}`}
                    >
                      {/* progress fill overlay — green */}
                      {b.progressPct != null && (
                        <span
                          className="absolute inset-y-0 left-0 bg-green-400/35"
                          style={{ width: `${Math.max(0, Math.min(100, b.progressPct))}%` }}
                        />
                      )}
                      <span
                        className={`relative px-2 text-[10px] font-medium truncate block ${
                          active ? 'text-white' : 'text-sky-50/90'
                        }`}
                        style={{ lineHeight: `${ROW_H - 14}px` }}
                      >
                        {width > 6 ? b.m.name : ''}
                      </span>
                    </button>
                  )
                })}

                {/* Node dots at midpoints for web feel */}
                {bars.map(b => (
                  <div
                    key={`n-${b.m.id}`}
                    className={`absolute rounded-full border pointer-events-none z-30 ${
                      selectedId === b.m.id
                        ? 'bg-sky-300 border-white w-2.5 h-2.5'
                        : 'bg-sky-500/80 border-sky-200/40 w-1.5 h-1.5'
                    }`}
                    style={{
                      left: `calc(${b.midX * 100}% - ${selectedId === b.m.id ? 5 : 3}px)`,
                      top: b.midY - (selectedId === b.m.id ? 5 : 3),
                      boxShadow: selectedId === b.m.id ? '0 0 12px rgba(56,189,248,0.8)' : undefined,
                    }}
                  />
                ))}
              </div>
            </div>
          </div>

          {/* Selected milestone detail — only one expanded */}
          {selected ? (
            <div className="border border-border bg-surface-1 rounded-xl p-4 shrink-0">
              <div className="flex items-start justify-between gap-3 mb-3">
                <div className="min-w-0 flex-1">
                  <input
                    className="w-full bg-transparent text-slate-100 font-medium text-base focus:outline-none border-b border-transparent focus:border-accent"
                    value={selected.name}
                    onChange={e => updateMilestone(selected.id, { name: e.target.value })}
                  />
                  {selectedProgress && (
                    <div className="mt-1 flex items-center gap-2">
                      <span className={`text-[10px] px-1.5 py-0.5 rounded ${STATUS_COLOR[selectedProgress.status] || STATUS_COLOR.not_observed}`}>
                        {selectedProgress.status.replace(/_/g, ' ')}
                      </span>
                      <span className="text-xs text-muted">{selectedProgress.progress_pct}%</span>
                    </div>
                  )}
                </div>
                <button
                  type="button"
                  onClick={() => setSelectedId(null)}
                  className="text-muted hover:text-slate-200 p-1"
                  title="Close"
                >
                  <X size={16} />
                </button>
              </div>

              <div className="grid sm:grid-cols-2 gap-3 mb-3">
                <div>
                  <label className="block text-[11px] text-muted mb-1">Start date</label>
                  <input
                    type="date"
                    className="w-full bg-surface border border-border rounded-lg px-3 py-2 text-sm text-slate-200 focus:outline-none focus:border-accent"
                    value={selected.start_date || ''}
                    onChange={e => updateMilestone(selected.id, { start_date: e.target.value || null })}
                  />
                </div>
                <div>
                  <label className="block text-[11px] text-muted mb-1">End date</label>
                  <input
                    type="date"
                    className="w-full bg-surface border border-border rounded-lg px-3 py-2 text-sm text-slate-200 focus:outline-none focus:border-accent"
                    value={selected.end_date || ''}
                    onChange={e => updateMilestone(selected.id, { end_date: e.target.value || null })}
                  />
                </div>
              </div>
              <p className="text-[11px] text-muted mb-3">
                Change dates to move this bar on the calendar
                {selected.duration_weeks != null ? ` · ~${selected.duration_weeks} weeks` : ''}
              </p>

              <label className="block text-[11px] text-muted mb-1">Description</label>
              <textarea
                className="w-full bg-surface border border-border rounded-lg px-3 py-2 text-sm text-slate-200 mb-3 focus:outline-none focus:border-accent resize-y min-h-[64px]"
                placeholder="Short expansion of this work package…"
                value={selected.description || ''}
                onChange={e => updateMilestone(selected.id, { description: e.target.value })}
              />
              <div className="grid sm:grid-cols-2 gap-3">
                <div>
                  <label className="block text-[11px] text-muted mb-1">Check criteria (one per line)</label>
                  <textarea
                    className="w-full bg-surface border border-border rounded-lg px-3 py-2 text-xs text-slate-200 focus:outline-none focus:border-accent resize-y min-h-[80px]"
                    value={criteriaToText(selected.check_criteria)}
                    onChange={e => updateMilestone(selected.id, { check_criteria: textToList(e.target.value) })}
                  />
                </div>
                <div>
                  <label className="block text-[11px] text-muted mb-1">Expected signals</label>
                  <textarea
                    className="w-full bg-surface border border-border rounded-lg px-3 py-2 text-xs text-slate-200 focus:outline-none focus:border-accent resize-y min-h-[80px]"
                    value={criteriaToText(selected.expected_signals)}
                    onChange={e => updateMilestone(selected.id, { expected_signals: textToList(e.target.value) })}
                  />
                </div>
              </div>
              {selectedProgress?.rationale && (
                <p className="text-[11px] text-muted mt-3 border-t border-border pt-3">
                  {selectedProgress.rationale}
                </p>
              )}
            </div>
          ) : (
            <div className="text-xs text-muted shrink-0 px-1">
              Click a milestone bar or label to expand its details. Dates you edit will reposition it on the timeline.
            </div>
          )}

          {/* Progress insights */}
          <section className="border border-border bg-surface-1 rounded-xl p-4 shrink-0">
            {!reportRuns.length && (
              <p className="text-xs text-muted mb-3">
                No site reports yet. Open a run and generate a site report from its Report tab.
              </p>
            )}
            <ProgressInsights
              progress={progress}
              runId={selectedRun}
              liveScanDate={liveScanDate}
              assessing={assessing}
              onAssess={onAssess}
              highlightId={selectedId}
              showAssessControls
              reportRuns={reportRuns}
              selectedRun={selectedRun}
              onSelectRun={setSelectedRun}
            />
          </section>
        </div>
      )}
    </div>
  )
}
