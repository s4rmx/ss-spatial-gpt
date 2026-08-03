import { useState } from 'react'
import { ChevronDown, ChevronRight, Download, ExternalLink, Loader, Sparkles } from 'lucide-react'

export interface CriteriaResult {
  criterion: string
  verdict: string
  note?: string
}

export interface ProgressMilestone {
  id: string
  name?: string
  status: string
  progress_pct: number
  confidence?: number
  evidence?: string[]
  rationale?: string
  criteria_results?: CriteriaResult[]
  start_date?: string | null
  end_date?: string | null
}

export interface ProgressAssessment {
  run_id: string
  scan_date?: string | null
  overall_pct: number
  summary?: string
  drivers?: string[]
  gaps?: string[]
  completed_count?: number
  at_risk_count?: number
  on_track_count?: number
  not_observed_count?: number
  milestone_count?: number
  milestones: ProgressMilestone[]
  progress_html_ready?: boolean
  progress_pdf_ready?: boolean
  site_report_pdf_ready?: boolean
  site_report_html_ready?: boolean
  status?: string
}

const STATUS_COLOR: Record<string, string> = {
  completed: 'bg-green-500/20 text-green-300',
  in_progress: 'bg-sky-500/20 text-sky-300',
  at_risk: 'bg-amber-500/20 text-amber-300',
  not_observed: 'bg-slate-500/20 text-slate-300',
  not_started: 'bg-surface text-muted',
}

const VERDICT_COLOR: Record<string, string> = {
  met: 'text-green-300',
  unmet: 'text-red-300',
  unknown: 'text-muted',
}

export function OverallProgressBar({
  pct,
  label,
  large = false,
}: {
  pct: number
  label?: string
  large?: boolean
}) {
  const clamped = Math.max(0, Math.min(100, pct))
  return (
    <div className={large ? 'mb-1' : ''}>
      <div className="flex items-end justify-between gap-3 mb-1.5">
        <div className={`font-semibold text-green-400 ${large ? 'text-3xl' : 'text-xl'}`}>
          {clamped}%
        </div>
        {label && <div className="text-xs text-muted">{label}</div>}
      </div>
      <div className={`rounded-full bg-surface overflow-hidden ${large ? 'h-3.5' : 'h-2'}`}>
        <div
          className="h-full rounded-full bg-green-400 transition-all duration-500"
          style={{ width: `${clamped}%` }}
        />
      </div>
    </div>
  )
}

type Props = {
  progress: ProgressAssessment | null
  runId: string
  liveScanDate?: string | null
  assessing?: boolean
  onAssess?: () => void
  highlightId?: string | null
  showAssessControls?: boolean
  reportRuns?: { run_id: string; scan_date?: string | null }[]
  selectedRun?: string
  onSelectRun?: (id: string) => void
  compactHeader?: boolean
}

export default function ProgressInsights({
  progress,
  runId,
  liveScanDate,
  assessing,
  onAssess,
  highlightId,
  showAssessControls,
  reportRuns,
  selectedRun,
  onSelectRun,
  compactHeader,
}: Props) {
  const [whyOpen, setWhyOpen] = useState(true)
  const [openIds, setOpenIds] = useState<Set<string>>(() => new Set())
  const [viewHtml, setViewHtml] = useState(false)

  const scan = liveScanDate || progress?.scan_date
  const stale = Boolean(progress?.scan_date && liveScanDate && progress.scan_date !== liveScanDate)
  const hasAssessment = Boolean(progress && progress.status !== 'not_assessed' && progress.milestones?.length)

  const toggleMs = (id: string) => {
    setOpenIds(prev => {
      const next = new Set(prev)
      if (next.has(id)) next.delete(id)
      else next.add(id)
      return next
    })
  }

  // Auto-expand highlighted milestone
  const effectiveOpen = (id: string) => openIds.has(id) || highlightId === id

  return (
    <div className="space-y-3">
      {showAssessControls && (
        <div className="flex flex-wrap items-center gap-2">
          {!compactHeader && (
            <h2 className="text-sm font-medium text-slate-200 mr-auto">Progress vs site report</h2>
          )}
          {reportRuns && onSelectRun && (
            <select
              className="bg-surface border border-border rounded-lg px-3 py-1.5 text-sm text-slate-200 focus:outline-none focus:border-accent min-w-[12rem]"
              value={selectedRun || ''}
              onChange={e => onSelectRun(e.target.value)}
            >
              <option value="">Select a run…</option>
              {reportRuns.map(r => (
                <option key={r.run_id} value={r.run_id}>
                  {r.run_id}{r.scan_date ? ` · ${r.scan_date}` : ''}
                </option>
              ))}
            </select>
          )}
          {onAssess && (
            <button
              type="button"
              disabled={!runId || assessing}
              onClick={onAssess}
              className="flex items-center gap-1.5 text-sm bg-accent-violet text-surface font-semibold px-3 py-1.5 rounded-lg disabled:opacity-40"
            >
              {assessing ? <Loader size={14} className="animate-spin" /> : <Sparkles size={14} />}
              Assess
            </button>
          )}
        </div>
      )}

      {!hasAssessment ? (
        <p className="text-xs text-muted">
          {runId
            ? 'No progress assessment yet. Assess against a site report to see % and why.'
            : 'Select a run with a site report, then Assess.'}
        </p>
      ) : (
        <>
          <OverallProgressBar
            pct={progress!.overall_pct}
            large
            label={`${progress!.run_id}${scan ? ` · scan ${scan}` : ''}`}
          />
          <div className="flex flex-wrap gap-2 text-[11px]">
            <span className="px-2 py-0.5 rounded-full bg-green-500/15 text-green-300">
              {progress!.completed_count ?? 0} completed
            </span>
            <span className="px-2 py-0.5 rounded-full bg-amber-500/15 text-amber-300">
              {progress!.at_risk_count ?? 0} at risk
            </span>
            <span className="px-2 py-0.5 rounded-full bg-slate-500/20 text-slate-300">
              {progress!.not_observed_count ?? 0} not observed
            </span>
            <span className="px-2 py-0.5 rounded-full bg-sky-500/15 text-sky-300">
              {progress!.on_track_count ?? 0} on track
            </span>
          </div>

          {stale && (
            <p className="text-[11px] text-amber-300/90">
              Scan date changed since last assess ({progress!.scan_date} → {liveScanDate}). Re-run Assess for updated scores.
            </p>
          )}

          {progress!.summary && (
            <p className="text-sm text-slate-300">{progress!.summary}</p>
          )}

          <div className="flex flex-wrap gap-2">
            <button
              type="button"
              onClick={() => setViewHtml(v => !v)}
              className="flex items-center gap-1.5 text-xs border border-border px-2.5 py-1.5 rounded-lg text-slate-200 hover:border-accent"
            >
              <ExternalLink size={12} />
              {viewHtml ? 'Hide report' : 'View progress report'}
            </button>
            <a
              href={`/api/runs/${runId}/progress/pdf`}
              download
              className="flex items-center gap-1.5 text-xs border border-border px-2.5 py-1.5 rounded-lg text-slate-200 hover:border-accent"
            >
              <Download size={12} /> Progress PDF
            </a>
            <a
              href={`/api/runs/${runId}/report/pdf`}
              download
              className={`flex items-center gap-1.5 text-xs border border-border px-2.5 py-1.5 rounded-lg ${
                progress!.site_report_pdf_ready === false
                  ? 'opacity-40 pointer-events-none text-muted'
                  : 'text-slate-200 hover:border-accent'
              }`}
            >
              <Download size={12} /> Site report PDF
            </a>
          </div>

          {viewHtml && (
            <div className="border border-border rounded-xl overflow-hidden bg-surface" style={{ height: '42vh' }}>
              <iframe
                title="Progress report"
                src={`/api/runs/${runId}/progress/html`}
                className="w-full h-full border-0"
              />
            </div>
          )}

          <button
            type="button"
            onClick={() => setWhyOpen(o => !o)}
            className="flex items-center gap-1.5 text-sm text-slate-200 font-medium"
          >
            {whyOpen ? <ChevronDown size={16} /> : <ChevronRight size={16} />}
            Expand Insights?
          </button>

          {whyOpen && (
            <div className="space-y-3 border border-border rounded-xl p-3 bg-surface-1">
              {(!!progress!.drivers?.length || !!progress!.gaps?.length) && (
                <div className="grid sm:grid-cols-2 gap-3">
                  <div>
                    <div className="text-[11px] text-muted mb-1">What supports this %</div>
                    <ul className="text-xs text-slate-300 space-y-1 list-disc pl-4">
                      {(progress!.drivers || []).map((d, i) => <li key={i}>{d}</li>)}
                      {!progress!.drivers?.length && <li className="text-muted list-none -ml-4">—</li>}
                    </ul>
                  </div>
                  <div>
                    <div className="text-[11px] text-muted mb-1">Gaps / not observed</div>
                    <ul className="text-xs text-slate-300 space-y-1 list-disc pl-4">
                      {(progress!.gaps || []).map((g, i) => <li key={i}>{g}</li>)}
                      {!progress!.gaps?.length && <li className="text-muted list-none -ml-4">—</li>}
                    </ul>
                  </div>
                </div>
              )}

              <div className="space-y-2 pt-1">
                {(progress!.milestones || []).map(pm => {
                  const open = effectiveOpen(pm.id)
                  return (
                    <div
                      key={pm.id}
                      className={`rounded-lg border px-3 py-2 ${
                        highlightId === pm.id ? 'border-accent/50 bg-accent/5' : 'border-border/80'
                      }`}
                    >
                      <button
                        type="button"
                        onClick={() => toggleMs(pm.id)}
                        className="w-full flex items-center gap-2 text-left"
                      >
                        {open ? <ChevronDown size={14} className="text-muted shrink-0" /> : <ChevronRight size={14} className="text-muted shrink-0" />}
                        <span className="text-sm text-slate-200 truncate flex-1">{pm.name || pm.id}</span>
                        <span className={`text-[10px] px-1.5 py-0.5 rounded ${STATUS_COLOR[pm.status] || STATUS_COLOR.not_observed}`}>
                          {pm.status.replace(/_/g, ' ')}
                        </span>
                        <span className="text-xs text-green-400 w-10 text-right">{pm.progress_pct}%</span>
                      </button>
                      <div className="h-1.5 rounded-full bg-surface overflow-hidden mt-1.5 ml-5">
                        <div
                          className="h-full rounded-full bg-green-400"
                          style={{ width: `${Math.max(0, Math.min(100, pm.progress_pct))}%` }}
                        />
                      </div>
                      {open && (
                        <div className="ml-5 mt-2 space-y-2">
                          {pm.rationale && (
                            <p className="text-[11px] text-slate-300">{pm.rationale}</p>
                          )}
                          {!!pm.criteria_results?.length && (
                            <ul className="text-[11px] space-y-1">
                              {pm.criteria_results.map((c, i) => (
                                <li key={i} className={VERDICT_COLOR[c.verdict] || VERDICT_COLOR.unknown}>
                                  <span className="font-medium">[{c.verdict}]</span> {c.criterion}
                                  {c.note ? ` — ${c.note}` : ''}
                                </li>
                              ))}
                            </ul>
                          )}
                          {!!pm.evidence?.length && (
                            <p className="text-[10px] text-muted">
                              Evidence: {pm.evidence.join(' · ')}
                            </p>
                          )}
                        </div>
                      )}
                    </div>
                  )
                })}
              </div>
            </div>
          )}
        </>
      )}
    </div>
  )
}
