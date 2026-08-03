import { useState } from 'react'
import { ChevronDown, ChevronRight, Download, ExternalLink } from 'lucide-react'

export interface KeyChange {
  category: string
  title: string
  detail?: string
  direction: string
}

export interface ChangeAnalysis {
  cmp_id?: string
  earlier_run_id?: string
  later_run_id?: string
  earlier_scan_date?: string | null
  later_scan_date?: string | null
  summary?: string
  severity_delta?: number
  added?: string[]
  removed?: string[]
  increased_activity?: string[]
  key_changes?: KeyChange[]
  html_ready?: boolean
  pdf_ready?: boolean
  created_at?: string
}

const CATEGORY_COLOR: Record<string, string> = {
  equipment: 'bg-sky-500/20 text-sky-300',
  materials: 'bg-amber-500/20 text-amber-300',
  activities: 'bg-emerald-500/20 text-emerald-300',
  issues: 'bg-red-500/20 text-red-300',
  site_conditions: 'bg-violet-500/20 text-violet-300',
  other: 'bg-slate-500/20 text-slate-300',
}

const DIRECTION_COLOR: Record<string, string> = {
  added: 'text-green-300',
  removed: 'text-red-300',
  increased: 'text-sky-300',
  decreased: 'text-amber-300',
  changed: 'text-slate-300',
}

function BulletCard({ title, items }: { title: string; items: string[] }) {
  return (
    <div className="bg-surface border border-border rounded-lg p-3">
      <div className="text-xs text-muted mb-1.5">{title}</div>
      {items.length === 0 ? (
        <div className="text-xs text-slate-500">None listed</div>
      ) : (
        <ul className="text-xs text-slate-200 space-y-1 list-disc pl-4">
          {items.map((x, i) => (
            <li key={i}>{x}</li>
          ))}
        </ul>
      )}
    </div>
  )
}

export default function ChangeInsights({ analysis }: { analysis: ChangeAnalysis }) {
  const [openIdx, setOpenIdx] = useState<Set<number>>(() => new Set([0]))
  const cmpId = analysis.cmp_id || ''
  const sev = analysis.severity_delta ?? 0
  const changes = analysis.key_changes || []

  const toggle = (i: number) => {
    setOpenIdx(prev => {
      const next = new Set(prev)
      if (next.has(i)) next.delete(i)
      else next.add(i)
      return next
    })
  }

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center gap-2">
        <h2 className="text-sm font-medium text-slate-200 mr-auto">Change analysis</h2>
        {cmpId && analysis.html_ready && (
          <a
            href={`/api/compare/${encodeURIComponent(cmpId)}/html`}
            target="_blank"
            rel="noreferrer"
            className="flex items-center gap-1 text-xs border border-border px-2.5 py-1.5 rounded-lg text-slate-200 hover:border-accent"
          >
            <ExternalLink size={12} /> HTML
          </a>
        )}
        {cmpId && analysis.pdf_ready && (
          <a
            href={`/api/compare/${encodeURIComponent(cmpId)}/pdf`}
            download
            className="flex items-center gap-1 text-xs border border-border px-2.5 py-1.5 rounded-lg text-slate-200 hover:border-accent"
          >
            <Download size={12} /> PDF
          </a>
        )}
      </div>

      <div className="text-xs text-muted">
        {analysis.earlier_run_id}
        {analysis.earlier_scan_date ? ` · ${analysis.earlier_scan_date}` : ''}
        {' → '}
        {analysis.later_run_id}
        {analysis.later_scan_date ? ` · ${analysis.later_scan_date}` : ''}
      </div>

      <div className="flex flex-wrap gap-2 text-xs">
        <span className="bg-amber-500/15 text-amber-300 border border-amber-500/30 px-2.5 py-1 rounded-lg">
          Severity Δ {sev >= 0 ? `+${sev}` : sev}
        </span>
        <span className="bg-surface border border-border px-2.5 py-1 rounded-lg text-slate-300">
          +{analysis.added?.length ?? 0} added
        </span>
        <span className="bg-surface border border-border px-2.5 py-1 rounded-lg text-slate-300">
          −{analysis.removed?.length ?? 0} removed
        </span>
        <span className="bg-surface border border-border px-2.5 py-1 rounded-lg text-slate-300">
          {analysis.increased_activity?.length ?? 0} increased
        </span>
        <span className="bg-surface border border-border px-2.5 py-1 rounded-lg text-slate-300">
          {changes.length} key changes
        </span>
      </div>

      {analysis.summary && (
        <p className="text-sm text-slate-200 leading-relaxed">{analysis.summary}</p>
      )}

      <div className="grid grid-cols-1 gap-2">
        <BulletCard title="Added" items={analysis.added || []} />
        <BulletCard title="Removed" items={analysis.removed || []} />
        <BulletCard title="Increased activity" items={analysis.increased_activity || []} />
      </div>

      <div>
        <h3 className="text-xs font-medium text-muted mb-2">Key changes</h3>
        {changes.length === 0 && (
          <p className="text-xs text-muted">No key changes listed.</p>
        )}
        <div className="space-y-2">
          {changes.map((c, i) => {
            const open = openIdx.has(i)
            return (
              <div key={i} className="border border-border rounded-lg bg-surface overflow-hidden">
                <button
                  type="button"
                  onClick={() => toggle(i)}
                  className="w-full flex items-center gap-2 px-3 py-2 text-left hover:bg-surface-1"
                >
                  {open ? <ChevronDown size={14} className="text-muted shrink-0" /> : <ChevronRight size={14} className="text-muted shrink-0" />}
                  <span className={`text-[10px] px-1.5 py-0.5 rounded ${CATEGORY_COLOR[c.category] || CATEGORY_COLOR.other}`}>
                    {c.category}
                  </span>
                  <span className={`text-[10px] ${DIRECTION_COLOR[c.direction] || DIRECTION_COLOR.changed}`}>
                    {c.direction}
                  </span>
                  <span className="text-sm text-slate-200 truncate">{c.title}</span>
                </button>
                {open && c.detail && (
                  <div className="px-3 pb-3 text-xs text-muted leading-relaxed border-t border-border pt-2">
                    {c.detail}
                  </div>
                )}
              </div>
            )
          })}
        </div>
      </div>
    </div>
  )
}
