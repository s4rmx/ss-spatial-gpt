import { useEffect, useRef, useState } from 'react'
import { useParams, Link } from 'react-router-dom'
import { ArrowLeft, ExternalLink, Download, MessageSquarePlus, RefreshCw, Send, Trash2 } from 'lucide-react'
import { BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer, Cell } from 'recharts'
import ProgressInsights, { type ProgressAssessment } from '../components/ProgressInsights'

interface RunData {
  run_id?: string
  seed_query?: string
  query?: string
  target_label?: string
  total_frames?: number
  retrieved_frames?: number
  windows?: number
  elapsed_seconds?: number
  scan_date?: string
  query_result?: { target_label?: string; counting_mode?: string; intent?: string }
  instances?: {
    totals?: { instances?: number; by_category?: Record<string, number> }
    instances?: Instance[]
  }
  latest_evidence?: {
    target_label?: string
    n_frames_with_detections?: number
    n_detections?: number
    evidence?: EvidenceCard[]
    updated_at?: number
  }
  status?: { stage?: string; percent?: number; message?: string; scan_date?: string }
}

interface Instance {
  instance_id: string
  display_name: string
  category: string
  detection_count: number
  best?: { frame?: string; confidence?: number }
}

interface EvidenceCard {
  frame: string
  score?: number
  detected?: boolean
  n_detections?: number
  overlay_url?: string | null
  frame_url?: string | null
}

interface ChatMsg {
  role: 'user' | 'assistant'
  text: string
  tool_used?: string | null
  tool_status?: string | null
  duration_s?: number
  evidence?: EvidenceCard[]
  pending?: boolean
  progressSteps?: string[]
}

interface ChatSessionMeta {
  session_id: string
  turns: number
  last_ts?: string | null
  title?: string
}

interface LogEvent {
  ts?: number
  ts_iso?: string
  event?: string
  name?: string
  status?: string
  duration_s?: number
  duration_ms?: number
  meta?: Record<string, unknown>
}

/** User-facing labels for process log stage/tool names (never brand model names). */
function friendlyProgressLabel(name: string | undefined, event?: string): string | null {
  if (!name) return null
  const key = name.toLowerCase()
  const map: Record<string, string> = {
    agent_turn: 'Starting analysis',
    agent_route: 'Choosing next step',
    parse_site_query: 'Understanding your question',
    answer_presence: 'Finding & locating object in the scan',
    locate_object: 'Finding & locating object in the scan',
    presence_coverage: 'Checking coverage across frames',
    count_instances: 'Counting tracked instances',
    count_stock_units: 'Counting stock units',
    estimate_quantity: 'Estimating quantity',
    retrieve_frames: 'Finding matching frames',
    siglip_retrieve: 'Searching frames',
    siglip_build_index: 'Building / loading frame index',
    extract_frames: 'Loading frames',
    gemini_detect: 'Running object detection on frames',
    window_build: 'Building tracking windows',
    edm_track: 'Matching instances across frames',
    vlm_estimate: 'Estimating from frames',
    generate_site_report: 'Generating site report',
    stella_trajectory: 'Estimating camera trajectory',
    sample_stations: 'Sampling walk stations',
    analyse_stations: 'Analyzing stations',
    site_synthesis: 'Writing site summary',
    evidence_crops: 'Preparing evidence crops',
    html_report: 'Building HTML report',
    get_visual_evidence: 'Fetching visual evidence',
  }
  const base = map[key] || name.replace(/_/g, ' ')
  if (event?.endsWith('_end')) {
    if (name === 'gemini_detect') return 'Object detection finished'
    return `${base} — done`
  }
  if (event?.endsWith('_start') || event === 'tool_start' || event === 'stage_start') {
    return `${base}…`
  }
  return base
}

function progressFromLogs(events: LogEvent[], sinceTs: number): string[] {
  const steps: string[] = []
  const seen = new Set<string>()
  for (const ev of events) {
    const ts = typeof ev.ts === 'number' ? ev.ts : 0
    if (ts + 0.05 < sinceTs) continue
    if (!ev.event?.includes('start') && !ev.event?.includes('end')) continue
    // Prefer start events for "now doing"; include end as completed line
    const label = friendlyProgressLabel(ev.name, ev.event)
    if (!label) continue
    const dedupeKey = `${ev.event}:${ev.name}`
    if (seen.has(dedupeKey)) continue
    seen.add(dedupeKey)
    steps.push(label)
  }
  return steps.slice(-8)
}

function extractEvidence(toolData: any): EvidenceCard[] {
  if (!toolData || typeof toolData !== 'object') return []
  const raw = toolData.evidence || toolData.details?.evidence || toolData.hits || []
  if (!Array.isArray(raw)) return []
  return raw
    .map((e: any) => {
      if (!e) return null
      const frame = e.frame || e.frame_name
      if (!frame && !e.overlay_url && !e.frame_url && !e.crop_url) return null
      return {
        ...e,
        frame,
        overlay_url: e.overlay_url || e.crop_url || null,
        frame_url: e.frame_url || null,
      }
    })
    .filter((e: any) => e && (e.overlay_url || e.frame_url || e.frame))
    .slice(0, 8)
}

function formatLogTime(ev: LogEvent): string {
  if (ev.ts_iso) {
    try {
      return new Date(ev.ts_iso).toLocaleTimeString()
    } catch {
      return ev.ts_iso
    }
  }
  if (ev.ts != null) {
    try {
      return new Date(ev.ts * 1000).toLocaleTimeString()
    } catch {
      return String(ev.ts)
    }
  }
  return '—'
}

function formatDurationS(seconds: number | null | undefined): string {
  if (seconds == null || Number.isNaN(seconds)) return '—'
  return `${seconds.toFixed(seconds >= 10 ? 1 : 2)} s`
}

function formatSessionTime(ts?: string | null): string {
  if (!ts) return ''
  const d = new Date(ts)
  if (Number.isNaN(d.getTime())) return ''
  const diff = Date.now() - d.getTime()
  if (diff < 60_000) return 'Just now'
  if (diff < 3_600_000) return `${Math.floor(diff / 60_000)}m ago`
  if (diff < 86_400_000) return `${Math.floor(diff / 3_600_000)}h ago`
  return d.toLocaleDateString(undefined, { month: 'short', day: 'numeric' })
}

function messagesFromApi(raw: any[]): ChatMsg[] {
  return (raw || []).map((m: any) => ({
    role: m.role,
    text: m.text,
    tool_used: m.tool_used,
    tool_status: m.tool_status,
    duration_s: m.duration_s,
    evidence: m.role === 'assistant' ? extractEvidence(m.tool_data) : undefined,
  }))
}

function logEventSeconds(ev: LogEvent): number | null {
  if (ev.duration_s != null) return Number(ev.duration_s)
  if (ev.duration_ms != null) return Number(ev.duration_ms) / 1000
  return null
}

const COLORS = ['#38bdf8', '#818cf8', '#34d399', '#fb923c', '#f472b6', '#facc15']

function Tab({ active, onClick, children }: { active: boolean; onClick: () => void; children: React.ReactNode }) {
  return (
    <button
      onClick={onClick}
      className={`px-4 py-2 text-sm font-medium border-b-2 transition-colors
        ${active ? 'border-accent text-accent' : 'border-transparent text-muted hover:text-slate-300'}`}
    >
      {children}
    </button>
  )
}

export default function RunDetail() {
  const { runId } = useParams<{ runId: string }>()
  const [data, setData] = useState<RunData | null>(null)
  const [tab, setTab] = useState<'chat' | 'detection' | 'report' | 'progress' | 'logs'>('chat')
  const [reportStatus, setReportStatus] = useState<any>(null)
  const [generatingReport, setGeneratingReport] = useState(false)
  const [progress, setProgress] = useState<ProgressAssessment | null>(null)
  const [assessing, setAssessing] = useState(false)

  const [sessionId, setSessionId] = useState<string | null>(null)
  const [messages, setMessages] = useState<ChatMsg[]>([])
  const [input, setInput] = useState('')
  const [sending, setSending] = useState(false)
  const [logs, setLogs] = useState<LogEvent[]>([])
  const [chatRestored, setChatRestored] = useState(false)
  const [sessions, setSessions] = useState<ChatSessionMeta[]>([])
  const [loadingSession, setLoadingSession] = useState(false)
  const chatEnd = useRef<HTMLDivElement>(null)

  const sessionStorageKey = runId ? `spatialgpt.chat.session.${runId}` : ''
  const legacySessionStorageKey = runId ? `siteai.chat.session.${runId}` : ''

  const readStoredSessionId = () => {
    if (!sessionStorageKey) return null
    const current = localStorage.getItem(sessionStorageKey)
    if (current) return current
    if (!legacySessionStorageKey) return null
    const legacy = localStorage.getItem(legacySessionStorageKey)
    if (legacy) {
      localStorage.setItem(sessionStorageKey, legacy)
      localStorage.removeItem(legacySessionStorageKey)
      return legacy
    }
    return null
  }

  const fetchData = () =>
    fetch(`/api/runs/${runId}`).then(r => r.json()).then(setData).catch(console.error)

  const fetchReportStatus = () =>
    fetch(`/api/runs/${runId}/report`).then(r => r.json()).then(setReportStatus).catch(console.error)

  const fetchProgress = () => {
    if (!runId) return
    fetch(`/api/runs/${runId}/progress`)
      .then(r => r.json())
      .then(d => {
        if (d?.status === 'not_assessed') setProgress(null)
        else setProgress(d)
      })
      .catch(() => setProgress(null))
  }

  const fetchLogs = () =>
    fetch(`/api/runs/${runId}/logs?limit=150`)
      .then(r => r.json())
      .then(d => setLogs(d.events || []))
      .catch(console.error)

  const fetchSessions = () => {
    if (!runId) return
    fetch(`/api/runs/${runId}/chat/sessions`)
      .then(r => r.json())
      .then(d => setSessions(Array.isArray(d) ? d : []))
      .catch(console.error)
  }

  const applySession = (sid: string | null, msgs: ChatMsg[]) => {
    setSessionId(sid)
    setMessages(msgs)
    if (!sessionStorageKey) return
    if (sid) localStorage.setItem(sessionStorageKey, sid)
    else localStorage.removeItem(sessionStorageKey)
  }

  const loadSession = async (sid: string) => {
    if (!runId || sending) return
    setLoadingSession(true)
    try {
      const r = await fetch(`/api/runs/${runId}/chat/sessions/${encodeURIComponent(sid)}`)
      if (!r.ok) throw new Error('session missing')
      const body = await r.json()
      applySession(sid, messagesFromApi(body.messages || []))
    } catch {
      fetchSessions()
    } finally {
      setLoadingSession(false)
    }
  }

  const startNewChat = () => {
    if (sending) return
    applySession(null, [])
  }

  const deleteSession = async (sid: string, e: { stopPropagation: () => void }) => {
    e.stopPropagation()
    if (!runId || sending) return
    if (!window.confirm('Delete this chat?')) return
    try {
      await fetch(`/api/runs/${runId}/chat/sessions/${encodeURIComponent(sid)}`, { method: 'DELETE' })
      if (sessionId === sid) applySession(null, [])
      fetchSessions()
    } catch {
      /* ignore */
    }
  }

  // Restore last session + load history list
  useEffect(() => {
    if (!runId || !sessionStorageKey) return
    let cancelled = false
    setChatRestored(false)
    setMessages([])
    setSessionId(null)
    fetchSessions()

    const saved = readStoredSessionId()
    if (!saved) {
      setChatRestored(true)
      return
    }

    fetch(`/api/runs/${runId}/chat/sessions/${encodeURIComponent(saved)}`)
      .then(async r => {
        if (!r.ok) throw new Error('session missing')
        return r.json()
      })
      .then(body => {
        if (cancelled) return
        applySession(saved, messagesFromApi(body.messages || []))
      })
      .catch(() => {
        if (!cancelled) localStorage.removeItem(sessionStorageKey)
      })
      .finally(() => {
        if (!cancelled) setChatRestored(true)
      })

    return () => { cancelled = true }
  }, [runId, sessionStorageKey])

  useEffect(() => {
    fetchData()
    fetchReportStatus()
    fetchLogs()
    fetchProgress()
    const id = setInterval(() => {
      fetchData()
      fetchReportStatus()
      if (tab === 'logs') fetchLogs()
      if (tab === 'progress') fetchProgress()
    }, 4000)
    return () => clearInterval(id)
  }, [runId, tab])

  useEffect(() => {
    chatEnd.current?.scrollIntoView({ behavior: 'smooth' })
  }, [messages])

  const sendChat = async () => {
    if (!input.trim() || sending) return
    const msg = input.trim()
    setInput('')
    const sinceTs = Date.now() / 1000
    setMessages(m => [
      ...m,
      { role: 'user', text: msg },
      {
        role: 'assistant',
        text: 'Working on your question…',
        pending: true,
        progressSteps: ['Starting analysis…'],
      },
    ])
    setSending(true)

    const pollId = window.setInterval(async () => {
      try {
        const r = await fetch(`/api/runs/${runId}/logs?limit=80`)
        const d = await r.json()
        const events: LogEvent[] = d.events || []
        const steps = progressFromLogs(events, sinceTs)
        if (!steps.length) return
        setMessages(prev => {
          const next = [...prev]
          const last = next[next.length - 1]
          if (!last?.pending) return prev
          next[next.length - 1] = {
            ...last,
            text: steps[steps.length - 1] || last.text,
            progressSteps: steps,
          }
          return next
        })
      } catch {
        /* ignore poll errors while chat runs */
      }
    }, 1000)

    try {
      const res = await fetch(`/api/runs/${runId}/chat`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ message: msg, session_id: sessionId }),
      })
      const body = await res.json()
      if (!res.ok) throw new Error(body.detail || 'Chat failed')

      const isReset = msg.toLowerCase() === '/reset' || msg.toLowerCase() === 'reset'
      if (isReset) {
        applySession(null, [{
          role: 'assistant',
          text: body.assistant_message || 'Session reset.',
        }])
        fetchSessions()
        return
      }

      setSessionId(body.session_id)
      if (sessionStorageKey && body.session_id) {
        localStorage.setItem(sessionStorageKey, body.session_id)
      }
      setMessages(m => {
        const next = m.filter(x => !x.pending)
        return [...next, {
          role: 'assistant' as const,
          text: body.assistant_message,
          tool_used: body.tool_used,
          tool_status: body.tool_status,
          duration_s: body.duration_s,
          evidence: extractEvidence(body.tool_data),
        }]
      })
      fetchSessions()
      fetchData()
      fetchLogs()
    } catch (e: any) {
      setMessages(m => {
        const next = m.filter(x => !x.pending)
        return [...next, { role: 'assistant', text: `Error: ${e.message}` }]
      })
    } finally {
      window.clearInterval(pollId)
      setSending(false)
    }
  }

  const generateReport = async () => {
    setGeneratingReport(true)
    await fetch(`/api/runs/${runId}/report`, { method: 'POST' })
    fetchReportStatus()
    setGeneratingReport(false)
  }

  const assessProgress = async () => {
    if (!runId) return
    setAssessing(true)
    try {
      const r = await fetch('/api/workplan/assess', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ run_id: runId }),
      })
      const body = await r.json()
      if (!r.ok) throw new Error(typeof body.detail === 'string' ? body.detail : 'Assess failed')
      await fetchProgress()
    } catch (e) {
      console.error(e)
    } finally {
      setAssessing(false)
    }
  }

  if (!data) return <div className="p-8 text-muted text-sm">Loading…</div>

  const stage = data.status?.stage || 'unknown'
  const isReady = stage === 'ready' || stage === 'done'
  const instances = data.instances?.instances || []
  const totals = data.instances?.totals || {}
  const byCat = totals.by_category || {}
  const chartData = Object.entries(byCat).map(([cat, cnt], i) => ({ cat, cnt, color: COLORS[i % COLORS.length] }))
  const seed = data.seed_query || data.query || data.query_result?.target_label

  return (
    <div className="p-6">
      <Link to="/" className="flex items-center gap-1 text-muted text-sm hover:text-slate-300 mb-4">
        <ArrowLeft size={14} /> Dashboard
      </Link>

      <div className="mb-6">
        <h1 className="text-lg font-semibold text-slate-100 font-mono">{runId}</h1>
        <p className="text-muted text-sm mt-0.5">{seed || 'Open Chat to analyze this scan'}</p>
        {data.query_result?.counting_mode && (
          <span className="inline-block mt-2 bg-accent/10 text-accent text-xs px-2 py-0.5 rounded-full border border-accent/20 mr-2">
            {data.query_result.target_label} · {data.query_result.counting_mode}
          </span>
        )}
        {!isReady && data.status?.message && (
          <div className="mt-2 text-xs text-yellow-400">{data.status.message} ({data.status.percent || 0}%)</div>
        )}
      </div>

      <div className="grid grid-cols-2 sm:grid-cols-3 gap-3 mb-6">
        <div className="bg-surface-1 border border-border rounded-xl p-3">
          <input
            type="date"
            className="w-full bg-transparent text-sm font-medium text-slate-100 focus:outline-none border-b border-transparent focus:border-accent"
            value={data.scan_date || data.status?.scan_date || ''}
            title="Scan date of this site walk"
            onChange={async e => {
              const next = e.target.value
              setData(prev => prev ? {
                ...prev,
                scan_date: next,
                status: { ...prev.status, scan_date: next },
              } : prev)
              try {
                const res = await fetch(`/api/runs/${runId}/scan-date`, {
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
                fetchData()
              }
            }}
          />
          <div className="text-muted text-xs mt-0.5">Scan date</div>
        </div>
        <div className="bg-surface-1 border border-border rounded-xl p-3">
          <div className="text-sm font-medium text-slate-100 truncate">
            {(reportStatus?.status === 'done' || reportStatus?.status === 'ok')
              ? 'Ready'
              : reportStatus?.status === 'running'
                ? 'Generating…'
                : 'Not generated'}
          </div>
          <div className="text-muted text-xs mt-0.5">Site report</div>
        </div>
        <Link
          to="/workplan"
          className="bg-surface-1 border border-border rounded-xl p-3 hover:border-accent/40 transition-colors"
        >
          <div className="text-sm font-medium text-accent truncate">Track progress</div>
          <div className="text-muted text-xs mt-0.5">Workplan</div>
        </Link>
      </div>

      <div className="border-b border-border mb-4 flex flex-wrap">
        <Tab active={tab === 'chat'} onClick={() => setTab('chat')}>Chat</Tab>
        <Tab active={tab === 'detection'} onClick={() => setTab('detection')}>Detection</Tab>
        <Tab active={tab === 'progress'} onClick={() => { setTab('progress'); fetchProgress() }}>Progress</Tab>
        <Tab active={tab === 'report'} onClick={() => setTab('report')}>Report</Tab>
        <Tab active={tab === 'logs'} onClick={() => { setTab('logs'); fetchLogs() }}>Logs</Tab>
      </div>

      {tab === 'chat' && (
        <div className="bg-surface-1 border border-border rounded-xl flex overflow-hidden" style={{ height: '60vh' }}>
          {/* Chat history sidebar */}
          <aside className="w-52 sm:w-60 shrink-0 border-r border-border bg-surface flex flex-col">
            <div className="p-2 border-b border-border">
              <button
                type="button"
                onClick={startNewChat}
                disabled={sending}
                className="w-full flex items-center justify-center gap-1.5 text-xs font-medium bg-accent/15 text-accent border border-accent/30 rounded-lg px-2 py-2 hover:bg-accent/25 disabled:opacity-40"
              >
                <MessageSquarePlus size={14} />
                New chat
              </button>
            </div>
            <div className="flex-1 overflow-y-auto p-1.5 space-y-0.5">
              {!sessions.length && (
                <p className="text-[11px] text-muted px-2 py-3 text-center leading-snug">
                  Past chats for this run will show up here.
                </p>
              )}
              {sessions.map(s => {
                const active = s.session_id === sessionId
                return (
                  <div
                    key={s.session_id}
                    role="button"
                    tabIndex={0}
                    onClick={() => { if (!active) loadSession(s.session_id) }}
                    onKeyDown={ev => {
                      if (ev.key === 'Enter' || ev.key === ' ') {
                        ev.preventDefault()
                        if (!active) loadSession(s.session_id)
                      }
                    }}
                    className={`group w-full text-left rounded-lg px-2 py-1.5 cursor-pointer transition-colors ${
                      active
                        ? 'bg-accent/20 text-slate-100'
                        : 'hover:bg-surface-2 text-slate-300'
                    } ${sending || loadingSession ? 'pointer-events-none opacity-60' : ''}`}
                  >
                    <div className="flex items-start gap-1">
                      <div className="min-w-0 flex-1">
                        <div className="text-xs truncate font-medium">
                          {s.title || 'Chat'}
                        </div>
                        <div className="text-[10px] text-muted mt-0.5">
                          {formatSessionTime(s.last_ts)}
                          {s.turns ? ` · ${s.turns} turn${s.turns === 1 ? '' : 's'}` : ''}
                        </div>
                      </div>
                      <button
                        type="button"
                        title="Delete chat"
                        onClick={ev => deleteSession(s.session_id, ev)}
                        className="opacity-0 group-hover:opacity-100 p-0.5 rounded text-muted hover:text-red-300 shrink-0"
                      >
                        <Trash2 size={12} />
                      </button>
                    </div>
                  </div>
                )
              })}
            </div>
          </aside>

          {/* Conversation */}
          <div className="flex-1 min-w-0 flex flex-col">
            <div className="flex-1 overflow-y-auto p-4 space-y-3">
              {(!chatRestored || loadingSession) && (
                <div className="text-muted text-sm py-8 text-center">
                  {loadingSession ? 'Loading chat…' : 'Restoring chat…'}
                </div>
              )}
              {chatRestored && !loadingSession && messages.length === 0 && (
                <div className="space-y-4 text-sm">
                  <div>
                    <h3 className="text-slate-100 font-medium mb-1">What can you ask?</h3>
                    <p className="text-muted text-xs leading-relaxed">
                      This chat understands questions about the current site scan.
                      Ask in plain English — it will find frames, count objects, or write a site report for you.
                    </p>
                  </div>

                  <div className="grid gap-3 sm:grid-cols-2">
                    {[
                      {
                        title: 'Find & locate',
                        desc: 'Is it on site, and where — with detection boxes on evidence frames',
                        example: 'Is there scaffolding on site?',
                      },
                      {
                        title: 'Show matching frames',
                        desc: 'Browse the most relevant 360° frames for a description',
                        example: 'Show me water trucks',
                      },
                      {
                        title: 'Count objects',
                        desc: 'How many of something are on site (cranes, trucks, etc.)',
                        example: 'How many mobile cranes are on site?',
                      },
                      {
                        title: 'Stock & materials',
                        desc: 'Bundles, cages, stacks (e.g. rebar) counted as stock units, not individual bars',
                        example: 'How many rebar bundles are there?',
                      },
                      {
                        title: 'Full site report',
                        desc: 'Walkthrough summary of activities, equipment, materials, and issues',
                        example: 'Generate a site report',
                      },
                    ].map(card => (
                      <button
                        key={card.title}
                        type="button"
                        disabled={!isReady}
                        onClick={() => setInput(card.example)}
                        className="text-left bg-surface border border-border rounded-xl p-3 hover:border-accent/50 transition-colors disabled:opacity-50"
                      >
                        <div className="text-accent font-medium text-sm mb-1">{card.title}</div>
                        <div className="text-muted text-xs leading-snug mb-2">{card.desc}</div>
                        <div className="text-[11px] text-slate-400 italic truncate">“{card.example}”</div>
                      </button>
                    ))}
                  </div>

                  <p className="text-muted text-xs">
                    Tip: use <span className="text-slate-300">New chat</span> for a fresh thread — past chats stay in the left list.
                  </p>
                </div>
              )}
              {chatRestored && !loadingSession && messages.map((m, i) => (
                <div key={i} className={`flex ${m.role === 'user' ? 'justify-end' : 'justify-start'}`}>
                  <div className={`max-w-[85%] rounded-xl px-3 py-2 text-sm whitespace-pre-wrap ${
                    m.role === 'user' ? 'bg-accent/20 text-slate-100' : 'bg-surface-2 text-slate-200'
                  }`}>
                    {m.pending ? (
                      <div className="space-y-2 rounded-lg border border-accent/40 bg-accent/10 p-2.5">
                        <div className="flex items-center gap-2.5 text-slate-100">
                          <RefreshCw size={18} className="animate-spin text-accent shrink-0" />
                          <span className="font-medium">{m.text}</span>
                        </div>
                        {!!m.progressSteps?.length && (
                          <ul className="text-[11px] text-muted space-y-1 border-t border-border/60 pt-2 pl-1">
                            {m.progressSteps.map((step, j) => (
                              <li key={j} className={j === m.progressSteps!.length - 1 ? 'text-accent' : ''}>
                                {j === m.progressSteps!.length - 1 ? '→ ' : '✓ '}{step}
                              </li>
                            ))}
                          </ul>
                        )}
                      </div>
                    ) : (
                      <>
                        {m.text}
                        {!!m.evidence?.length && (
                          <div className="mt-3 grid grid-cols-2 sm:grid-cols-3 gap-2">
                            {m.evidence.filter(e => e.overlay_url || e.frame_url || e.detected !== false).slice(0, 6).map(e => (
                              <a
                                key={e.frame}
                                href={e.overlay_url || e.frame_url || '#'}
                                target="_blank"
                                rel="noreferrer"
                                className="block rounded-lg overflow-hidden border border-border bg-surface"
                              >
                                <img
                                  src={e.overlay_url || e.frame_url || ''}
                                  alt={e.frame}
                                  className="w-full h-24 object-cover"
                                  onError={ev => {
                                    const img = ev.target as HTMLImageElement
                                    if (e.frame_url && img.src !== e.frame_url) img.src = e.frame_url
                                    else img.style.display = 'none'
                                  }}
                                />
                                <div className="px-1.5 py-1 text-[10px] text-muted truncate">
                                  {e.frame}
                                  {e.score != null ? ` · ${Number(e.score).toFixed(3)}` : ''}
                                  {e.n_detections ? ` · ${e.n_detections} det` : ''}
                                </div>
                              </a>
                            ))}
                          </div>
                        )}
                        {m.tool_used && (
                          <div className="mt-2 flex flex-wrap gap-2 text-[10px]">
                            <span className="bg-accent/20 text-accent px-1.5 py-0.5 rounded">{m.tool_used}</span>
                            {m.tool_status && (
                              <span className={`px-1.5 py-0.5 rounded ${
                                m.tool_status === 'error' || m.tool_status === 'refused'
                                  ? 'bg-red-500/20 text-red-300'
                                  : m.tool_status === 'degraded'
                                    ? 'bg-yellow-500/20 text-yellow-300'
                                    : 'bg-surface text-muted'
                              }`}>
                                {m.tool_status}
                              </span>
                            )}
                            {m.duration_s != null && (
                              <span className="text-muted">{formatDurationS(m.duration_s)}</span>
                            )}
                          </div>
                        )}
                      </>
                    )}
                  </div>
                </div>
              ))}
              <div ref={chatEnd} />
            </div>
            <div className="border-t border-border p-3 flex gap-2">
              <input
                className="flex-1 bg-surface border border-border rounded-lg px-3 py-2 text-sm text-slate-200 focus:outline-none focus:border-accent"
                placeholder={isReady ? 'Ask about this site…' : 'Waiting for frames to finish extracting…'}
                value={input}
                disabled={!isReady || sending || !chatRestored || loadingSession}
                onChange={e => setInput(e.target.value)}
                onKeyDown={e => { if (e.key === 'Enter') sendChat() }}
              />
              <button
                onClick={sendChat}
                disabled={!isReady || sending || !input.trim() || !chatRestored || loadingSession}
                className="bg-accent text-surface px-3 py-2 rounded-lg disabled:opacity-40"
                title={sending ? 'Processing in chat…' : 'Send'}
              >
                <Send size={16} />
              </button>
            </div>
          </div>
        </div>
      )}

      {tab === 'detection' && (
        <div>
          {!!(data.latest_evidence?.evidence?.length) && (
            <div className="mb-6">
              <h3 className="text-sm font-medium text-slate-200 mb-1">
                Latest detections
                {data.latest_evidence?.target_label ? ` — ${data.latest_evidence.target_label}` : ''}
              </h3>
              <p className="text-muted text-xs mb-3">
                {data.latest_evidence?.n_detections ?? 0} boxes in{' '}
                {data.latest_evidence?.n_frames_with_detections ?? 0} frames (from last detection query)
              </p>
              <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-3">
                {(data.latest_evidence?.evidence || []).map(e => (
                  <div key={e.frame} className="bg-surface-1 border border-border rounded-xl overflow-hidden">
                    <img
                      src={e.overlay_url || e.frame_url || ''}
                      alt={e.frame}
                      className="w-full object-cover max-h-56"
                      onError={ev => {
                        const img = ev.target as HTMLImageElement
                        if (e.frame_url && img.src !== e.frame_url) img.src = e.frame_url
                        else img.style.display = 'none'
                      }}
                    />
                    <div className="p-3">
                      <div className="text-accent font-medium text-sm">{e.frame}</div>
                      <div className="text-muted text-xs mt-0.5">
                        {e.n_detections ?? 0} detections
                        {e.score != null ? ` · score ${Number(e.score).toFixed(3)}` : ''}
                      </div>
                    </div>
                  </div>
                ))}
              </div>
            </div>
          )}

          {chartData.length > 0 && (
            <div className="bg-surface-1 border border-border rounded-xl p-4 mb-4">
              <h3 className="text-sm font-medium text-muted mb-3">Tracked instances by category</h3>
              <ResponsiveContainer width="100%" height={180}>
                <BarChart data={chartData}>
                  <XAxis dataKey="cat" tick={{ fill: '#94a3b8', fontSize: 11 }} />
                  <YAxis tick={{ fill: '#94a3b8', fontSize: 11 }} allowDecimals={false} />
                  <Tooltip contentStyle={{ background: '#1e293b', border: '1px solid #334155', borderRadius: 8 }} />
                  <Bar dataKey="cnt">
                    {chartData.map((entry, i) => <Cell key={i} fill={entry.color} />)}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          )}
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-3">
            {instances.length > 0 && (
              <h3 className="text-sm font-medium text-slate-200 mb-3 mt-2">Tracked instances</h3>
            )}
            {instances.map(inst => (
              <div key={inst.instance_id} className="bg-surface-1 border border-border rounded-xl overflow-hidden">
                {inst.best?.frame && (
                  <img
                    src={`/outputs/${runId}/overlays_instances/${inst.best.frame}?t=${data.latest_evidence?.updated_at ?? ''}`}
                    alt={inst.display_name}
                    className="w-full object-cover"
                    onError={e => { (e.target as HTMLImageElement).style.display = 'none' }}
                  />
                )}
                <div className="p-3">
                  <div className="text-accent font-medium text-sm">{inst.display_name}</div>
                  <div className="text-muted text-xs mt-0.5">
                    {inst.detection_count} detections
                    {inst.best?.confidence != null && ` · conf ${inst.best.confidence.toFixed(2)}`}
                  </div>
                </div>
              </div>
            ))}
            {instances.length === 0 && !(data.latest_evidence?.evidence?.length) && (
              <div className="col-span-3 text-muted text-sm py-8 text-center">
                No detections yet. Ask Chat: “Is there scaffolding?” or “Where is the crane?”
              </div>
            )}
          </div>
        </div>
      )}

      {tab === 'progress' && (
        <div className="bg-surface-1 border border-border rounded-xl p-4 space-y-4">
          <div className="flex flex-wrap gap-2">
            <a
              href={`/api/runs/${runId}/progress/pdf`}
              download
              className="flex items-center gap-1.5 text-sm border border-border px-3 py-1.5 rounded-lg text-slate-200 hover:border-accent"
            >
              <Download size={14} /> Progress PDF
            </a>
            <a
              href={`/api/runs/${runId}/report/pdf`}
              download
              className="flex items-center gap-1.5 text-sm border border-border px-3 py-1.5 rounded-lg text-slate-200 hover:border-accent"
            >
              <Download size={14} /> Site report PDF
            </a>
            <Link to="/workplan" className="text-xs text-accent self-center hover:underline ml-1">
              Open workplan timeline
            </Link>
          </div>
          <ProgressInsights
            progress={progress}
            runId={runId || ''}
            liveScanDate={data.scan_date || data.status?.scan_date}
            assessing={assessing}
            onAssess={assessProgress}
            showAssessControls
          />
        </div>
      )}

      {tab === 'report' && (
        <div>
          <div className="flex items-center gap-3 mb-4 flex-wrap">
            {(!reportStatus || reportStatus.status === 'not_generated') && (
              <button
                onClick={generateReport}
                disabled={generatingReport || !isReady}
                className="flex items-center gap-2 bg-accent-violet text-surface text-sm font-semibold px-4 py-2 rounded-lg disabled:opacity-40"
              >
                Generate Report
              </button>
            )}
            <span className="text-muted text-xs">Or ask Chat: “Generate a site report”</span>
            {reportStatus?.status === 'running' && (
              <span className="text-yellow-400 text-sm flex items-center gap-2">
                <RefreshCw size={14} className="animate-spin" /> {reportStatus.message}
              </span>
            )}
            {(reportStatus?.status === 'done' || reportStatus?.status === 'ok') && (
              <>
                <a href={`/api/runs/${runId}/report/html`} target="_blank" rel="noreferrer"
                  className="flex items-center gap-2 text-sm text-slate-200 border border-border px-3 py-1.5 rounded-lg">
                  <ExternalLink size={14} /> HTML
                </a>
                <a
                  href={`/api/runs/${runId}/report/pdf`}
                  download={`${runId}_site_report.pdf`}
                  className="flex items-center gap-2 text-sm text-slate-200 border border-border px-3 py-1.5 rounded-lg hover:border-accent"
                >
                  <Download size={14} /> Site PDF
                </a>
                <a
                  href={`/api/runs/${runId}/progress/pdf`}
                  download={`${runId}_progress_report.pdf`}
                  className="flex items-center gap-2 text-sm text-slate-200 border border-border px-3 py-1.5 rounded-lg hover:border-accent"
                >
                  <Download size={14} /> Progress PDF
                </a>
              </>
            )}
          </div>
          {(reportStatus?.status === 'done' || reportStatus?.status === 'ok') && (
            <div className="bg-surface-1 border border-border rounded-xl overflow-hidden" style={{ height: '70vh' }}>
              <iframe src={`/api/runs/${runId}/report/html`} className="w-full h-full border-0" title="Site Report" />
            </div>
          )}
        </div>
      )}

      {tab === 'logs' && (
        <div className="bg-surface-1 border border-border rounded-xl overflow-hidden">
          <div className="px-4 py-2 border-b border-border text-xs text-muted flex justify-between">
            <span>process.jsonl (latest {logs.length})</span>
            <button onClick={fetchLogs} className="text-accent hover:underline">Refresh</button>
          </div>
          <div className="max-h-[60vh] overflow-y-auto font-mono text-xs">
            {logs.length === 0 && <div className="p-4 text-muted">No log events yet.</div>}
            {logs.slice().reverse().map((ev, i) => (
              <div key={i} className="px-4 py-2 border-b border-border/50 grid grid-cols-12 gap-2">
                <span className="col-span-2 text-muted">{formatLogTime(ev)}</span>
                <span className="col-span-2 text-muted truncate">{ev.event}</span>
                <span className="col-span-3 text-accent truncate">{ev.name}</span>
                <span className={`col-span-1 ${ev.status === 'error' ? 'text-red-400' : ev.status === 'degraded' ? 'text-yellow-400' : 'text-green-400'}`}>
                  {ev.status}
                </span>
                <span className="col-span-2 text-muted">{formatDurationS(logEventSeconds(ev))}</span>
                <span className="col-span-2 text-muted truncate">{ev.meta ? JSON.stringify(ev.meta).slice(0, 40) : ''}</span>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  )
}
