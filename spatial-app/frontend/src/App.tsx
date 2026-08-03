import { Routes, Route, Link, useLocation } from 'react-router-dom'
import { ClipboardList, Home } from 'lucide-react'
import Dashboard from './pages/Dashboard'
import RunDetail from './pages/RunDetail'
import Workplan from './pages/Workplan'

function NavLink({ to, icon: Icon, label }: { to: string; icon: React.ElementType; label: string }) {
  const { pathname } = useLocation()
  const active = pathname === to || (to !== '/' && pathname.startsWith(to))
  return (
    <Link
      to={to}
      className={`flex items-center gap-2 px-3 py-2 rounded-lg text-sm font-medium transition-colors
        ${active ? 'bg-surface-1 text-accent' : 'text-muted hover:text-slate-200 hover:bg-surface-1'}`}
    >
      <Icon size={16} />
      {label}
    </Link>
  )
}

export default function App() {
  return (
    <div className="flex h-screen overflow-hidden">
      {/* Sidebar */}
      <aside className="w-52 flex-shrink-0 bg-[#0a0f1a] border-r border-border flex flex-col">
        <div className="px-4 py-5 border-b border-border">
          <div className="text-accent font-bold text-base tracking-tight">Spatial GPT</div>
          <div className="text-muted text-xs mt-0.5">Construction Intelligence</div>
        </div>
        <nav className="flex-1 px-3 py-4 space-y-1">
          <NavLink to="/" icon={Home} label="Dashboard" />
          <NavLink to="/workplan" icon={ClipboardList} label="Workplan" />
        </nav>
      </aside>

      {/* Main content */}
      <main className="flex-1 overflow-y-auto">
        <Routes>
          <Route path="/" element={<Dashboard />} />
          <Route path="/workplan" element={<Workplan />} />
          <Route path="/runs/:runId" element={<RunDetail />} />
        </Routes>
      </main>
    </div>
  )
}
