import { motion } from 'framer-motion'

export default function Navbar({ onReset, currentView }) {
  return (
    <motion.nav
      className="navbar"
      initial={{ y: -80 }}
      animate={{ y: 0 }}
      transition={{ duration: 0.6, ease: 'easeOut' }}
    >
      <div className="navbar-content">
        <div className="navbar-logo" onClick={onReset} style={{ cursor: 'pointer' }}>
          <div className="navbar-logo-icon">🧠</div>
          <span className="navbar-logo-text">TraitAI</span>
        </div>
        <div className="navbar-links">
          <span className="navbar-link" onClick={onReset}>Home</span>
          <a className="navbar-link" href="#how-it-works">How it Works</a>
          <a className="navbar-link" href="#about">About</a>
          {currentView === 'results' && (
            <button className="btn-secondary" onClick={onReset}>
              ↻ New Analysis
            </button>
          )}
        </div>
      </div>
    </motion.nav>
  )
}
