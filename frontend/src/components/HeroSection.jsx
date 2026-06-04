import { motion } from 'framer-motion'

export default function HeroSection() {
  return (
    <motion.section
      className="hero"
      initial={{ opacity: 0 }}
      animate={{ opacity: 1 }}
      exit={{ opacity: 0 }}
      transition={{ duration: 0.5 }}
    >
      <div className="hero-content">
        <motion.div
          className="hero-badge"
          initial={{ opacity: 0, y: 20 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ delay: 0.2 }}
        >
          <span>🔬</span>
          <span>AI-Powered Graphological Analysis</span>
        </motion.div>

        <motion.h1
          className="hero-title"
          initial={{ opacity: 0, y: 30 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ delay: 0.3, duration: 0.6 }}
        >
          Decode Personality Through{' '}
          <span className="hero-title-gradient">Handwriting</span>
        </motion.h1>

        <motion.p
          className="hero-subtitle"
          initial={{ opacity: 0, y: 20 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ delay: 0.5, duration: 0.6 }}
        >
          Upload a handwriting sample and our deep learning model will analyze
          it to reveal the Big Five (OCEAN) personality traits — including
          posthumous psychological profiling of deceased individuals.
        </motion.p>

        <motion.div
          initial={{ opacity: 0, y: 20 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ delay: 0.7 }}
          style={{ display: 'flex', gap: '16px', justifyContent: 'center', flexWrap: 'wrap' }}
        >
          <div className="glass-card" style={{ padding: '16px 24px', display: 'flex', alignItems: 'center', gap: '12px' }}>
            <span style={{ fontSize: '24px' }}>🎯</span>
            <div style={{ textAlign: 'left' }}>
              <div style={{ fontWeight: 600, fontSize: '0.95rem' }}>EfficientNet-B0</div>
              <div style={{ color: 'var(--text-secondary)', fontSize: '0.8rem' }}>Deep Learning Model</div>
            </div>
          </div>
          <div className="glass-card" style={{ padding: '16px 24px', display: 'flex', alignItems: 'center', gap: '12px' }}>
            <span style={{ fontSize: '24px' }}>📊</span>
            <div style={{ textAlign: 'left' }}>
              <div style={{ fontWeight: 600, fontSize: '0.95rem' }}>OCEAN Traits</div>
              <div style={{ color: 'var(--text-secondary)', fontSize: '0.8rem' }}>5 Personality Dimensions</div>
            </div>
          </div>
          <div className="glass-card" style={{ padding: '16px 24px', display: 'flex', alignItems: 'center', gap: '12px' }}>
            <span style={{ fontSize: '24px' }}>🧬</span>
            <div style={{ textAlign: 'left' }}>
              <div style={{ fontWeight: 600, fontSize: '0.95rem' }}>AI Profiling</div>
              <div style={{ color: 'var(--text-secondary)', fontSize: '0.8rem' }}>Deep Narrative Report</div>
            </div>
          </div>
        </motion.div>

        <motion.div
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          transition={{ delay: 1 }}
          style={{ marginTop: '48px' }}
        >
          <a href="#upload" style={{ textDecoration: 'none' }}>
            <button className="btn-primary" style={{ fontSize: '1.1rem', padding: '16px 40px' }}>
              🚀 Start Analysis
            </button>
          </a>
        </motion.div>
      </div>
    </motion.section>
  )
}
