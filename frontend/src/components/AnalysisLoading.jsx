import { useState, useEffect } from 'react'
import { motion } from 'framer-motion'

const STEPS = [
  { label: 'Preprocessing image...', icon: '🖼️', duration: 1500 },
  { label: 'Extracting handwriting features...', icon: '🔍', duration: 2000 },
  { label: 'Running EfficientNet-B0 inference...', icon: '🧠', duration: 2500 },
  { label: 'Computing OCEAN trait scores...', icon: '📊', duration: 1500 },
  { label: 'Generating psychological profile...', icon: '📝', duration: 2000 },
]

export default function AnalysisLoading() {
  const [currentStep, setCurrentStep] = useState(0)
  const [progress, setProgress] = useState(0)

  useEffect(() => {
    let elapsed = 0
    const totalDuration = STEPS.reduce((sum, s) => sum + s.duration, 0)

    const interval = setInterval(() => {
      elapsed += 100
      setProgress(Math.min((elapsed / totalDuration) * 100, 98))

      let accumulated = 0
      for (let i = 0; i < STEPS.length; i++) {
        accumulated += STEPS[i].duration
        if (elapsed < accumulated) {
          setCurrentStep(i)
          break
        }
        if (i === STEPS.length - 1) setCurrentStep(STEPS.length)
      }
    }, 100)

    return () => clearInterval(interval)
  }, [])

  return (
    <motion.div
      className="analysis-loading"
      initial={{ opacity: 0 }}
      animate={{ opacity: 1 }}
      exit={{ opacity: 0 }}
      transition={{ duration: 0.4 }}
    >
      <motion.div
        className="loading-brain"
        animate={{ 
          rotateY: [0, 360],
          scale: [1, 1.1, 1],
        }}
        transition={{ 
          rotateY: { duration: 3, repeat: Infinity, ease: 'linear' },
          scale: { duration: 2, repeat: Infinity, ease: 'easeInOut' },
        }}
      >
        🧠
      </motion.div>

      <motion.h2
        className="loading-title"
        initial={{ opacity: 0, y: 10 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ delay: 0.2 }}
      >
        Analyzing Handwriting...
      </motion.h2>

      <p style={{ color: 'var(--text-secondary)', marginBottom: '8px' }}>
        Our AI is decoding personality traits from your handwriting
      </p>

      <div className="loading-steps">
        {STEPS.map((step, i) => (
          <motion.div
            key={i}
            className={`loading-step ${i === currentStep ? 'active' : ''} ${i < currentStep ? 'done' : ''}`}
            initial={{ opacity: 0, x: -20 }}
            animate={{ opacity: 1, x: 0 }}
            transition={{ delay: 0.3 + i * 0.15 }}
          >
            <div className="step-dot" />
            <span>{step.icon}</span>
            <span>{step.label}</span>
            {i < currentStep && <span style={{ color: 'var(--accent-emerald)' }}>✓</span>}
          </motion.div>
        ))}
      </div>

      <div className="loading-progress">
        <motion.div
          className="loading-progress-bar"
          style={{ width: `${progress}%` }}
        />
      </div>
      
      <p style={{ color: 'var(--text-muted)', fontSize: '0.85rem', marginTop: '12px' }}>
        {Math.round(progress)}% complete
      </p>
    </motion.div>
  )
}
