import { useState, useEffect, useRef } from 'react'
import { motion } from 'framer-motion'

function AnimatedCounter({ target, duration = 1500, delay = 0 }) {
  const [count, setCount] = useState(0)
  
  useEffect(() => {
    const timeout = setTimeout(() => {
      let start = 0
      const step = target / (duration / 16)
      const interval = setInterval(() => {
        start += step
        if (start >= target) {
          setCount(target)
          clearInterval(interval)
        } else {
          setCount(Math.round(start))
        }
      }, 16)
      return () => clearInterval(interval)
    }, delay)
    return () => clearTimeout(timeout)
  }, [target, duration, delay])

  return <span>{count}%</span>
}

export default function TraitCard({ trait, color, delay }) {
  const [barWidth, setBarWidth] = useState(0)

  useEffect(() => {
    const timeout = setTimeout(() => setBarWidth(trait.percentage), delay * 1000 + 300)
    return () => clearTimeout(timeout)
  }, [trait.percentage, delay])

  return (
    <motion.div
      className="trait-card glass-card"
      data-trait={trait.name.toLowerCase()}
      initial={{ opacity: 0, y: 30 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ delay, duration: 0.5 }}
    >
      <div className="trait-header">
        <span className="trait-name">{trait.name}</span>
        <span className={`trait-level-badge ${trait.level.toLowerCase()}`}>
          {trait.level}
        </span>
      </div>

      <div className="trait-score-row">
        <span className="trait-percentage" style={{ color }}>
          <AnimatedCounter target={trait.percentage} delay={delay * 1000 + 200} />
        </span>
        <div className="trait-bar-container">
          <div
            className="trait-bar"
            style={{ width: `${barWidth}%` }}
          />
        </div>
      </div>

      <p className="trait-description">{trait.description}</p>
    </motion.div>
  )
}
