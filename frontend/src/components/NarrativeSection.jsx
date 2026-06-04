import { useState, useEffect } from 'react'
import { motion } from 'framer-motion'

export default function NarrativeSection({ narrative, delay = 1.2 }) {
  const [displayedText, setDisplayedText] = useState('')
  const [isTyping, setIsTyping] = useState(false)
  const [started, setStarted] = useState(false)

  useEffect(() => {
    const timeout = setTimeout(() => {
      setStarted(true)
      setIsTyping(true)
    }, delay * 1000)
    return () => clearTimeout(timeout)
  }, [delay])

  useEffect(() => {
    if (!started || !narrative) return

    let index = 0
    const speed = 15 // ms per character

    const interval = setInterval(() => {
      if (index < narrative.length) {
        setDisplayedText(narrative.substring(0, index + 1))
        index++
      } else {
        setIsTyping(false)
        clearInterval(interval)
      }
    }, speed)

    return () => clearInterval(interval)
  }, [started, narrative])

  return (
    <motion.div
      className="narrative-section"
      initial={{ opacity: 0, y: 20 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ delay: delay + 0.2 }}
    >
      <div className="narrative-card glass-card">
        <h3 className="narrative-title">
          <span>📋</span>
          Psychological Profile Narrative
        </h3>
        <div className="narrative-text">
          {displayedText}
          {isTyping && <span className="cursor" />}
        </div>
      </div>
    </motion.div>
  )
}
