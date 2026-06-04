import { useState, useEffect } from 'react'
import { motion } from 'framer-motion'
import { Radar, RadarChart, PolarGrid, PolarAngleAxis, PolarRadiusAxis, ResponsiveContainer } from 'recharts'
import TraitCard from './TraitCard'
import NarrativeSection from './NarrativeSection'

const TRAIT_COLORS = {
  Openness: '#8b5cf6',
  Conscientiousness: '#06b6d4',
  Extraversion: '#f59e0b',
  Agreeableness: '#10b981',
  Neuroticism: '#ef4444',
}

export default function ResultsDashboard({ results, onReset }) {
  const [radarAnimated, setRadarAnimated] = useState(false)

  useEffect(() => {
    setTimeout(() => setRadarAnimated(true), 500)
  }, [])

  const radarData = results.traits.map(t => ({
    trait: t.name.charAt(0),
    fullName: t.name,
    score: radarAnimated ? t.percentage : 0,
    fullMark: 100,
  }))

  return (
    <motion.div
      className="results-page"
      initial={{ opacity: 0 }}
      animate={{ opacity: 1 }}
      exit={{ opacity: 0 }}
      transition={{ duration: 0.5 }}
    >
      {/* Header */}
      <motion.div
        className="results-header"
        initial={{ opacity: 0, y: 20 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ delay: 0.2 }}
      >
        <h1>Personality Analysis Complete</h1>
        <p style={{ color: 'var(--text-secondary)', marginTop: '8px' }}>
          Big Five (OCEAN) trait scores derived from handwriting analysis
        </p>
        <motion.div
          className="archetype-badge"
          initial={{ scale: 0 }}
          animate={{ scale: 1 }}
          transition={{ delay: 0.5, type: 'spring', stiffness: 200 }}
        >
          <span>✨</span>
          <span>{results.archetype}</span>
        </motion.div>
        <div style={{ marginTop: '12px', color: 'var(--text-muted)', fontSize: '0.85rem' }}>
          Confidence: {Math.round(results.confidence * 100)}%
        </div>
      </motion.div>

      {/* OCEAN Radar Chart */}
      <motion.div
        className="radar-section"
        initial={{ opacity: 0, scale: 0.8 }}
        animate={{ opacity: 1, scale: 1 }}
        transition={{ delay: 0.4, duration: 0.6 }}
      >
        <div className="radar-container glass-card" style={{ padding: '32px' }}>
          <h3 style={{ 
            fontFamily: 'var(--font-display)', 
            textAlign: 'center', 
            marginBottom: '16px',
            fontSize: '1.1rem',
            fontWeight: 600 
          }}>
            🕸️ OCEAN Profile Radar
          </h3>
          <ResponsiveContainer width="100%" height={350}>
            <RadarChart data={radarData} cx="50%" cy="50%" outerRadius="75%">
              <PolarGrid stroke="rgba(255,255,255,0.1)" />
              <PolarAngleAxis
                dataKey="trait"
                tick={{ fill: '#94a3b8', fontSize: 14, fontWeight: 600 }}
              />
              <PolarRadiusAxis
                angle={90}
                domain={[0, 100]}
                tick={{ fill: '#64748b', fontSize: 10 }}
                axisLine={false}
              />
              <Radar
                name="Personality"
                dataKey="score"
                stroke="#6366f1"
                fill="#6366f1"
                fillOpacity={0.2}
                strokeWidth={2}
                animationDuration={1500}
                animationEasing="ease-out"
              />
            </RadarChart>
          </ResponsiveContainer>
        </div>
      </motion.div>

      {/* Trait Cards Grid */}
      <div className="traits-grid">
        {results.traits.map((trait, index) => (
          <TraitCard
            key={trait.name}
            trait={trait}
            color={TRAIT_COLORS[trait.name]}
            delay={0.6 + index * 0.1}
          />
        ))}
      </div>

      {/* Psychological Narrative */}
      <NarrativeSection narrative={results.narrative} delay={1.2} />

      {/* Actions */}
      <motion.div
        style={{ textAlign: 'center', marginTop: '40px', display: 'flex', gap: '16px', justifyContent: 'center', flexWrap: 'wrap' }}
        initial={{ opacity: 0 }}
        animate={{ opacity: 1 }}
        transition={{ delay: 2 }}
      >
        <button className="btn-primary" onClick={onReset}>
          ↻ Analyze Another Sample
        </button>
        <button className="btn-secondary" onClick={() => window.print()}>
          🖨️ Print Report
        </button>
      </motion.div>
    </motion.div>
  )
}
