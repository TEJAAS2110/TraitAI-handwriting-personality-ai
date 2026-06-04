import { useCallback } from 'react'
import { useDropzone } from 'react-dropzone'
import { motion } from 'framer-motion'

export default function UploadSection({ onFileSelect, onAnalyze, previewUrl, selectedFile, isDeceased, setIsDeceased }) {
  const onDrop = useCallback((acceptedFiles) => {
    if (acceptedFiles.length > 0) {
      onFileSelect(acceptedFiles[0])
    }
  }, [onFileSelect])

  const { getRootProps, getInputProps, isDragActive } = useDropzone({
    onDrop,
    accept: { 'image/*': ['.jpeg', '.jpg', '.png', '.webp'] },
    maxFiles: 1,
    maxSize: 10 * 1024 * 1024,
  })

  return (
    <motion.section
      id="upload"
      className="upload-section"
      initial={{ opacity: 0, y: 40 }}
      animate={{ opacity: 1, y: 0 }}
      exit={{ opacity: 0, y: -40 }}
      transition={{ duration: 0.5 }}
    >
      <div className="upload-container">
        <div
          {...getRootProps()}
          className={`upload-zone glass-card ${isDragActive ? 'active' : ''} ${previewUrl ? 'active' : ''}`}
        >
          <input {...getInputProps()} />

          {previewUrl ? (
            <div style={{ position: 'relative', zIndex: 1 }}>
              <div className="upload-preview">
                <img src={previewUrl} alt="Handwriting preview" />
              </div>
              <p className="upload-title" style={{ marginTop: '16px' }}>
                ✓ {selectedFile?.name}
              </p>
              <p className="upload-subtitle">Click or drag to replace</p>
            </div>
          ) : (
            <>
              <span className="upload-icon">✍️</span>
              <p className="upload-title">
                {isDragActive ? 'Drop your handwriting image here' : 'Upload Handwriting Sample'}
              </p>
              <p className="upload-subtitle">
                Drag and drop an image, or click to browse • JPG, PNG, WebP (max 10MB)
              </p>
            </>
          )}
        </div>

        {/* Deceased Person Toggle */}
        <motion.div
          className="glass-card"
          style={{
            marginTop: '20px',
            padding: '16px 24px',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'space-between',
            cursor: 'pointer',
          }}
          onClick={() => setIsDeceased(!isDeceased)}
          whileTap={{ scale: 0.98 }}
        >
          <div style={{ display: 'flex', alignItems: 'center', gap: '12px' }}>
            <span style={{ fontSize: '20px' }}>🕊️</span>
            <div>
              <div style={{ fontWeight: 600, fontSize: '0.95rem' }}>Posthumous Analysis</div>
              <div style={{ color: 'var(--text-secondary)', fontSize: '0.8rem' }}>
                Enable for deceased person&apos;s handwriting
              </div>
            </div>
          </div>
          <div
            style={{
              width: '48px',
              height: '26px',
              borderRadius: '13px',
              background: isDeceased ? 'var(--accent-primary)' : 'rgba(255,255,255,0.1)',
              position: 'relative',
              transition: 'background 0.3s',
            }}
          >
            <div
              style={{
                width: '20px',
                height: '20px',
                borderRadius: '50%',
                background: 'white',
                position: 'absolute',
                top: '3px',
                left: isDeceased ? '25px' : '3px',
                transition: 'left 0.3s',
              }}
            />
          </div>
        </motion.div>

        {/* Analyze Button */}
        {selectedFile && (
          <motion.div
            style={{ marginTop: '24px', textAlign: 'center' }}
            initial={{ opacity: 0, scale: 0.9 }}
            animate={{ opacity: 1, scale: 1 }}
            transition={{ duration: 0.3 }}
          >
            <button className="btn-primary" onClick={onAnalyze} style={{ fontSize: '1.1rem', padding: '16px 48px' }}>
              🧠 Analyze Personality
            </button>
          </motion.div>
        )}
      </div>
    </motion.section>
  )
}
