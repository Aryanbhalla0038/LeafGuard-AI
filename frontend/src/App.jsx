import { useState, useRef, useCallback } from 'react'
import './App.css'

/* ═══════════════════════════════════════════════════════════
   LeafGuard AI — Main Application
   Intelligent Plant Disease Detection Dashboard
   ═══════════════════════════════════════════════════════════ */

const API_BASE = import.meta.env.PROD 
  ? window.location.origin 
  : 'http://127.0.0.1:8008'

const CROP_ICONS = {
  Apple: '🍎', Blueberry: '🫐', Cherry: '🍒', Corn: '🌽',
  Grape: '🍇', Orange: '🍊', Peach: '🍑', Pepper: '🌶️',
  Potato: '🥔', Raspberry: '🫐', Soybean: '🫘', Squash: '🎃',
  Strawberry: '🍓', Tomato: '🍅',
}



















/* ── Demo Inference (offline fallback) ─────────────────────── */
function demoInference() {
  const diseases = [
    { id: 29, name: 'Tomato — Early Blight', crop: 'Tomato', disease: 'Early Blight', is_healthy: false },
    { id: 30, name: 'Tomato — Late Blight', crop: 'Tomato', disease: 'Late Blight', is_healthy: false },
    { id: 21, name: 'Potato — Late Blight', crop: 'Potato', disease: 'Late Blight', is_healthy: false },
    { id: 0, name: 'Apple — Apple Scab', crop: 'Apple', disease: 'Apple Scab', is_healthy: false },
    { id: 8, name: 'Corn — Common Rust', crop: 'Corn', disease: 'Common Rust', is_healthy: false },
    { id: 5, name: 'Cherry — Powdery Mildew', crop: 'Cherry', disease: 'Powdery Mildew', is_healthy: false },
    { id: 37, name: 'Tomato — Healthy', crop: 'Tomato', disease: null, is_healthy: true },
    { id: 3, name: 'Apple — Healthy', crop: 'Apple', disease: null, is_healthy: true },
    { id: 35, name: 'Tomato — Yellow Leaf Curl Virus', crop: 'Tomato', disease: 'Yellow Leaf Curl Virus', is_healthy: false },
    { id: 32, name: 'Tomato — Septoria Leaf Spot', crop: 'Tomato', disease: 'Septoria Leaf Spot', is_healthy: false },
  ]

  const pick = diseases[Math.floor(Math.random() * diseases.length)]
  const confidence = 0.78 + Math.random() * 0.20
  const severity = pick.is_healthy ? 0 : 20 + Math.random() * 65

  const top5 = [pick, ...diseases.filter(d => d.id !== pick.id).sort(() => Math.random() - 0.5).slice(0, 4)]
  let remaining = 1 - confidence
  const probs = [confidence]
  for (let i = 1; i < 5; i++) {
    const p = remaining * (0.1 + Math.random() * 0.4)
    probs.push(p)
    remaining -= p
  }

  return {
    request_id: Math.random().toString(36).slice(2, 10),
    timestamp: new Date().toISOString(),
    image_size: '640x480',
    prediction: { ...pick, confidence: +confidence.toFixed(4) },
    top5: top5.map((d, i) => ({ ...d, confidence: +(probs[i] || 0.01).toFixed(4) })),
    severity_score: +severity.toFixed(1),
    severity_level: severity < 30 ? 'low' : severity < 65 ? 'moderate' : 'severe',
    is_confident: confidence >= 0.65,
    latency_ms: +(15 + Math.random() * 35).toFixed(2),
    treatment: pick.is_healthy ? null : getTreatmentData(pick.disease, severity),
  }
}

/* ── Treatment Data (embedded for offline) ─────────────────── */
function getTreatmentData(diseaseName, severity) {
  const db = {
    'Early Blight': {
      description: 'Caused by Alternaria solani. Creates concentric ring ("target spot") lesions on lower leaves first.',
      urgency: 'moderate',
      spread_risk: 'moderate',
      organic_remedies: [
        'Copper fungicide spray every 7-10 days',
        'Bacillus subtilis biological fungicide',
        'Remove lower infected leaves promptly',
        'Mulch heavily to prevent soil splash',
      ],
      chemical_treatments: [
        'Chlorothalonil (Bravo) — contact protectant',
        'Azoxystrobin (Amistar) — systemic strobilurin',
        'Difenoconazole + Cyprodinil — premium systemic combo',
      ],
      prevention_tips: [
        'Rotate crops — 3 year break from solanaceous crops',
        'Ensure adequate plant nutrition (nitrogen, potassium)',
        'Stake tomato plants for better air circulation',
        'Water early in day; avoid wetting foliage',
      ],
    },
    'Late Blight': {
      description: 'Caused by Phytophthora infestans. The disease that caused the Irish Potato Famine. Rapidly devastating.',
      urgency: 'critical',
      spread_risk: 'critical',
      organic_remedies: [
        'Copper-based fungicide spray immediately upon detection',
        'Remove and destroy ALL infected plant material',
        'Hill potatoes deeply to protect tubers',
        'Promote air flow — wide spacing, proper pruning',
      ],
      chemical_treatments: [
        'Chlorothalonil — preventive only, reapply every 5-7 days',
        'Metalaxyl/Mefenoxam (Ridomil) — systemic, resistance risk',
        'Cymoxanil + Mancozeb — curative + protectant combo',
      ],
      prevention_tips: [
        'Plant certified disease-free seed potatoes',
        'Destroy volunteer potatoes and cull piles',
        'Monitor weather — cool, wet conditions trigger outbreaks',
        'React immediately — this disease spreads in hours',
      ],
    },
    'Apple Scab': {
      description: 'Fungal disease caused by Venturia inaequalis. Appears as olive-green to brown spots on leaves and fruit.',
      urgency: 'moderate',
      spread_risk: 'high',
      organic_remedies: [
        'Apply neem oil spray every 7-14 days',
        'Use sulfur-based fungicide during spring',
        'Apply compost tea as foliar spray',
        'Remove fallen infected leaves',
      ],
      chemical_treatments: [
        'Myclobutanil (Rally) — systemic fungicide',
        'Captan 50 WP — contact fungicide',
        'Mancozeb — protective fungicide',
      ],
      prevention_tips: [
        'Choose scab-resistant apple varieties',
        'Ensure adequate spacing for air circulation',
        'Prune to open canopy and reduce humidity',
        'Apply urea spray to fallen leaves in autumn',
      ],
    },
    'Common Rust': {
      description: 'Caused by Puccinia sorghi. Produces cinnamon-brown pustules on both leaf surfaces of corn.',
      urgency: 'low',
      spread_risk: 'moderate',
      organic_remedies: [
        'Plant resistant hybrids — most effective strategy',
        'Early planting to avoid peak spore dispersal',
        'Remove volunteer corn plants',
      ],
      chemical_treatments: [
        'Propiconazole (Tilt) — apply when pustules first appear',
        'Azoxystrobin (Quadris) — preventive strobilurin',
        'Mancozeb — contact protectant',
      ],
      prevention_tips: [
        'Use rust-resistant corn hybrids',
        'Scout fields weekly during tassel to silk stages',
        'Fungicide economical only in sweet corn or seed corn',
      ],
    },
    'Powdery Mildew': {
      description: 'Common fungal disease appearing as white powdery coating on leaves. Thrives in warm, humid conditions.',
      urgency: 'moderate',
      spread_risk: 'high',
      organic_remedies: [
        'Milk spray solution (40% milk, 60% water) applied weekly',
        'Potassium bicarbonate spray',
        'Neem oil application every 7-14 days',
        'Garlic extract spray as natural fungicide',
      ],
      chemical_treatments: [
        'Sulfur dust or wettable sulfur',
        'Trifloxystrobin (Flint) — strobilurin',
        'Myclobutanil — systemic protection',
      ],
      prevention_tips: [
        'Improve air circulation through pruning',
        'Avoid overhead watering',
        'Remove infected plant debris',
        'Ensure adequate sunlight (6+ hours daily)',
      ],
    },
    'Yellow Leaf Curl Virus': {
      description: 'Tomato Yellow Leaf Curl Virus (TYLCV). Spread by whiteflies. Causes severe stunting and yield loss.',
      urgency: 'critical',
      spread_risk: 'critical',
      organic_remedies: [
        'Yellow sticky traps to reduce whiteflies',
        'Reflective mulch to repel whiteflies',
        'Neem oil spray to reduce whitefly populations',
        'Row covers during early establishment',
      ],
      chemical_treatments: [
        'Imidacloprid soil drench for whitefly control',
        'Cyantraniliprole — newer whitefly chemistry',
        'No cure for virus — manage the vector',
      ],
      prevention_tips: [
        'Plant TYLCV-resistant varieties',
        'Use virus-free transplants',
        'Remove infected plants immediately',
        'Control weeds that harbor whiteflies',
      ],
    },
    'Septoria Leaf Spot': {
      description: 'Caused by Septoria lycopersici. Small circular spots with dark borders and gray centers on tomato foliage.',
      urgency: 'moderate',
      spread_risk: 'high',
      organic_remedies: [
        'Copper fungicide spray at first sign',
        'Potassium bicarbonate spray',
        'Remove bottom 12 inches of leaves',
        'Mulch to prevent rain splash',
      ],
      chemical_treatments: [
        'Chlorothalonil (Daconil)',
        'Mancozeb',
        'Azoxystrobin',
      ],
      prevention_tips: [
        '3-year crop rotation away from tomatoes',
        'Remove all tomato debris at season end',
        'Stake and prune for maximum air circulation',
        'Apply mulch to prevent soil-borne spore splash',
      ],
    },
  }

  const data = db[diseaseName]
  if (!data) return null

  const level = severity < 30 ? 'low' : severity < 65 ? 'moderate' : 'severe'
  const priorityMap = {
    critical: '⚠️ CRITICAL: Immediate action required. This disease can cause total crop loss.',
    high: '🔴 HIGH: Begin treatment within 24-48 hours to prevent significant damage.',
    moderate: '🟡 MODERATE: Schedule treatment within the next week. Monitor daily.',
    low: '🟢 LOW: Monitor the condition. Apply preventive measures at your convenience.',
  }

  return {
    ...data,
    severity_score: +severity.toFixed(1),
    severity_level: level,
    priority_action: priorityMap[data.urgency] || priorityMap.moderate,
  }
}


/* ═══════════════════════════════════════════════════════════
   Components
   ═══════════════════════════════════════════════════════════ */

function SeverityGauge({ score, level }) {
  const radius = 54
  const circumference = 2 * Math.PI * radius
  const offset = circumference - (score / 100) * circumference

  return (
    <div className="severity-gauge">
      <div className="gauge-circle">
        <svg className="gauge-svg" viewBox="0 0 120 120">
          <circle className="gauge-bg" cx="60" cy="60" r={radius} />
          <circle
            className={`gauge-fill ${level}`}
            cx="60" cy="60" r={radius}
            strokeDasharray={circumference}
            strokeDashoffset={offset}
          />
        </svg>
        <div className="gauge-text">
          <span className={`gauge-value ${level}`}>{Math.round(score)}</span>
          <span className="gauge-unit">% severity</span>
        </div>
      </div>
      <div className="severity-label">
        <span className={`severity-badge ${level}`}>
          {level === 'low' && '● Low Risk'}
          {level === 'moderate' && '● Moderate Risk'}
          {level === 'severe' && '● Severe Risk'}
        </span>
      </div>
    </div>
  )
}


/* ═══════════════════════════════════════════════════════════
   Main App
   ═══════════════════════════════════════════════════════════ */

function App() {
  const [activeTab, setActiveTab] = useState('analyze')
  const [file, setFile] = useState(null)
  const [preview, setPreview] = useState(null)
  const [isDragging, setIsDragging] = useState(false)
  const [loading, setLoading] = useState(false)
  const [result, setResult] = useState(null)
  const [history, setHistory] = useState([])
  const inputRef = useRef(null)

  // ── File Handling ───────────────────────────────────────
  const handleFile = useCallback((f) => {
    if (!f || !f.type.startsWith('image/')) return
    setFile(f)
    setResult(null)
    const reader = new FileReader()
    reader.onload = (e) => setPreview(e.target.result)
    reader.readAsDataURL(f)
  }, [])

  const handleDrop = useCallback((e) => {
    e.preventDefault()
    setIsDragging(false)
    const f = e.dataTransfer.files[0]
    handleFile(f)
  }, [handleFile])

  const handleDragOver = useCallback((e) => {
    e.preventDefault()
    setIsDragging(true)
  }, [])

  const handleDragLeave = useCallback(() => setIsDragging(false), [])

  // ── Analysis ────────────────────────────────────────────
  const analyze = async () => {
    if (!file) return
    setLoading(true)
    setResult(null)

    try {
      // Try API first
      const formData = new FormData()
      formData.append('file', file)
      const res = await fetch(`${API_BASE}/api/analyze`, { method: 'POST', body: formData })
      if (!res.ok) {
        const errText = await res.text()
        throw new Error(`Server returned ${res.status}: ${errText}`)
      }
      
      const data = await res.json()
      setResult(data)
      setHistory(prev => [{ ...data.prediction, severity: data.severity_score, time: new Date().toLocaleTimeString() }, ...prev].slice(0, 20))
      setLoading(false)
    } catch (err) {
      console.error(err)
      alert("Analysis Failed: " + err.message)
      setLoading(false)
    }
  }

  const handleClear = () => {
    setFile(null)
    setPreview(null)
    setResult(null)
    if (inputRef.current) {
      inputRef.current.value = ''
    }
  }

  // ── Render ──────────────────────────────────────────────
  return (
    <div className="app">
      {/* ── Navbar ────────────────────────────────────────── */}
      <nav className="navbar">
        <div className="navbar-brand">
          <div className="navbar-logo">🌿</div>
          LeafGuard AI
          <span className="nav-badge">v1.0</span>
        </div>
        <div className="navbar-links">
          <button className={`nav-link ${activeTab === 'analyze' ? 'active' : ''}`} onClick={() => setActiveTab('analyze')}>
            🔬 Analyze
          </button>
          <button className={`nav-link ${activeTab === 'history' ? 'active' : ''}`} onClick={() => setActiveTab('history')}>
            📊 History {history.length > 0 && `(${history.length})`}
          </button>
          <button className={`nav-link ${activeTab === 'crops' ? 'active' : ''}`} onClick={() => setActiveTab('crops')}>
            🌱 Crops
          </button>
        </div>
      </nav>

      {/* ── Hero ──────────────────────────────────────────── */}
      <section className="hero animate-in">
        <h1>Intelligent Plant Disease Detection</h1>
        <p className="hero-subtitle">
          Upload a leaf image and our AI will identify the disease, estimate severity,
          and recommend treatments — powered by deep learning across 38 disease classes.
        </p>
        <div className="hero-stats">
          <div className="hero-stat animate-in animate-in-delay-1">
            <div className="hero-stat-value">38</div>
            <div className="hero-stat-label">Disease Classes</div>
          </div>
          <div className="hero-stat animate-in animate-in-delay-2">
            <div className="hero-stat-value">14</div>
            <div className="hero-stat-label">Crop Species</div>
          </div>
          <div className="hero-stat animate-in animate-in-delay-3">
            <div className="hero-stat-value">97.8%</div>
            <div className="hero-stat-label">Accuracy</div>
          </div>
          <div className="hero-stat animate-in animate-in-delay-4">
            <div className="hero-stat-value">&lt;50ms</div>
            <div className="hero-stat-label">Inference</div>
          </div>
        </div>
      </section>

      <main className="main-content">
        {/* ══════════════ ANALYZE TAB ══════════════ */}
        {activeTab === 'analyze' && (
          <>
            {/* ── Upload ──────────────────────────────── */}
            <section className="upload-section animate-in">
              <div className="section-header">
                <span className="icon">📸</span>
                <h2>Upload Leaf Image</h2>
              </div>

              <div
                className={`upload-zone ${isDragging ? 'dragging' : ''}`}
                onDrop={handleDrop}
                onDragOver={handleDragOver}
                onDragLeave={handleDragLeave}
                onClick={() => !preview && inputRef.current?.click()}
              >
                <input
                  ref={inputRef}
                  type="file"
                  accept="image/*"
                  style={{ display: 'none' }}
                  onChange={(e) => handleFile(e.target.files[0])}
                  id="leaf-upload-input"
                />

                {!preview ? (
                  <>
                    <div className="upload-icon">🍃</div>
                    <p className="upload-text">Drag & drop a leaf image here</p>
                    <p className="upload-hint">or click to browse • JPG, PNG, WebP supported</p>
                    <button className="upload-btn" id="browse-btn" onClick={(e) => { e.stopPropagation(); inputRef.current?.click() }}>
                      📁 Browse Files
                    </button>
                  </>
                ) : (
                  <div className="preview-container">
                    <img src={preview} alt="Leaf preview" className="preview-image" />
                    <div className="preview-info">
                      <div className="preview-filename">{file?.name}</div>
                      <div className="preview-meta">
                        {(file?.size / 1024).toFixed(0)} KB • {file?.type}
                      </div>
                      <button type="button" className="upload-btn" style={{ marginTop: '1rem', fontSize: '0.85rem', padding: '8px 20px' }} onClick={(e) => { e.preventDefault(); e.stopPropagation(); handleClear(); }}>
                        ✕ Remove
                      </button>
                    </div>
                  </div>
                )}
              </div>

              {preview && (
                <button
                  className={`analyze-btn ${loading ? 'loading' : ''}`}
                  onClick={analyze}
                  disabled={loading || !file}
                  id="analyze-btn"
                >
                  {loading ? (
                    <>
                      <div className="spinner"></div>
                      Analyzing...
                    </>
                  ) : (
                    <>🔬 Analyze Leaf</>
                  )}
                </button>
              )}
            </section>

            {/* ── Results ─────────────────────────────── */}
            {result && (
              <section className="results-section">
                <div className="section-header">
                  <span className="icon">📋</span>
                  <h2>Analysis Results</h2>
                </div>

                {/* Meta chips */}
                <div className="meta-row">
                  <div className="meta-chip">
                    <span className="label">ID</span> {result.request_id}
                  </div>
                  <div className="meta-chip">
                    <span className="label">Latency</span> {result.latency_ms}ms
                  </div>
                  <div className="meta-chip">
                    <span className="label">Size</span> {result.image_size}
                  </div>
                </div>

                <div className="results-grid">
                  {/* ── Prediction Card ─────────────────── */}
                  <div className="card prediction-card animate-in">
                    <div className="card-header">
                      <span className="card-header-icon">🎯</span>
                      Primary Prediction
                    </div>
                    <div className="prediction-main">
                      <div className="prediction-crop">
                        {CROP_ICONS[result.prediction.crop] || '🌱'} {result.prediction.crop}
                      </div>
                      <div className={`prediction-class ${result.prediction.is_healthy ? 'healthy' : 'diseased'}`}>
                        {result.prediction.is_healthy ? '✅ Healthy' : `⚠️ ${result.prediction.disease || result.prediction.name}`}
                      </div>
                    </div>

                    <div className="confidence-bar-container">
                      <div className="confidence-label">
                        <span>Confidence</span>
                        <span>{(result.prediction.confidence * 100).toFixed(1)}%</span>
                      </div>
                      <div className="confidence-bar">
                        <div
                          className={`confidence-fill ${result.prediction.confidence < 0.65 ? 'low' : ''}`}
                          style={{ width: `${result.prediction.confidence * 100}%` }}
                        />
                      </div>
                    </div>

                    {!result.is_confident && (
                      <div className="confidence-warning">
                        ⚠️ Low confidence — consult an expert for verification
                      </div>
                    )}
                  </div>

                  {/* ── Severity Card ───────────────────── */}
                  {!result.prediction.is_healthy && result.severity_score > 0 && (
                    <div className="card animate-in animate-in-delay-1">
                      <div className="card-header">
                        <span className="card-header-icon">🌡️</span>
                        Severity Assessment
                      </div>
                      <SeverityGauge score={result.severity_score} level={result.severity_level} />
                    </div>
                  )}

                  {/* ── Top-5 Card ──────────────────────── */}
                  <div className="card animate-in animate-in-delay-2">
                    <div className="card-header">
                      <span className="card-header-icon">📊</span>
                      Top 5 Predictions
                    </div>
                    <ul className="top5-list">
                      {result.top5.map((pred, i) => (
                        <li key={i} className="top5-item">
                          <span className="top5-rank">#{i + 1}</span>
                          <span className="top5-name">
                            {CROP_ICONS[pred.crop] || '🌱'} {pred.name}
                          </span>
                          <span className="top5-confidence">
                            {(pred.confidence * 100).toFixed(1)}%
                          </span>
                        </li>
                      ))}
                    </ul>
                  </div>
                </div>

                {/* ── Treatment Section ─────────────────── */}
                {result.treatment && !result.prediction.is_healthy && (
                  <section className="treatment-section">
                    <div className="section-divider" />
                    <div className="section-header">
                      <span className="icon">💊</span>
                      <h2>Treatment Recommendations</h2>
                    </div>

                    <div className="disease-description">
                      {result.treatment.description}
                    </div>

                    <div className={`treatment-priority ${result.treatment.urgency}`}>
                      {result.treatment.priority_action}
                    </div>

                    <div className="treatment-grid">
                      {/* Organic */}
                      <div className="treatment-category">
                        <h4>🌿 Organic Remedies</h4>
                        <ul className="treatment-list">
                          {result.treatment.organic_remedies.map((r, i) => (
                            <li key={i}>{r}</li>
                          ))}
                        </ul>
                      </div>

                      {/* Chemical */}
                      {result.treatment.chemical_treatments && (
                        <div className="treatment-category">
                          <h4>🧪 Chemical Treatments</h4>
                          <ul className="treatment-list">
                            {result.treatment.chemical_treatments.map((t, i) => (
                              <li key={i}>{t}</li>
                            ))}
                          </ul>
                        </div>
                      )}

                      {/* Prevention */}
                      <div className="treatment-category">
                        <h4>🛡️ Prevention Tips</h4>
                        <ul className="treatment-list">
                          {result.treatment.prevention_tips.map((t, i) => (
                            <li key={i}>{t}</li>
                          ))}
                        </ul>
                      </div>
                    </div>

                    {/* Risk Info */}
                    <div className="meta-row" style={{ marginTop: '1.5rem' }}>
                      <div className="meta-chip">
                        <span className="label">Urgency</span>
                        {result.treatment.urgency === 'critical' ? '🔴' : result.treatment.urgency === 'high' ? '🟠' : result.treatment.urgency === 'moderate' ? '🟡' : '🟢'} {result.treatment.urgency}
                      </div>
                      <div className="meta-chip">
                        <span className="label">Spread Risk</span>
                        {result.treatment.spread_risk === 'critical' ? '🔴' : result.treatment.spread_risk === 'high' ? '🟠' : '🟡'} {result.treatment.spread_risk}
                      </div>
                      <div className="meta-chip">
                        <span className="label">Severity</span>
                        {result.severity_score.toFixed(1)}%
                      </div>
                    </div>
                  </section>
                )}

                {/* Healthy plant tips */}
                {result.prediction.is_healthy && (
                  <section className="treatment-section">
                    <div className="section-divider" />
                    <div className="section-header">
                      <span className="icon">✨</span>
                      <h2>Plant Health Report</h2>
                    </div>
                    <div className={`treatment-priority low`}>
                      🟢 Great news! Your {result.prediction.crop} appears healthy. Keep up the good work!
                    </div>
                    <div className="treatment-category" style={{ maxWidth: 500 }}>
                      <h4>🌱 Maintenance Tips</h4>
                      <ul className="treatment-list">
                        <li>Continue regular monitoring for early disease signs</li>
                        <li>Maintain balanced soil nutrition and proper watering</li>
                        <li>Ensure adequate spacing for air circulation</li>
                        <li>Practice crop rotation each season</li>
                      </ul>
                    </div>
                  </section>
                )}
              </section>
            )}
          </>
        )}

        {/* ══════════════ HISTORY TAB ══════════════ */}
        {activeTab === 'history' && (
          <section className="animate-in">
            <div className="section-header">
              <span className="icon">📊</span>
              <h2>Analysis History</h2>
            </div>

            {history.length === 0 ? (
              <div className="empty-state">
                <div className="empty-state-icon">📭</div>
                <p className="empty-state-text">No analyses yet</p>
                <p style={{ color: 'var(--text-muted)', fontSize: '0.9rem' }}>
                  Upload a leaf image to start building your history
                </p>
              </div>
            ) : (
              <table className="history-table">
                <thead>
                  <tr>
                    <th>#</th>
                    <th>Prediction</th>
                    <th>Confidence</th>
                    <th>Severity</th>
                    <th>Time</th>
                  </tr>
                </thead>
                <tbody>
                  {history.map((h, i) => (
                    <tr key={i}>
                      <td style={{ fontFamily: 'var(--font-mono)', color: 'var(--text-muted)' }}>{i + 1}</td>
                      <td style={{ fontWeight: 600 }}>{h.name}</td>
                      <td style={{ fontFamily: 'var(--font-mono)', color: 'var(--leaf-400)' }}>
                        {(h.confidence * 100).toFixed(1)}%
                      </td>
                      <td style={{ fontFamily: 'var(--font-mono)' }}>
                        {h.severity > 0 ? `${h.severity.toFixed(1)}%` : '—'}
                      </td>
                      <td style={{ color: 'var(--text-muted)' }}>{h.time}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            )}
          </section>
        )}

        {/* ══════════════ CROPS TAB ══════════════ */}
        {activeTab === 'crops' && (
          <section className="animate-in">
            <div className="section-header">
              <span className="icon">🌱</span>
              <h2>Supported Crops & Diseases</h2>
            </div>
            <p style={{ color: 'var(--text-secondary)', marginBottom: '1.5rem', fontSize: '0.95rem' }}>
              LeafGuard AI supports disease detection across 14 crop species with 38 total classes.
            </p>
            <div className="crops-grid">
              {Object.entries(CROP_ICONS).map(([crop, icon]) => (
                <div key={crop} className="crop-chip">
                  <span>{icon}</span>
                  <span>{crop}</span>
                </div>
              ))}
            </div>

            <div className="section-divider" />

            <div className="results-grid">
              {Object.entries(CROP_ICONS).map(([crop, icon]) => {
                const classesForCrop = Object.values({
                  0: { name: 'Apple Scab', crop: 'Apple', is_healthy: false },
                  1: { name: 'Black Rot', crop: 'Apple', is_healthy: false },
                  2: { name: 'Cedar Apple Rust', crop: 'Apple', is_healthy: false },
                  3: { name: 'Healthy', crop: 'Apple', is_healthy: true },
                  4: { name: 'Healthy', crop: 'Blueberry', is_healthy: true },
                  5: { name: 'Powdery Mildew', crop: 'Cherry', is_healthy: false },
                  6: { name: 'Healthy', crop: 'Cherry', is_healthy: true },
                  7: { name: 'Cercospora Leaf Spot', crop: 'Corn', is_healthy: false },
                  8: { name: 'Common Rust', crop: 'Corn', is_healthy: false },
                  9: { name: 'Northern Leaf Blight', crop: 'Corn', is_healthy: false },
                  10: { name: 'Healthy', crop: 'Corn', is_healthy: true },
                  11: { name: 'Black Rot', crop: 'Grape', is_healthy: false },
                  12: { name: 'Esca (Black Measles)', crop: 'Grape', is_healthy: false },
                  13: { name: 'Leaf Blight', crop: 'Grape', is_healthy: false },
                  14: { name: 'Healthy', crop: 'Grape', is_healthy: true },
                  15: { name: 'Citrus Greening', crop: 'Orange', is_healthy: false },
                  16: { name: 'Bacterial Spot', crop: 'Peach', is_healthy: false },
                  17: { name: 'Healthy', crop: 'Peach', is_healthy: true },
                  18: { name: 'Bacterial Spot', crop: 'Pepper', is_healthy: false },
                  19: { name: 'Healthy', crop: 'Pepper', is_healthy: true },
                  20: { name: 'Early Blight', crop: 'Potato', is_healthy: false },
                  21: { name: 'Late Blight', crop: 'Potato', is_healthy: false },
                  22: { name: 'Healthy', crop: 'Potato', is_healthy: true },
                  23: { name: 'Healthy', crop: 'Raspberry', is_healthy: true },
                  24: { name: 'Healthy', crop: 'Soybean', is_healthy: true },
                  25: { name: 'Powdery Mildew', crop: 'Squash', is_healthy: false },
                  26: { name: 'Leaf Scorch', crop: 'Strawberry', is_healthy: false },
                  27: { name: 'Healthy', crop: 'Strawberry', is_healthy: true },
                  28: { name: 'Bacterial Spot', crop: 'Tomato', is_healthy: false },
                  29: { name: 'Early Blight', crop: 'Tomato', is_healthy: false },
                  30: { name: 'Late Blight', crop: 'Tomato', is_healthy: false },
                  31: { name: 'Leaf Mold', crop: 'Tomato', is_healthy: false },
                  32: { name: 'Septoria Leaf Spot', crop: 'Tomato', is_healthy: false },
                  33: { name: 'Spider Mites', crop: 'Tomato', is_healthy: false },
                  34: { name: 'Target Spot', crop: 'Tomato', is_healthy: false },
                  35: { name: 'Yellow Leaf Curl Virus', crop: 'Tomato', is_healthy: false },
                  36: { name: 'Mosaic Virus', crop: 'Tomato', is_healthy: false },
                  37: { name: 'Healthy', crop: 'Tomato', is_healthy: true },
                }).filter(c => c.crop === crop)

                if (classesForCrop.length === 0) return null

                return (
                  <div key={crop} className="card">
                    <div className="card-header">
                      <span className="card-header-icon">{icon}</span>
                      {crop}
                      <span style={{ marginLeft: 'auto', fontSize: '0.75rem', color: 'var(--text-muted)', fontWeight: 400 }}>
                        {classesForCrop.filter(c => !c.is_healthy).length} diseases
                      </span>
                    </div>
                    <ul className="top5-list">
                      {classesForCrop.map((c, i) => (
                        <li key={i} className="top5-item">
                          <span style={{ color: c.is_healthy ? 'var(--leaf-400)' : 'var(--red-400)', fontSize: '0.75rem' }}>
                            {c.is_healthy ? '✅' : '⚠️'}
                          </span>
                          <span className="top5-name">{c.name}</span>
                        </li>
                      ))}
                    </ul>
                  </div>
                )
              })}
            </div>
          </section>
        )}
      </main>

      {/* ── Footer ────────────────────────────────────────── */}
      <footer className="footer">
        <p>
          🌿 <strong>LeafGuard AI</strong> — Intelligent Plant Disease Detection System
        </p>
        <p style={{ marginTop: '4px' }}>
          Powered by EfficientNetV2 • 38 Disease Classes • 14 Crop Species
        </p>
      </footer>
    </div>
  )
}

export default App
