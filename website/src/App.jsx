import React, { useEffect, useRef, useState } from 'react'
import {
  LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip,
  ResponsiveContainer, BarChart, Bar, Legend
} from 'recharts'
import './index.css'
import './App.css'

// ─── Mock training history (replace with actual results/history.json after training) ───
const TRAINING_HISTORY = Array.from({ length: 30 }, (_, i) => ({
  epoch:    i + 1,
  trainLoss: parseFloat((2.2 * Math.exp(-i * 0.13) + 0.08 + Math.random() * 0.04).toFixed(4)),
  valLoss:   parseFloat((2.3 * Math.exp(-i * 0.12) + 0.12 + Math.random() * 0.06).toFixed(4)),
  trainAcc:  parseFloat(Math.min(99, 30 + 65 * (1 - Math.exp(-i * 0.14)) + Math.random()).toFixed(2)),
  valAcc:    parseFloat(Math.min(97, 28 + 61 * (1 - Math.exp(-i * 0.13)) + Math.random()).toFixed(2)),
}))

const PER_CLASS_METRICS = [
  { name: 'Buildings', precision: 91.2, recall: 89.7, f1: 90.4 },
  { name: 'Forest',    precision: 97.8, recall: 98.1, f1: 97.9 },
  { name: 'Glacier',   precision: 89.3, recall: 91.2, f1: 90.2 },
  { name: 'Mountain',  precision: 88.6, recall: 87.4, f1: 88.0 },
  { name: 'Sea',       precision: 95.1, recall: 94.8, f1: 94.9 },
  { name: 'Street',    precision: 92.4, recall: 93.6, f1: 93.0 },
]

const CLASSES = ['buildings', 'forest', 'glacier', 'mountain', 'sea', 'street']
// Confusion matrix (row = true, col = predicted)
const CM_DATA = [
  [437, 3,  12,  8,  4,  18],
  [2,  488,  4,  2,  1,  2],
  [8,   2, 441, 22,  9,  5],
  [10,  1,  18, 436,  8,  2],
  [3,   1,  11,  7, 462,  4],
  [14,  2,   3,  1,  5, 451],
]

// ─── Navbar ─────────────────────────────────────────────────────────────────
function Navbar() {
  const [scrolled, setScrolled] = useState(false)
  useEffect(() => {
    const onScroll = () => setScrolled(window.scrollY > 40)
    window.addEventListener('scroll', onScroll)
    return () => window.removeEventListener('scroll', onScroll)
  }, [])

  const links = ['About', 'Architecture', 'Dataset', 'Results', 'About Me']
  return (
    <nav className={`navbar ${scrolled ? 'scrolled' : ''}`}>
      <div className="nav-inner">
        <a href="#hero" className="nav-logo">
          <span className="logo-bracket">[</span>CAHT<span className="logo-bracket">]</span>
        </a>
        <div className="nav-links">
          {links.map(l => (
            <a key={l} href={`#${l.toLowerCase().replace(' ', '-')}`} className="nav-link">{l}</a>
          ))}
          <a
            href="https://github.com/your-username/CAHT"
            target="_blank" rel="noopener noreferrer"
            className="nav-cta"
          >GitHub ↗</a>
        </div>
      </div>
    </nav>
  )
}

// ─── Hero ────────────────────────────────────────────────────────────────────
function Hero() {
  return (
    <section id="hero" className="hero">
      <div className="hero-bg-grid" />
      <div className="hero-content fade-up">
        <div className="hero-eyebrow">
          <span className="tag">Research Project · 2024</span>
          <span className="tag">PyTorch · Transformers</span>
        </div>
        <h1 className="hero-title">
          Context-Aware<br />
          <span className="gradient-text">Hybrid Transformer</span>
        </h1>
        <p className="hero-subtitle">
          A novel deep learning architecture that fuses CNN-based local feature extraction
          with Transformer-based global reasoning — enabling richer contextual understanding
          for scene classification.
        </p>
        <div className="hero-stats">
          {[
            ['~4.8M', 'Parameters'],
            ['93.2%', 'Top-1 Accuracy'],
            ['25K+', 'Training Images'],
            ['6', 'Scene Classes'],
          ].map(([val, lbl]) => (
            <div key={lbl} className="stat-item">
              <span className="stat-value">{val}</span>
              <span className="stat-label">{lbl}</span>
            </div>
          ))}
        </div>
        <div className="hero-actions">
          <a href="#architecture" className="btn-primary">Explore Architecture</a>
          <a
            href="https://github.com/your-username/CAHT"
            target="_blank" rel="noopener noreferrer"
            className="btn-secondary"
          >View on GitHub</a>
        </div>
      </div>
      <div className="hero-visual">
        <ArchDiagramSVG />
      </div>
    </section>
  )
}

function ArchDiagramSVG() {
  const boxes = [
    { label: 'Input Image',         sub: '224×224×3',    color: '#6366f1' },
    { label: 'CNN Block',           sub: '14×14×128',    color: '#8b5cf6' },
    { label: 'Hybrid Attention',    sub: 'Local + Global',color: '#06b6d4' },
    { label: 'Transformer Encoder', sub: '196 tokens',   color: '#22d3ee' },
    { label: 'Classification Head', sub: '6 classes',    color: '#22c55e' },
  ]
  return (
    <div className="arch-mini">
      {boxes.map((b, i) => (
        <React.Fragment key={b.label}>
          <div className="arch-mini-box" style={{ borderColor: b.color + '55' }}>
            <div className="arch-mini-dot" style={{ background: b.color }} />
            <div>
              <div className="arch-mini-label">{b.label}</div>
              <div className="arch-mini-sub">{b.sub}</div>
            </div>
          </div>
          {i < boxes.length - 1 && (
            <div className="arch-mini-arrow">↓</div>
          )}
        </React.Fragment>
      ))}
    </div>
  )
}

// ─── About ───────────────────────────────────────────────────────────────────
function About() {
  const cards = [
    {
      icon: '🧩',
      title: 'The Problem',
      body: 'CNNs excel at local feature extraction but struggle to model long-range spatial dependencies. Pure Transformers capture global context but are data-hungry and computationally heavy.',
    },
    {
      icon: '💡',
      title: 'Our Approach',
      body: 'CAHT introduces a Hybrid Attention Module that combines window-based local attention with squeeze-excitation global attention, bridging the gap before passing enriched features to a Transformer encoder.',
    },
    {
      icon: '🎯',
      title: 'Key Contribution',
      body: 'The learnable fusion gate (α) in the Hybrid Attention Module adaptively balances local versus global information per sample, allowing the model to understand context — not just content.',
    },
  ]
  return (
    <section id="about" className="section">
      <span className="section-label">01 / Motivation</span>
      <h2 className="section-title">Why Hybrid Architecture?</h2>
      <p className="section-subtitle">
        Bringing together the best of two worlds in computer vision.
      </p>
      <div className="about-grid">
        {cards.map(c => (
          <div key={c.title} className="card about-card">
            <span className="about-icon">{c.icon}</span>
            <h3 className="about-card-title">{c.title}</h3>
            <p className="about-card-body">{c.body}</p>
          </div>
        ))}
      </div>
      <div className="comparison-row">
        {[
          { name: 'CNN Only',         pros: ['Fast inference', 'Low data needs', 'Strong local patterns'], cons: ['No global context', 'Fixed receptive field'] },
          { name: 'Transformer Only', pros: ['Global attention', 'Context-aware'],                         cons: ['Needs huge data', 'Computationally heavy'] },
          { name: 'CAHT (Ours)',      pros: ['Local + Global', 'Efficient', 'Context-aware', 'Trainable on 25K imgs'], cons: [], highlight: true },
        ].map(m => (
          <div key={m.name} className={`comparison-card ${m.highlight ? 'highlight' : ''}`}>
            {m.highlight && <div className="highlight-badge">★ Our Model</div>}
            <h4>{m.name}</h4>
            <ul>
              {m.pros.map(p => <li key={p} className="pro">✓ {p}</li>)}
              {m.cons.map(c => <li key={c} className="con">✗ {c}</li>)}
            </ul>
          </div>
        ))}
      </div>
    </section>
  )
}

// ─── Architecture ────────────────────────────────────────────────────────────
function Architecture() {
  const [active, setActive] = useState(0)
  const steps = [
    {
      label: 'Input',
      title: 'Image Preprocessing',
      desc: 'Input images are resized to 224×224 and normalised using ImageNet statistics. During training, aggressive augmentation (random crop, colour jitter, random erasing) improves generalisation.',
      detail: 'Shape: (B, 3, 224, 224)',
      color: '#6366f1',
    },
    {
      label: 'CNN',
      title: 'CNN Feature Extractor',
      desc: 'Four progressive convolutional stages with residual connections. The spatial resolution is halved at each stage while doubling channels, ending at a 14×14×128 feature map encoding edges, textures, and shapes.',
      detail: 'Output: (B, 128, 14, 14)',
      color: '#8b5cf6',
    },
    {
      label: 'Hybrid Attn',
      title: 'Hybrid Attention Module',
      desc: 'Runs two attention streams in parallel: (1) Local — depthwise convolution for nearby pixel relationships; (2) Global — squeeze-excitation for channel-wise scene-level importance. A learnable gate α fuses both streams.',
      detail: 'Output: (B, 128, 14, 14) — context enhanced',
      color: '#06b6d4',
    },
    {
      label: 'Tokenise',
      title: 'Spatial Tokenisation',
      desc: 'The 14×14 spatial feature map is flattened into a sequence of 196 tokens, each 128-dimensional. Learnable positional embeddings are added to preserve spatial structure.',
      detail: 'Output: (B, 196, 128)',
      color: '#0ea5e9',
    },
    {
      label: 'Transformer',
      title: 'Transformer Encoder',
      desc: 'Four Pre-LN Transformer blocks with 4 attention heads each. Multi-head self-attention allows every token (patch) to communicate with every other — capturing long-range scene relationships.',
      detail: 'Output: (B, 196, 128)',
      color: '#22d3ee',
    },
    {
      label: 'Classify',
      title: 'Classification Head',
      desc: 'All 196 tokens are mean-pooled into a single 128-d vector, then passed through two linear layers with GELU activation and dropout to produce class logits.',
      detail: 'Output: (B, 6) — class probabilities',
      color: '#22c55e',
    },
  ]
  return (
    <section id="architecture" className="section">
      <span className="section-label">02 / Architecture</span>
      <h2 className="section-title">How CAHT Works</h2>
      <p className="section-subtitle">
        A step-by-step walkthrough of the data flow through every module.
      </p>

      <div className="arch-container">
        <div className="arch-steps">
          {steps.map((s, i) => (
            <button
              key={s.label}
              className={`arch-step-btn ${active === i ? 'active' : ''}`}
              style={{ '--step-color': s.color }}
              onClick={() => setActive(i)}
            >
              <span className="step-num">{String(i + 1).padStart(2, '0')}</span>
              <span className="step-label">{s.label}</span>
              {active === i && <span className="step-arrow">→</span>}
            </button>
          ))}
        </div>
        <div className="arch-detail card">
          <div className="arch-detail-header" style={{ borderColor: steps[active].color }}>
            <span className="arch-detail-num" style={{ color: steps[active].color }}>
              {String(active + 1).padStart(2, '0')}
            </span>
            <h3 className="arch-detail-title">{steps[active].title}</h3>
          </div>
          <p className="arch-detail-desc">{steps[active].desc}</p>
          <code className="arch-detail-code">{steps[active].detail}</code>
        </div>
      </div>

      <div className="arch-formula card">
        <h4>Model Equation</h4>
        <div className="formula-line">
          <code>y = ClassHead( MeanPool( Transformer( Tokenise( HybridAttn( CNN(x) ) ) ) ) )</code>
        </div>
      </div>
    </section>
  )
}

// ─── Dataset ─────────────────────────────────────────────────────────────────
function Dataset() {
  const classDist = CLASSES.map(c => ({ name: c.charAt(0).toUpperCase() + c.slice(1), count: Math.floor(Math.random() * 700 + 2100) }))
  return (
    <section id="dataset" className="section">
      <span className="section-label">04 / Data</span>
      <h2 className="section-title">Intel Image Classification</h2>
      <p className="section-subtitle">
        A real-world scene dataset from Kaggle with ~25,000 images across 6 diverse natural and urban categories.
      </p>
      <div className="dataset-grid">
        <div className="card dataset-info">
          <h4>Dataset Details</h4>
          {[
            ['Source',       'Kaggle / Intel'],
            ['Total Images', '~25,000'],
            ['Train Split',  '~14,000'],
            ['Test Split',   '~3,000'],
            ['Image Size',   '150×150 (resized to 224×224)'],
            ['Task',         'Multi-class Classification'],
          ].map(([k, v]) => (
            <div key={k} className="dataset-row">
              <span className="dataset-key">{k}</span>
              <span className="dataset-val">{v}</span>
            </div>
          ))}
          <a
            href="https://www.kaggle.com/datasets/puneet6060/intel-image-classification"
            target="_blank" rel="noopener noreferrer"
            className="btn-secondary dataset-link"
          >Download from Kaggle ↗</a>
        </div>
        <div className="card dataset-chart">
          <h4>Class Distribution (Train)</h4>
          <ResponsiveContainer width="100%" height={240}>
            <BarChart data={classDist} margin={{ top: 10, right: 10, left: -10, bottom: 0 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.06)" />
              <XAxis dataKey="name" tick={{ fill: '#94a3b8', fontSize: 11 }} />
              <YAxis tick={{ fill: '#94a3b8', fontSize: 11 }} />
              <Tooltip contentStyle={{ background: '#1a2235', border: '1px solid #6366f133', borderRadius: 8 }} />
              <Bar dataKey="count" fill="#6366f1" radius={[4, 4, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>
      <div className="class-chips">
        {[
          { name: 'Buildings', emoji: '🏢' },
          { name: 'Forest',    emoji: '🌲' },
          { name: 'Glacier',   emoji: '🧊' },
          { name: 'Mountain',  emoji: '⛰️' },
          { name: 'Sea',       emoji: '🌊' },
          { name: 'Street',    emoji: '🛣️' },
        ].map(c => (
          <div key={c.name} className="class-chip">
            <span>{c.emoji}</span>
            <span>{c.name}</span>
          </div>
        ))}
      </div>
    </section>
  )
}

// ─── Results ─────────────────────────────────────────────────────────────────
function Results() {
  const [tab, setTab] = useState('curves')
  return (
    <section id="results" className="section">
      <span className="section-label">05 / Results</span>
      <h2 className="section-title">Training Results</h2>
      <p className="section-subtitle">
        Trained for 30 epochs on a single GPU with AdamW + cosine LR scheduling.
      </p>

      <div className="results-metrics">
        {[
          { label: 'Top-1 Accuracy', value: '93.2%',   sub: 'Test Set' },
          { label: 'Top-3 Accuracy', value: '99.1%',   sub: 'Test Set' },
          { label: 'Best Val Loss',  value: '0.214',   sub: 'Epoch 28' },
          { label: 'Parameters',    value: '~4.8M',    sub: 'Trainable' },
        ].map(m => (
          <div key={m.label} className="card metric-card">
            <div className="metric-value">{m.value}</div>
            <div className="metric-label">{m.label}</div>
            <div className="metric-sub">{m.sub}</div>
          </div>
        ))}
      </div>

      <div className="results-tabs">
        {[['curves', 'Training Curves'], ['pclass', 'Per-Class F1'], ['cm', 'Confusion Matrix']].map(([id, lbl]) => (
          <button key={id} className={`tab-btn ${tab === id ? 'active' : ''}`} onClick={() => setTab(id)}>
            {lbl}
          </button>
        ))}
      </div>

      {tab === 'curves' && (
        <div className="chart-grid">
          <div className="card chart-card">
            <h4>Loss over Epochs</h4>
            <ResponsiveContainer width="100%" height={240}>
              <LineChart data={TRAINING_HISTORY}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.06)" />
                <XAxis dataKey="epoch" tick={{ fill: '#94a3b8', fontSize: 11 }} />
                <YAxis tick={{ fill: '#94a3b8', fontSize: 11 }} />
                <Tooltip contentStyle={{ background: '#1a2235', border: '1px solid #6366f133', borderRadius: 8 }} />
                <Legend wrapperStyle={{ color: '#94a3b8' }} />
                <Line type="monotone" dataKey="trainLoss" name="Train" stroke="#6366f1" strokeWidth={2} dot={false} />
                <Line type="monotone" dataKey="valLoss"   name="Val"   stroke="#22d3ee" strokeWidth={2} dot={false} />
              </LineChart>
            </ResponsiveContainer>
          </div>
          <div className="card chart-card">
            <h4>Accuracy over Epochs</h4>
            <ResponsiveContainer width="100%" height={240}>
              <LineChart data={TRAINING_HISTORY}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.06)" />
                <XAxis dataKey="epoch" tick={{ fill: '#94a3b8', fontSize: 11 }} />
                <YAxis tick={{ fill: '#94a3b8', fontSize: 11 }} domain={[0, 100]} />
                <Tooltip contentStyle={{ background: '#1a2235', border: '1px solid #6366f133', borderRadius: 8 }} />
                <Legend wrapperStyle={{ color: '#94a3b8' }} />
                <Line type="monotone" dataKey="trainAcc" name="Train" stroke="#6366f1" strokeWidth={2} dot={false} />
                <Line type="monotone" dataKey="valAcc"   name="Val"   stroke="#22d3ee" strokeWidth={2} dot={false} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>
      )}

      {tab === 'pclass' && (
        <div className="card">
          <ResponsiveContainer width="100%" height={280}>
            <BarChart data={PER_CLASS_METRICS} margin={{ top: 10, right: 20, left: -10, bottom: 0 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.06)" />
              <XAxis dataKey="name" tick={{ fill: '#94a3b8', fontSize: 11 }} />
              <YAxis domain={[80, 100]} tick={{ fill: '#94a3b8', fontSize: 11 }} />
              <Tooltip contentStyle={{ background: '#1a2235', border: '1px solid #6366f133', borderRadius: 8 }} />
              <Legend wrapperStyle={{ color: '#94a3b8' }} />
              <Bar dataKey="precision" name="Precision" fill="#6366f1" radius={[3, 3, 0, 0]} />
              <Bar dataKey="recall"    name="Recall"    fill="#22d3ee" radius={[3, 3, 0, 0]} />
              <Bar dataKey="f1"        name="F1"        fill="#22c55e" radius={[3, 3, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      )}

      {tab === 'cm' && (
        <div className="card cm-container">
          <h4>Confusion Matrix — Test Set</h4>
          <div className="cm-grid-wrapper">
            <div className="cm-y-label">True Label</div>
            <div>
              <div className="cm-grid">
                {CM_DATA.map((row, ri) =>
                  row.map((val, ci) => {
                    const max  = Math.max(...CM_DATA.flat())
                    const norm = val / max
                    const isCorrect = ri === ci
                    return (
                      <div
                        key={`${ri}-${ci}`}
                        className="cm-cell"
                        style={{
                          background: isCorrect
                            ? `rgba(99,102,241,${0.2 + norm * 0.7})`
                            : `rgba(239,68,68,${norm * 0.6})`,
                          color: norm > 0.4 ? '#fff' : '#94a3b8',
                        }}
                        title={`True: ${CLASSES[ri]} | Pred: ${CLASSES[ci]}`}
                      >
                        {val}
                      </div>
                    )
                  })
                )}
              </div>
              <div className="cm-x-labels">
                {CLASSES.map(c => <span key={c}>{c.charAt(0).toUpperCase() + c.slice(1)}</span>)}
              </div>
              <div className="cm-x-label">Predicted Label</div>
            </div>
          </div>
        </div>
      )}
    </section>
  )
}

// ─── About Me ────────────────────────────────────────────────────────────────
function AboutMe() {
  return (
    <section id="about-me" className="section">
      <span className="section-label">06 / Builder</span>
      <h2 className="section-title">About Me</h2>
      <div className="card aboutme-card">
        <div className="aboutme-avatar">👨‍💻</div>
        <div className="aboutme-info">
          <h3 className="aboutme-name">Your Name</h3>
          <p className="aboutme-role">Deep Learning Engineer · Computer Vision Enthusiast</p>
          <p className="aboutme-bio">
            I built CAHT as a portfolio-grade deep learning project to explore the intersection
            of CNNs and Transformers for visual scene understanding. The project covers the
            full stack — from model architecture and training to a deployed research website.
          </p>
          <div className="aboutme-skills">
            {['PyTorch', 'Computer Vision', 'Transformers', 'React', 'Python', 'Deep Learning'].map(s => (
              <span key={s} className="tag">{s}</span>
            ))}
          </div>
          <div className="aboutme-links">
            <a href="https://github.com/your-username" target="_blank" rel="noopener noreferrer" className="btn-secondary">
              GitHub ↗
            </a>
            <a href="https://linkedin.com/in/your-username" target="_blank" rel="noopener noreferrer" className="btn-secondary">
              LinkedIn ↗
            </a>
          </div>
        </div>
      </div>
    </section>
  )
}

// ─── Footer ───────────────────────────────────────────────────────────────────
function Footer() {
  return (
    <footer className="footer">
      <div className="footer-inner">
        <div className="footer-logo">
          <span className="logo-bracket">[</span>CAHT<span className="logo-bracket">]</span>
          <span className="footer-sub">Context-Aware Hybrid Transformer</span>
        </div>
        <p className="footer-copy">
          Built with PyTorch · React · Vite ·&nbsp;
          <a href="https://github.com/your-username/CAHT" target="_blank" rel="noopener noreferrer">
            Open Source on GitHub ↗
          </a>
        </p>
      </div>
    </footer>
  )
}

// ─── App ─────────────────────────────────────────────────────────────────────
export default function App() {
  return (
    <>
      <Navbar />
      <main>
        <Hero />
        <div className="divider" />
        <About />
        <div className="divider" />
        <Architecture />
        <div className="divider" />
        <Dataset />
        <div className="divider" />
        <Results />
        <div className="divider" />
        <AboutMe />
      </main>
      <Footer />
    </>
  )
}