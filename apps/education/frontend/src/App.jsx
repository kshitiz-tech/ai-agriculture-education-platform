import { useState } from 'react'
import axios from 'axios'

function App() {
  const [studentId, setStudentId] = useState('student_123')
  const [result, setResult] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState(null)

  const handlePredict = async (e) => {
    e.preventDefault()
    setLoading(true)
    setError(null)
    setResult(null)

    try {
      const payload = {
        student_id: studentId,
        timeseries: [
          { timestamp: "2026-01-01", quiz_score: 0.72, attendance: 0.9, engagement: 0.6 },
          { timestamp: "2026-01-08", quiz_score: 0.65, attendance: 0.85, engagement: 0.5 }
        ]
      }

      const response = await axios.post('http://127.0.0.1:8000/api/v1/education/predict', payload)
      setResult(response.data)
    } catch (err) {
      setError(err.message || 'Failed to fetch prediction')
    } finally {
      setLoading(false)
    }
  }

  return (
    <div style={{ maxWidth: '600px', margin: '0 auto' }}>
      <h1 style={{ marginBottom: '1rem' }}>Education App</h1>
      <p style={{ marginBottom: '2rem' }}>Mock Frontend for Learning-Outcome Prediction</p>

      <form onSubmit={handlePredict} style={{ display: 'flex', gap: '1rem', marginBottom: '2rem' }}>
        <input 
          type="text" 
          value={studentId} 
          onChange={(e) => setStudentId(e.target.value)} 
          placeholder="Enter Student ID"
          style={{ padding: '0.5rem', flex: 1, borderRadius: '4px', border: '1px solid #ccc' }}
        />
        <button 
          type="submit" 
          disabled={loading}
          style={{ padding: '0.5rem 1rem', background: '#007bff', color: 'white', border: 'none', borderRadius: '4px', cursor: loading ? 'not-allowed' : 'pointer' }}
        >
          {loading ? 'Predicting...' : 'Predict Outcome'}
        </button>
      </form>

      {error && (
        <div style={{ color: 'red', marginBottom: '1rem' }}>
          Error: {error}
        </div>
      )}

      {result && (
        <div style={{ padding: '1.5rem', background: 'white', borderRadius: '8px', boxShadow: '0 2px 4px rgba(0,0,0,0.1)' }}>
          <h2 style={{ fontSize: '1.2rem', marginBottom: '1rem' }}>Prediction Result</h2>
          <p><strong>Student:</strong> {result.student_id}</p>
          <p><strong>Outcome:</strong> <span style={{ color: result.predicted_outcome === 'at_risk' ? 'red' : 'green', fontWeight: 'bold' }}>{result.predicted_outcome.toUpperCase()}</span></p>
          <p><strong>Confidence:</strong> {(result.confidence * 100).toFixed(1)}%</p>
          <p><strong>Trend:</strong> {result.trend}</p>
          
          <h3 style={{ fontSize: '1rem', marginTop: '1rem', marginBottom: '0.5rem' }}>Signals:</h3>
          <ul style={{ paddingLeft: '1.5rem' }}>
            <li>Quiz Performance: {result.signals.quiz_performance}</li>
            <li>Attendance: {result.signals.attendance}</li>
            <li>Engagement: {result.signals.engagement}</li>
          </ul>
        </div>
      )}
    </div>
  )
}

export default App