import { useEffect, useRef, useState } from 'react'

import { askQuestion, getRagMode } from './api'
import type { Answer, HistoryMessage, RagMode } from './api'

const SAMPLE_QUESTION = 'Where do I submit a scholarship application?'
const MAX_QUESTION_LENGTH = 2000

type Turn = { question: string; result: Answer }
type BackendStatus = RagMode | 'checking' | 'unavailable'

const backendLabels: Record<BackendStatus, string> = {
  demo: 'Offline demo',
  gemini: 'Gemini · FastEmbed · Qdrant',
  checking: 'Checking backend…',
  unavailable: 'Backend unavailable',
}

const answerLabels: Record<Answer['status'], string> = {
  answered: 'Answer',
  insufficient_evidence: 'Insufficient evidence',
  conflicting_evidence: 'Conflicting evidence',
}

export function App() {
  const [backendStatus, setBackendStatus] = useState<BackendStatus>('checking')
  const [draft, setDraft] = useState('')
  const [turns, setTurns] = useState<Turn[]>([])
  const [pendingQuestion, setPendingQuestion] = useState<string | null>(null)
  const [error, setError] = useState('')
  const questionField = useRef<HTMLTextAreaElement>(null)
  const threadEnd = useRef<HTMLDivElement>(null)
  const hasConversation = turns.length > 0 || pendingQuestion !== null

  useEffect(() => {
    const controller = new AbortController()
    void getRagMode(controller.signal).then(setBackendStatus).catch(() => {
      if (!controller.signal.aborted) setBackendStatus('unavailable')
    })
    return () => controller.abort()
  }, [])

  useEffect(() => {
    threadEnd.current?.scrollIntoView({ block: 'end' })
  }, [turns, pendingQuestion])

  async function submitQuestion(value: string) {
    const question = value.trim()
    if (!question || pendingQuestion !== null) return

    const history = turns.slice(-3).flatMap<HistoryMessage>((turn) => [
      { role: 'user', content: turn.question },
      { role: 'assistant', content: turn.result.answer },
    ])

    setDraft('')
    setError('')
    setPendingQuestion(question)
    try {
      const result = await askQuestion(question, history)
      setTurns((current) => [...current, { question, result }])
    } catch (failure) {
      setDraft(question)
      setError(failure instanceof Error ? failure.message : 'The question request failed.')
    } finally {
      setPendingQuestion(null)
    }
  }

  function resetConversation() {
    setTurns([])
    setDraft('')
    setError('')
    questionField.current?.focus()
  }

  return (
    <div className="app-shell">
      <aside className="sidebar" aria-label="Scholarship demo information">
        <div className="brand">
          <span className="brand-mark" aria-hidden="true">S</span>
          <div>
            <p className="brand-name">SLCM</p>
            <p className="brand-description">Student Lifecycle Management</p>
          </div>
        </div>

        <button className="new-chat" type="button" onClick={resetConversation} disabled={!!pendingQuestion}>
          <span aria-hidden="true">+</span> New conversation
        </button>

        <section className="document" aria-labelledby="document-heading">
          <h2 id="document-heading">Demo source</h2>
          <div className="document-row">
            <span className="document-icon" aria-hidden="true" />
            <div>
              <p>Synthetic Scholarship Guide</p>
              <small>Page 2</small>
            </div>
          </div>
        </section>

        <p className="local-status" role="status">
          <span aria-hidden="true" data-state={backendStatus} /> {backendLabels[backendStatus]}
        </p>
      </aside>

      <main className="workspace">
        <header className="workspace-header">
          <span>Scholarship demo</span>
          <a href="/api/docs" target="_blank" rel="noreferrer">
            API docs <span aria-hidden="true">↗</span>
          </a>
        </header>

        <div className="conversation-body">
          {hasConversation ? (
            <section className="thread content-width" aria-label="Conversation" aria-live="polite">
              <h1 className="sr-only">Scholarship assistant conversation</h1>
              {turns.map(({ question, result }, turnIndex) => (
                <article className="turn" key={turnIndex}>
                  <p className="question-bubble">{question}</p>
                  <h2 className="answer-label">{answerLabels[result.status]}</h2>
                  <p className="answer-text">{result.answer}</p>
                  {result.sources.length > 0 && (
                    <ol className="citations" aria-label="Sources">
                      {result.sources.map((source, sourceIndex) => (
                        <li className="citation" key={source.chunk_id}>
                          <span className="citation-number" aria-hidden="true">{sourceIndex + 1}</span>
                          <div>
                            <p className="citation-title">
                              {source.title}
                              {source.locator.page !== null && <span> · Page {source.locator.page}</span>}
                            </p>
                            {source.locator.section && <p>{source.locator.section}</p>}
                            <blockquote>{source.excerpt}</blockquote>
                          </div>
                        </li>
                      ))}
                    </ol>
                  )}
                </article>
              ))}
              {pendingQuestion && (
                <div className="turn">
                  <p className="question-bubble">{pendingQuestion}</p>
                  <p className="pending">Searching the guide…</p>
                </div>
              )}
              <div ref={threadEnd} />
            </section>
          ) : (
            <section className="welcome content-width">
              <span className="welcome-icon" aria-hidden="true"><span className="document-icon" /></span>
              <h1>Ask about scholarships</h1>
              <p>Try a question and see which part of the synthetic guide supports the answer.</p>
              <button className="sample-question" type="button" onClick={() => void submitQuestion(SAMPLE_QUESTION)}>
                {SAMPLE_QUESTION}<span aria-hidden="true">→</span>
              </button>
            </section>
          )}
        </div>

        <footer className="composer">
          <div className="content-width">
            {error && <p className="request-error" role="alert">{error}</p>}
            <form onSubmit={(event) => {
              event.preventDefault()
              void submitQuestion(draft)
            }}>
              <label className="sr-only" htmlFor="question">Your question</label>
              <textarea
                id="question"
                ref={questionField}
                placeholder="Ask a question about the guide…"
                rows={2}
                value={draft}
                readOnly={pendingQuestion !== null}
                maxLength={MAX_QUESTION_LENGTH}
                onChange={(event) => setDraft(event.target.value)}
                onKeyDown={(event) => {
                  if (event.key === 'Enter' && !event.shiftKey && !event.nativeEvent.isComposing) {
                    event.preventDefault()
                    void submitQuestion(draft)
                  }
                }}
              />
              <button className="send" type="submit" disabled={!!pendingQuestion || !draft.trim()}>
                Send <span aria-hidden="true">↑</span>
              </button>
            </form>
            <p className="composer-hint">Enter to send <span aria-hidden="true">·</span> Shift+Enter for a new line</p>
          </div>
        </footer>
      </main>
    </div>
  )
}
