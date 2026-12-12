export type HistoryMessage = {
  role: 'user' | 'assistant'
  content: string
}

type Citation = {
  chunk_id: string
  title: string
  locator: { page: number | null; section: string | null }
  excerpt: string
}

export type Answer = {
  status: 'answered' | 'insufficient_evidence' | 'conflicting_evidence'
  answer: string
  sources: Citation[]
}

export type RagMode = 'demo' | 'gemini'

export async function getRagMode(signal: AbortSignal): Promise<RagMode> {
  const response = await fetch('/api/v1/health', { signal })
  if (!response.ok) throw new Error('The backend is unavailable.')
  const { mode }: { mode: RagMode } = await response.json()
  return mode
}

export async function askQuestion(question: string, history: HistoryMessage[]): Promise<Answer> {
  let response: Response
  try {
    response = await fetch('/api/v1/ask', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ question, history }),
      signal: AbortSignal.timeout(120_000),
    })
  } catch (error) {
    if (error instanceof DOMException && error.name === 'TimeoutError') {
      throw new Error('The answer took too long. Try again.')
    }
    throw new Error('Could not reach FastAPI. Check that the backend is running and try again.')
  }

  if (!response.ok) {
    const error = await response.json().catch(() => null)
    if (typeof error?.detail === 'string') throw new Error(error.detail)
    throw new Error(`The question request failed with HTTP ${response.status}.`)
  }

  return response.json()
}
