import { dsaExerciseIds, dsaStorageKey, type DsaExerciseStatus } from './dsaWithPython'

export type DsaExerciseProgress = {
  status: DsaExerciseStatus
  bookmarked: boolean
  hintRevealed: boolean
  solutionRevealed: boolean
  mockAttempted: boolean
}

export type DsaProgressState = {
  version: 1
  lastPath: string
  days: Record<string, { completed: boolean }>
  exercises: Record<string, DsaExerciseProgress>
}

const STATUSES: DsaExerciseStatus[] = [
  'unattempted',
  'attempted',
  'guided',
  'solved-independently',
  'retry',
]

const memoryFallback: { current: DsaProgressState | null } = { current: null }

function emptyExercise(): DsaExerciseProgress {
  return {
    status: 'unattempted',
    bookmarked: false,
    hintRevealed: false,
    solutionRevealed: false,
    mockAttempted: false,
  }
}

export function emptyDsaProgress(): DsaProgressState {
  const exercises: Record<string, DsaExerciseProgress> = {}
  for (const id of dsaExerciseIds()) exercises[id] = emptyExercise()
  return {
    version: 1,
    lastPath: '/dsa-with-python/day-1',
    days: {
      '1': { completed: false },
      '2': { completed: false },
      '3': { completed: false },
      '4': { completed: false },
      '5': { completed: false },
      '6': { completed: false },
      '7': { completed: false },
    },
    exercises,
  }
}

function isStatus(value: unknown): value is DsaExerciseStatus {
  return typeof value === 'string' && STATUSES.includes(value as DsaExerciseStatus)
}

export function validateDsaProgress(raw: unknown): DsaProgressState {
  const fallback = emptyDsaProgress()
  if (!raw || typeof raw !== 'object') return fallback
  const data = raw as Partial<DsaProgressState>
  if (data.version !== 1) return fallback

  const next = emptyDsaProgress()
  if (typeof data.lastPath === 'string' && data.lastPath.startsWith('/dsa-with-python')) {
    next.lastPath = data.lastPath
  }
  if (data.days && typeof data.days === 'object') {
    for (const day of Object.keys(next.days)) {
      const entry = data.days[day]
      if (entry && typeof entry === 'object' && typeof entry.completed === 'boolean') {
        next.days[day] = { completed: entry.completed }
      }
    }
  }
  if (data.exercises && typeof data.exercises === 'object') {
    for (const id of dsaExerciseIds()) {
      const entry = data.exercises[id]
      if (!entry || typeof entry !== 'object') continue
      next.exercises[id] = {
        status: isStatus(entry.status) ? entry.status : 'unattempted',
        bookmarked: Boolean(entry.bookmarked),
        hintRevealed: Boolean(entry.hintRevealed),
        solutionRevealed: Boolean(entry.solutionRevealed),
        mockAttempted: Boolean(entry.mockAttempted),
      }
    }
  }
  return next
}

function storageAvailable() {
  try {
    const probe = '__dsa_probe__'
    window.localStorage.setItem(probe, '1')
    window.localStorage.removeItem(probe)
    return true
  } catch {
    return false
  }
}

export function readDsaProgress(): DsaProgressState {
  if (memoryFallback.current) return memoryFallback.current
  if (typeof window === 'undefined' || !storageAvailable()) {
    memoryFallback.current = emptyDsaProgress()
    return memoryFallback.current
  }
  try {
    const raw = window.localStorage.getItem(dsaStorageKey)
    const parsed = raw ? validateDsaProgress(JSON.parse(raw)) : emptyDsaProgress()
    memoryFallback.current = parsed
    return parsed
  } catch {
    memoryFallback.current = emptyDsaProgress()
    return memoryFallback.current
  }
}

export function writeDsaProgress(state: DsaProgressState) {
  const valid = validateDsaProgress(state)
  memoryFallback.current = valid
  if (typeof window === 'undefined' || !storageAvailable()) return valid
  try {
    window.localStorage.setItem(dsaStorageKey, JSON.stringify(valid))
  } catch {
    // Keep the in-memory copy when persistence is unavailable.
  }
  return valid
}

export function resetDsaProgress() {
  memoryFallback.current = emptyDsaProgress()
  if (typeof window !== 'undefined' && storageAvailable()) {
    try {
      window.localStorage.removeItem(dsaStorageKey)
    } catch {
      // Ignore storage failures after the in-memory reset.
    }
  }
  return memoryFallback.current
}

export function updateExercise(
  id: string,
  patch: Partial<DsaExerciseProgress>,
): DsaProgressState {
  const current = readDsaProgress()
  const previous = current.exercises[id] ?? emptyExercise()
  current.exercises[id] = { ...previous, ...patch }
  return writeDsaProgress(current)
}
