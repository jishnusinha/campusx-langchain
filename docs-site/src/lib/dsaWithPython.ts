export const dsaTitle = 'DSA with Python'
export const dsaPath = '/dsa-with-python'
export const dsaStorageKey = 'campusx-dsa-with-python-v1'
export const dsaDayMinutes = 225
export const dsaTotalMinutes = 1575
export const dsaDurationLabel = '7 days · 26 h 15 min'
export const dsaPythonVersion = '3.12.9'
export const dsaPydanticNote = 'Pydantic 2.12.5'

export type DsaExerciseKind = 'ai' | 'dsa'
export type DsaExerciseFormat =
  | 'independent'
  | 'guided-trace'
  | 'completion'
  | 'timed'
  | 'decoder'
  | 'capstone'

export type DsaExerciseStatus =
  | 'unattempted'
  | 'attempted'
  | 'guided'
  | 'solved-independently'
  | 'retry'

export type DsaPage = {
  id: string
  slug: string
  path: string
  title: string
  short: string
  description: string
  kind: 'overview' | 'day' | 'reference'
  day?: number
  minutes?: number
}

export type DsaExercise = {
  id: string
  day: number
  kind: DsaExerciseKind
  format: DsaExerciseFormat
  minutes: number
  title: string
  pattern: string
  hidePatternInMock?: boolean
  statement: string
  contract: string
  constraints: string
  sample: string
  expected: string
  reasoning: string
  simpleApproach: string
  simpleCost: string
  improvedApproach: string
  invariant: string
  trace: string
  complexity: string
  edges: string
  debugTip: string
  spoken: string
  hint: string
  starterFile: string
  solutionFile: string
  testsFile: string
  lessonLink: string
  related: string[]
  starterCode?: string
  solutionCode?: string
}

export const dsaLearningGoals = [
  'Reconstruct a real snippet from this site without copying it.',
  'Explain, implement and test an interview solution in Python under time pressure.',
] as const

export const dsaPages: DsaPage[] = [
  {
    id: 'D0',
    slug: '',
    path: dsaPath,
    title: 'DSA with Python',
    short: 'Overview',
    description: 'Seven-day intensive foundation: Python semantics, collections, and interview patterns.',
    kind: 'overview',
  },
  {
    id: 'D1',
    slug: 'day-1',
    path: `${dsaPath}/day-1`,
    title: 'Day 1 — Think in Python',
    short: 'Day 1 · Think in Python',
    description: 'Setup, binding, truthiness, slicing, two pointers and the first coding attempts.',
    kind: 'day',
    day: 1,
    minutes: dsaDayMinutes,
  },
  {
    id: 'D2',
    slug: 'day-2',
    path: `${dsaPath}/day-2`,
    title: 'Day 2 — Collections and hashing',
    short: 'Day 2 · Collections',
    description: 'Lists, dicts, sets, hashability, aliasing and frequency maps.',
    kind: 'day',
    day: 2,
    minutes: dsaDayMinutes,
  },
  {
    id: 'D3',
    slug: 'day-3',
    path: `${dsaPath}/day-3`,
    title: 'Day 3 — Functions, transformations and algorithm patterns',
    short: 'Day 3 · Functions',
    description: 'Sorting keys, binary search, intervals, prefix products and recursion.',
    kind: 'day',
    day: 3,
    minutes: dsaDayMinutes,
  },
  {
    id: 'D4',
    slug: 'day-4',
    path: `${dsaPath}/day-4`,
    title: 'Day 4 — Classes, typing and framework syntax',
    short: 'Day 4 · Classes',
    description: 'List nodes, decorators, TypedDict, Pydantic and a tiny pipe operator.',
    kind: 'day',
    day: 4,
    minutes: dsaDayMinutes,
  },
  {
    id: 'D5',
    slug: 'day-5',
    path: `${dsaPath}/day-5`,
    title: 'Day 5 — Practical Python, NumPy and sliding windows',
    short: 'Day 5 · NumPy',
    description: 'Files, generators, cosine similarity, prefix sums and windows.',
    kind: 'day',
    day: 5,
    minutes: dsaDayMinutes,
  },
  {
    id: 'D6',
    slug: 'day-6',
    path: `${dsaPath}/day-6`,
    title: 'Day 6 — Interview toolkit',
    short: 'Day 6 · Toolkit',
    description: 'Stacks, queues, heaps, BFS, DFS and bounded top-k retrieval.',
    kind: 'day',
    day: 6,
    minutes: dsaDayMinutes,
  },
  {
    id: 'D7',
    slug: 'day-7',
    path: `${dsaPath}/day-7`,
    title: 'Day 7 — Read, build and interview',
    short: 'Day 7 · Interview',
    description: 'Snippet decoding, offline retrieval capstone, mock interview and scoring.',
    kind: 'day',
    day: 7,
    minutes: dsaDayMinutes,
  },
  {
    id: 'DJ',
    slug: 'js-to-python',
    path: `${dsaPath}/js-to-python`,
    title: 'JavaScript to Python comparisons',
    short: 'JS to Python',
    description: 'Searchable comparisons for arrays, maps, equality, sorting and async.',
    kind: 'reference',
  },
  {
    id: 'DS',
    slug: 'syntax-decoder',
    path: `${dsaPath}/syntax-decoder`,
    title: 'Python syntax decoder',
    short: 'Syntax decoder',
    description: 'Small examples and outputs for Python syntax that appears in this site.',
    kind: 'reference',
  },
  {
    id: 'DT',
    slug: 'templates',
    path: `${dsaPath}/templates`,
    title: 'Algorithm templates',
    short: 'Templates',
    description: 'Sixteen reusable patterns with recognition cues, invariants and runnable examples.',
    kind: 'reference',
  },
  {
    id: 'DC',
    slug: 'complexity',
    path: `${dsaPath}/complexity`,
    title: 'Complexity reference',
    short: 'Complexity',
    description: 'Collection costs, amortized time, and auxiliary versus output space.',
    kind: 'reference',
  },
  {
    id: 'DM',
    slug: 'mistakes',
    path: `${dsaPath}/mistakes`,
    title: 'Common Python mistakes',
    short: 'Mistakes',
    description: 'Broken and fixed pairs for aliasing, mutation, bounds and recursion.',
    kind: 'reference',
  },
  {
    id: 'DR',
    slug: 'repository-decoder',
    path: `${dsaPath}/repository-decoder`,
    title: 'Repository decoder',
    short: 'Repo decoder',
    description: 'Worked readings of real snippets from the current site.',
    kind: 'reference',
  },
  {
    id: 'DP',
    slug: 'practice',
    path: `${dsaPath}/practice`,
    title: 'Practice and revision',
    short: 'Practice',
    description: 'Filter exercises by day, type, pattern and status. Review bookmarked or retry items.',
    kind: 'reference',
  },
]

export const dsaDayPages = dsaPages.filter((page) => page.kind === 'day')
export const dsaReferencePages = dsaPages.filter((page) => page.kind === 'reference')
export const dsaDayPager = dsaPages.filter((page) => page.kind === 'overview' || page.kind === 'day')

export const dsaDay1to6Blocks = [
  { id: 'recall', label: 'Recall or diagnostic', minutes: 15 },
  { id: 'lesson', label: 'Guided lesson', minutes: 50 },
  { id: 'compare', label: 'JS comparison and dry run', minutes: 25 },
  { id: 'drills', label: 'Python drills', minutes: 35 },
  { id: 'ai-lab', label: 'AI lab', minutes: 30 },
  { id: 'dsa', label: 'DSA practice', minutes: 60 },
  { id: 'self-check', label: 'Self-check', minutes: 10 },
] as const

export const dsaDay7Blocks = [
  { id: 'recall', label: 'Recall', minutes: 15 },
  { id: 'decoder', label: 'Snippet decoding', minutes: 35 },
  { id: 'capstone', label: 'Scaffolded capstone', minutes: 75 },
  { id: 'mock', label: 'Mock interview', minutes: 80 },
  { id: 'scoring', label: 'Scoring and revision', minutes: 20 },
] as const

export const dsaScoreWeights = {
  semantics: 15,
  collections: 15,
  a13: 20,
  p25: 5,
  p26: 8,
  p27: 6,
  p28: 6,
  a14: 25,
  total: 100,
  target: 80,
} as const

export const dsaSemanticsCheckpoints = [
  { id: 'sem-1', day: 1, label: 'Predict and/or short-circuit return values and [] truthiness', href: `${dsaPath}/day-1#predict` },
  { id: 'sem-2', day: 1, label: 'Explain == versus is and aliasing of a list', href: `${dsaPath}/day-1#aliasing` },
  { id: 'sem-3', day: 3, label: 'Rewrite a ranking function without mutating the input', href: `${dsaPath}/day-3#exit` },
  { id: 'sem-4', day: 4, label: 'Explain instance identity, a decorator and a pipe without LangChain', href: `${dsaPath}/day-4#exit` },
  { id: 'sem-5', day: 5, label: 'Explain row-normalization shapes and prefix counts starting at {0: 1}', href: `${dsaPath}/day-5#exit` },
] as const

export const dsaCollectionCheckpoints = [
  { id: 'col-1', day: 2, label: 'Justify lookup-before-insert in Two Sum', href: `${dsaPath}/day-2#exit` },
  { id: 'col-2', day: 2, label: 'Repair a shared-row matrix', href: `${dsaPath}/day-2#shared-rows` },
  { id: 'col-3', day: 3, label: 'Build a dict comprehension and trace a skipped row', href: `${dsaPath}/day-3#model-lesson` },
  { id: 'col-4', day: 5, label: 'Rank vectors by cosine similarity with a stated tie order', href: `${dsaPath}/practice#A10` },
  { id: 'col-5', day: 6, label: 'Choose stack, queue or heap and justify time and space', href: `${dsaPath}/day-6#exit` },
] as const

export function getDsaPage(slug: string) {
  return dsaPages.find((page) => page.slug === slug) ?? null
}

export function getDsaNeighbors(path: string) {
  const dayIndex = dsaDayPager.findIndex((page) => page.path === path)
  if (dayIndex >= 0) {
    return {
      prev: dayIndex > 0 ? dsaDayPager[dayIndex - 1] : null,
      next: dayIndex < dsaDayPager.length - 1 ? dsaDayPager[dayIndex + 1] : null,
    }
  }
  const refIndex = dsaReferencePages.findIndex((page) => page.path === path)
  if (refIndex >= 0) {
    return {
      prev: refIndex > 0 ? dsaReferencePages[refIndex - 1] : dsaDayPager[dsaDayPager.length - 1],
      next: refIndex < dsaReferencePages.length - 1 ? dsaReferencePages[refIndex + 1] : null,
    }
  }
  return { prev: null, next: null }
}

export function dsaExerciseIds() {
  return [
    'A01', 'A02', 'P01', 'P02', 'P03', 'P04',
    'A03', 'A04', 'P05', 'P06', 'P07', 'P08',
    'A05', 'A06', 'P09', 'P10', 'P11', 'P12',
    'A07', 'A08', 'P13', 'P14', 'P15', 'P16',
    'A09', 'A10', 'P17', 'P18', 'P19', 'P20',
    'A11', 'A12', 'P21', 'P22', 'P23', 'P24',
    'A13', 'A14', 'P25', 'P26', 'P27', 'P28',
  ]
}
