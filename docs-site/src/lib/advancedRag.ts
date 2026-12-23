import { curriculum } from './curriculum'

const raw = curriculum.ragMarkdown

export type AdvancedModule = {
  id: string
  path: string
  title: string
  short: string
  kicker: string
  description: string
  chapters: { id: string; label: string }[]
}

export const advancedModules: AdvancedModule[] = [
  {
    id: 'A',
    path: '/advanced-rag/fundamentals',
    title: 'Module A — Fundamentals and diagnosis',
    short: 'A · Fundamentals',
    kicker: 'Chapters 1–2',
    description: 'Why naive RAG fails, a shared lab corpus, and a measured baseline.',
    chapters: [
      { id: 'ch-1', label: '1. Why naive RAG is not enough' },
      { id: 'ch-2', label: '2. Shared lab: reproduce the baseline' },
    ],
  },
  {
    id: 'B',
    path: '/advanced-rag/indexing',
    title: 'Module B — Advanced indexing and chunking',
    short: 'B · Indexing',
    kicker: 'Chapters 3–7',
    description: 'Chunking, parent-child, contextual indexing, metadata, RAPTOR and ANN.',
    chapters: [
      { id: 'ch-3', label: '3. Chunking strategies' },
      { id: 'ch-4', label: '4. Parent-child retrieval' },
      { id: 'ch-5', label: '5. Contextual retrieval & late chunking' },
      { id: 'ch-6', label: '6. Metadata, self-query and ANN' },
      { id: 'ch-7', label: '7. Hierarchical retrieval and RAPTOR' },
    ],
  },
  {
    id: 'C',
    path: '/advanced-rag/retrieval',
    title: 'Module C — Retrieval and context optimization',
    short: 'C · Retrieval',
    kicker: 'Chapters 8–11',
    description: 'Sparse/dense/hybrid search, RRF, reranking, ColBERT and compression.',
    chapters: [
      { id: 'ch-8', label: '8. Sparse, dense and hybrid search' },
      { id: 'ch-9', label: '9. RRF, fusion and MMR' },
      { id: 'ch-10', label: '10. Cross-encoder reranking and ColBERT' },
      { id: 'ch-11', label: '11. Compression and lost-in-the-middle' },
    ],
  },
  {
    id: 'D',
    path: '/advanced-rag/query',
    title: 'Module D — Query transformation',
    short: 'D · Query',
    kicker: 'Chapters 12–15',
    description: 'Rewriting, multi-query, RAG-Fusion, HyDE, decomposition and routing.',
    chapters: [
      { id: 'ch-12', label: '12. Rewriting and step-back prompting' },
      { id: 'ch-13', label: '13. Multi-query and RAG-Fusion' },
      { id: 'ch-14', label: '14. HyDE' },
      { id: 'ch-15', label: '15. Decomposition, multi-hop and routing' },
    ],
  },
  {
    id: 'E',
    path: '/advanced-rag/intelligent',
    title: 'Module E — Intelligent, feedback-driven RAG',
    short: 'E · Intelligent',
    kicker: 'Chapters 16–21',
    description: 'Adaptive, corrective, Self-RAG, agentic LangGraph, conversational and GraphRAG.',
    chapters: [
      { id: 'ch-16', label: '16. Adaptive RAG' },
      { id: 'ch-17', label: '17. Corrective RAG' },
      { id: 'ch-18', label: '18. Self-RAG' },
      { id: 'ch-19', label: '19. Agentic RAG and LangGraph' },
      { id: 'ch-20', label: '20. Conversational RAG' },
      { id: 'ch-21', label: '21. GraphRAG' },
    ],
  },
  {
    id: 'F',
    path: '/advanced-rag/beyond-text',
    title: 'Module F — RAG beyond plain text',
    short: 'F · Beyond text',
    kicker: 'Chapters 22–23',
    description: 'Multimodal PDFs, scanned pages, tables, charts and structured SQL RAG.',
    chapters: [
      { id: 'ch-22', label: '22. Multimodal RAG' },
      { id: 'ch-23', label: '23. Structured-data and SQL RAG' },
    ],
  },
  {
    id: 'G',
    path: '/advanced-rag/production',
    title: 'Module G — Trustworthy production RAG',
    short: 'G · Production',
    kicker: 'Chapters 24–28',
    description: 'Grounding, evaluation, security, observability and the enterprise capstone.',
    chapters: [
      { id: 'ch-24', label: '24. Grounding, citations and abstention' },
      { id: 'ch-25', label: '25. RAG evaluation' },
      { id: 'ch-26', label: '26. Security and permissions' },
      { id: 'ch-27', label: '27. Serving, observability and cost' },
      { id: 'ch-28', label: '28. Capstone — enterprise handbook' },
    ],
  },
]

const MODULE_STARTS = [
  '# Module A — Fundamentals and diagnosis',
  '# Module B — Advanced indexing and chunking',
  '# Module C — Retrieval and context optimization',
  '# Module D — Query transformation',
  '# Module E — Intelligent, feedback-driven RAG',
  '# Module F — RAG beyond plain text',
  '# Module G — Trustworthy production RAG',
]

const APPENDIX_START = '## Interview revision matrix'

function splitAt(source: string, marker: string) {
  const index = source.indexOf(marker)
  if (index < 0) throw new Error(`Missing curriculum marker: ${marker}`)
  return index
}

export function getOverviewMarkdown() {
  const start = splitAt(raw, '# Module A')
  const appendix = splitAt(raw, APPENDIX_START)
  return `${raw.slice(0, start).trim()}\n\n${raw.slice(appendix).trim()}`
}

export function getModuleMarkdown(moduleId: string) {
  const index = advancedModules.findIndex((mod) => mod.id === moduleId)
  if (index < 0) throw new Error(`Unknown module ${moduleId}`)
  const start = splitAt(raw, MODULE_STARTS[index])
  const end =
    index < MODULE_STARTS.length - 1
      ? splitAt(raw, MODULE_STARTS[index + 1])
      : splitAt(raw, APPENDIX_START)
  return raw.slice(start, end).trim()
}

export function countChapters(markdown: string) {
  return (markdown.match(/^## \d+\. /gm) ?? []).map((line) =>
    Number(line.replace('## ', '').split('.')[0]),
  )
}
