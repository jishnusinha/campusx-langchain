export type NavChapter = { id: string; label: string }

export type NavItem = {
  id: string
  path: string
  title: string
  short: string
  group: string
  video: string
  description: string
  chapters?: NavChapter[]
}

export const campusNavItems: NavItem[] = [
  {
    id: '01',
    path: '/introduction',
    title: 'Introduction to LangChain',
    short: 'Introduction',
    group: 'Foundations',
    video: 'Video 1',
    description: 'Why LangChain exists, Chat-with-PDF system design, and the orchestration problem.',
  },
  {
    id: '02',
    path: '/components',
    title: 'Six Core Components',
    short: 'Components',
    group: 'Foundations',
    video: 'Video 2',
    description: 'Models, Prompts, Chains, Indexes, Memory, and Agents — the mental map.',
  },
  {
    id: '03',
    path: '/models',
    title: 'Models',
    short: 'Models',
    group: 'Core Building Blocks',
    video: 'Video 3',
    description: 'LLMs vs Chat Models, OpenAI/Anthropic/Gemini, Hugging Face, and embeddings.',
  },
  {
    id: '04',
    path: '/prompts',
    title: 'Prompts',
    short: 'Prompts',
    group: 'Core Building Blocks',
    video: 'Video 4',
    description: 'Static vs dynamic prompts, PromptTemplate, messages, and ChatPromptTemplate.',
  },
  {
    id: '05',
    path: '/structured-output',
    title: 'Structured Output',
    short: 'Structured Output',
    group: 'Core Building Blocks',
    video: 'Video 5',
    description: 'TypedDict, Pydantic, and JSON Schema with with_structured_output().',
  },
  {
    id: '06',
    path: '/output-parsers',
    title: 'Output Parsers',
    short: 'Output Parsers',
    group: 'Core Building Blocks',
    video: 'Video 6',
    description: 'Str, JSON, Structured, and Pydantic parsers when native structured output is unavailable.',
  },
  {
    id: '07',
    path: '/chains',
    title: 'Chains',
    short: 'Chains',
    group: 'Orchestration',
    video: 'Video 7',
    description: 'Simple, sequential, parallel, and conditional chains with LCEL piping.',
  },
  {
    id: '08',
    path: '/runnables',
    title: 'Runnables (Deep Dive)',
    short: 'Runnables',
    group: 'Orchestration',
    video: 'Videos 8–9',
    description: 'Why runnables exist, five primitives, and LangChain Expression Language.',
  },
  {
    id: '09',
    path: '/document-loaders',
    title: 'Document Loaders',
    short: 'Document Loaders',
    group: 'RAG Pipeline',
    video: 'Video 10',
    description: 'Text, PDF, directory, web, and CSV loaders — feeding knowledge into your app.',
  },
  {
    id: '10',
    path: '/text-splitters',
    title: 'Text Splitters',
    short: 'Text Splitters',
    group: 'RAG Pipeline',
    video: 'Video 11',
    description: 'Length, structure, document, and semantic chunking strategies.',
  },
  {
    id: '11',
    path: '/vector-stores',
    title: 'Vector Stores',
    short: 'Vector Stores',
    group: 'RAG Pipeline',
    video: 'Video 12',
    description: 'Embeddings storage, similarity search, and Chroma in practice.',
  },
  {
    id: '12',
    path: '/retrievers',
    title: 'Retrievers',
    short: 'Retrievers',
    group: 'RAG Pipeline',
    video: 'Video 13',
    description: 'VectorStore, MMR, Multi-Query, and compression retrievers.',
  },
  {
    id: '13',
    path: '/rag',
    title: 'RAG Theory & Architecture',
    short: 'RAG Theory',
    group: 'RAG Applications',
    video: 'Video 14',
    description: 'LLM limits, fine-tuning vs RAG, and the four-step architecture.',
  },
  {
    id: '14',
    path: '/rag-project',
    title: 'RAG Project: YouTube Chat',
    short: 'RAG Project',
    group: 'RAG Applications',
    video: 'Video 15',
    description: 'End-to-end RAG app with LCEL, plus production improvement ideas.',
  },
  {
    id: '15',
    path: '/tools',
    title: 'Tools',
    short: 'Tools',
    group: 'Agents & Tools',
    video: 'Video 16',
    description: 'Built-in tools, custom tools, three creation patterns, and toolkits.',
  },
  {
    id: '16',
    path: '/tool-calling',
    title: 'Tool Calling',
    short: 'Tool Calling',
    group: 'Agents & Tools',
    video: 'Video 17',
    description: 'Binding, calling, executing tools, and a live currency conversion app.',
  },
  {
    id: '17',
    path: '/agents',
    title: 'AI Agents',
    short: 'AI Agents',
    group: 'Agents & Tools',
    video: 'Video 18',
    description: 'ReAct pattern, Agent vs AgentExecutor, and the path to LangGraph.',
  },
]

export const advancedNavItems: NavItem[] = [
  {
    id: 'AR',
    path: '/advanced-rag',
    title: 'Advanced RAG Overview',
    short: 'Overview',
    group: 'Advanced RAG Engineering',
    video: '28 chapters',
    description: 'Curriculum map, interview matrix, and how to use the advanced RAG lab.',
  },
  {
    id: 'A',
    path: '/advanced-rag/fundamentals',
    title: 'Module A — Fundamentals and diagnosis',
    short: 'A · Fundamentals',
    group: 'Advanced RAG Engineering',
    video: 'Ch. 1–2',
    description: 'Naive RAG failures, shared lab corpus, and a measured baseline.',
    chapters: [
      { id: 'ch-1', label: '1. Why naive RAG is not enough' },
      { id: 'ch-2', label: '2. Shared lab baseline' },
    ],
  },
  {
    id: 'B',
    path: '/advanced-rag/indexing',
    title: 'Module B — Indexing and chunking',
    short: 'B · Indexing',
    group: 'Advanced RAG Engineering',
    video: 'Ch. 3–7',
    description: 'Chunking, parent-child, contextual indexing, metadata, RAPTOR and ANN.',
    chapters: [
      { id: 'ch-3', label: '3. Chunking strategies' },
      { id: 'ch-4', label: '4. Parent-child retrieval' },
      { id: 'ch-5', label: '5. Contextual & late chunking' },
      { id: 'ch-6', label: '6. Metadata, filters and ANN' },
      { id: 'ch-7', label: '7. Hierarchical RAPTOR' },
    ],
  },
  {
    id: 'C',
    path: '/advanced-rag/retrieval',
    title: 'Module C — Retrieval and context',
    short: 'C · Retrieval',
    group: 'Advanced RAG Engineering',
    video: 'Ch. 8–11',
    description: 'Hybrid search, RRF, reranking, ColBERT and context compression.',
    chapters: [
      { id: 'ch-8', label: '8. Sparse, dense, hybrid' },
      { id: 'ch-9', label: '9. RRF, fusion and MMR' },
      { id: 'ch-10', label: '10. Reranking and ColBERT' },
      { id: 'ch-11', label: '11. Compression & budgets' },
    ],
  },
  {
    id: 'D',
    path: '/advanced-rag/query',
    title: 'Module D — Query transformation',
    short: 'D · Query',
    group: 'Advanced RAG Engineering',
    video: 'Ch. 12–15',
    description: 'Rewriting, RAG-Fusion, HyDE, decomposition and routing.',
    chapters: [
      { id: 'ch-12', label: '12. Rewrite and step-back' },
      { id: 'ch-13', label: '13. Multi-query & RAG-Fusion' },
      { id: 'ch-14', label: '14. HyDE' },
      { id: 'ch-15', label: '15. Decomposition & routing' },
    ],
  },
  {
    id: 'E',
    path: '/advanced-rag/intelligent',
    title: 'Module E — Intelligent RAG',
    short: 'E · Intelligent',
    group: 'Advanced RAG Engineering',
    video: 'Ch. 16–21',
    description: 'Adaptive, CRAG, Self-RAG, agentic LangGraph, conversational and GraphRAG.',
    chapters: [
      { id: 'ch-16', label: '16. Adaptive RAG' },
      { id: 'ch-17', label: '17. Corrective RAG' },
      { id: 'ch-18', label: '18. Self-RAG' },
      { id: 'ch-19', label: '19. Agentic RAG / LangGraph' },
      { id: 'ch-20', label: '20. Conversational RAG' },
      { id: 'ch-21', label: '21. GraphRAG' },
    ],
  },
  {
    id: 'F',
    path: '/advanced-rag/beyond-text',
    title: 'Module F — Beyond plain text',
    short: 'F · Beyond text',
    group: 'Advanced RAG Engineering',
    video: 'Ch. 22–23',
    description: 'Multimodal PDFs, tables, charts and structured SQL RAG.',
    chapters: [
      { id: 'ch-22', label: '22. Multimodal RAG' },
      { id: 'ch-23', label: '23. SQL and structured data' },
    ],
  },
  {
    id: 'G',
    path: '/advanced-rag/production',
    title: 'Module G — Production RAG',
    short: 'G · Production',
    group: 'Advanced RAG Engineering',
    video: 'Ch. 24–28',
    description: 'Grounding, evaluation, security, observability and the capstone.',
    chapters: [
      { id: 'ch-24', label: '24. Grounding & citations' },
      { id: 'ch-25', label: '25. Evaluation' },
      { id: 'ch-26', label: '26. Security' },
      { id: 'ch-27', label: '27. Serving & observability' },
      { id: 'ch-28', label: '28. Enterprise capstone' },
    ],
  },
]

export const navItems: NavItem[] = [...campusNavItems, ...advancedNavItems]

export const navGroups = [
  'Foundations',
  'Core Building Blocks',
  'Orchestration',
  'RAG Pipeline',
  'RAG Applications',
  'Agents & Tools',
  'Advanced RAG Engineering',
] as const

export function getItemByPath(path: string) {
  return navItems.find((item) => item.path === path)
}

export function getNeighbors(path: string) {
  const index = navItems.findIndex((item) => item.path === path)
  return {
    prev: index > 0 ? navItems[index - 1] : null,
    next: index >= 0 && index < navItems.length - 1 ? navItems[index + 1] : null,
  }
}
