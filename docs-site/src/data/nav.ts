import { llmEvalsDescription, llmEvalsModules, llmEvalsPath, llmEvalsTitle } from '../lib/llmEvals'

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

export const langgraphNavItems: NavItem[] = [
  {
    id: 'LG',
    path: '/langgraph',
    title: 'LangGraph Engineering overview',
    short: 'LangGraph overview',
    group: 'LangGraph Engineering',
    video: 'Ch. 29–60',
    description: 'Stateful graphs, durable workflows, chat apps, agents, RAG memory and a local capstone.',
  },
  {
    id: 'H',
    path: '/langgraph/foundations',
    title: 'Module H — Graph foundations',
    short: 'H · Foundations',
    group: 'LangGraph Engineering',
    video: 'Ch. 29–32',
    description: 'Why graphs exist, first StateGraph, schemas, reducers and supersteps.',
    chapters: [
      { id: 'ch-29', label: '29. Why LangGraph exists' },
      { id: 'ch-30', label: '30. First graph' },
      { id: 'ch-31', label: '31. Schemas and updates' },
      { id: 'ch-32', label: '32. Reducers' },
    ],
  },
  {
    id: 'I',
    path: '/langgraph/workflows',
    title: 'Module I — Workflow patterns',
    short: 'I · Workflows',
    group: 'LangGraph Engineering',
    video: 'Ch. 33–37',
    description: 'Sequential, parallel, conditional, cyclic and dynamic worker graphs.',
    chapters: [
      { id: 'ch-33', label: '33. Sequential' },
      { id: 'ch-34', label: '34. Parallel' },
      { id: 'ch-35', label: '35. Conditional' },
      { id: 'ch-36', label: '36. Iterative' },
      { id: 'ch-37', label: '37. Send and Command' },
    ],
  },
  {
    id: 'J',
    path: '/langgraph/persistence',
    title: 'Module J — Persistence and durable workflows',
    short: 'J · Persistence',
    group: 'LangGraph Engineering',
    video: 'Ch. 38–42',
    description: 'Messages, checkpoints, time travel, interrupts and retries.',
    chapters: [
      { id: 'ch-38', label: '38. Messages' },
      { id: 'ch-39', label: '39. Threads' },
      { id: 'ch-40', label: '40. Time travel' },
      { id: 'ch-41', label: '41. Interrupts' },
      { id: 'ch-42', label: '42. Recovery' },
    ],
  },
  {
    id: 'K',
    path: '/langgraph/chat-application',
    title: 'Module K — Chat application',
    short: 'K · Chat apps',
    group: 'LangGraph Engineering',
    video: 'Ch. 43–46',
    description: 'Streamlit structure, streaming, thread registries and SQLite.',
    chapters: [
      { id: 'ch-43', label: '43. Streamlit' },
      { id: 'ch-44', label: '44. Streaming' },
      { id: 'ch-45', label: '45. Resume chat' },
      { id: 'ch-46', label: '46. SQLite' },
    ],
  },
  {
    id: 'L',
    path: '/langgraph/agents',
    title: 'Module L — Tools, agents, subgraphs and MCP',
    short: 'L · Agents',
    group: 'LangGraph Engineering',
    video: 'Ch. 47–50',
    description: 'Tools, bounded agents, subgraphs and allowlisted MCP tools.',
    chapters: [
      { id: 'ch-47', label: '47. Tools' },
      { id: 'ch-48', label: '48. Tool agents' },
      { id: 'ch-49', label: '49. Subgraphs' },
      { id: 'ch-50', label: '50. MCP' },
    ],
  },
  {
    id: 'M',
    path: '/langgraph/rag-memory',
    title: 'Module M — RAG and memory',
    short: 'M · RAG & memory',
    group: 'LangGraph Engineering',
    video: 'Ch. 51–54',
    description: 'Authorized RAG graphs, correction loops, agentic retrieval and stores.',
    chapters: [
      { id: 'ch-51', label: '51. RAG graph' },
      { id: 'ch-52', label: '52. Corrective RAG' },
      { id: 'ch-53', label: '53. Agentic RAG' },
      { id: 'ch-54', label: '54. Memory stores' },
    ],
  },
  {
    id: 'N',
    path: '/langgraph/quality',
    title: 'Module N — Quality engineering',
    short: 'N · Quality',
    group: 'LangGraph Engineering',
    video: 'Ch. 55–58',
    description: 'Functional API, async limits, tests, observability and security.',
    chapters: [
      { id: 'ch-55', label: '55. Functional API' },
      { id: 'ch-56', label: '56. Async' },
      { id: 'ch-57', label: '57. Testing' },
      { id: 'ch-58', label: '58. Security' },
    ],
  },
  {
    id: 'O',
    path: '/langgraph/production',
    title: 'Module O — Serving and capstone',
    short: 'O · Production',
    group: 'LangGraph Engineering',
    video: 'Ch. 59–60',
    description: 'Local serving, authorization and the handbook assistant capstone.',
    chapters: [
      { id: 'ch-59', label: '59. Serving' },
      { id: 'ch-60', label: '60. Capstone' },
    ],
  },
]

export const langsmithNavItems: NavItem[] = [
  {
    id: 'LS',
    path: '/langsmith',
    title: 'LangSmith & Advanced Agent Engineering overview',
    short: 'LangSmith overview',
    group: 'LangSmith & Advanced Agent Engineering',
    video: 'Ch. 61–84',
    description: 'Observability, evaluation, tools, memory, planning and corrective RAG.',
  },
  {
    id: 'P',
    path: '/langsmith/foundations',
    title: 'Module P — Observability foundations',
    short: 'P · Foundations',
    group: 'LangSmith & Advanced Agent Engineering',
    video: 'Ch. 61–64',
    description: 'Logs, metrics, traces, setup, trace trees and identifiers.',
    chapters: [
      { id: 'ch-61', label: '61. Why observability' },
      { id: 'ch-62', label: '62. Setup' },
      { id: 'ch-63', label: '63. Trace trees' },
      { id: 'ch-64', label: '64. Identifiers' },
    ],
  },
  {
    id: 'Q',
    path: '/langsmith/tracing',
    title: 'Module Q — Debugging real AI workflows',
    short: 'Q · Tracing',
    group: 'LangSmith & Advanced Agent Engineering',
    video: 'Ch. 65–68',
    description: 'Latency, RAG traces, agent loops and chat thread grouping.',
    chapters: [
      { id: 'ch-65', label: '65. Latency' },
      { id: 'ch-66', label: '66. RAG traces' },
      { id: 'ch-67', label: '67. Agent traces' },
      { id: 'ch-68', label: '68. Chat threads' },
    ],
  },
  {
    id: 'R',
    path: '/langsmith/evaluation',
    title: 'Module R — Evaluation and LLMOps',
    short: 'R · Evaluation',
    group: 'LangSmith & Advanced Agent Engineering',
    video: 'Ch. 69–72',
    description: 'Datasets, evaluators, feedback, prompt versions and monitoring.',
    chapters: [
      { id: 'ch-69', label: '69. Datasets' },
      { id: 'ch-70', label: '70. Evaluators' },
      { id: 'ch-71', label: '71. Feedback' },
      { id: 'ch-72', label: '72. Monitoring' },
    ],
  },
  {
    id: 'S',
    path: '/langsmith/integrations',
    title: 'Module S — Applied agent integrations',
    short: 'S · Integrations',
    group: 'LangSmith & Advanced Agent Engineering',
    video: 'Ch. 73–76',
    description: 'Tools, local MCP, PDF RAG, approval and subgraphs.',
    chapters: [
      { id: 'ch-73', label: '73. Tools' },
      { id: 'ch-74', label: '74. MCP' },
      { id: 'ch-75', label: '75. PDF RAG' },
      { id: 'ch-76', label: '76. Approval' },
    ],
  },
  {
    id: 'T',
    path: '/langsmith/memory',
    title: 'Module T — Memory engineering',
    short: 'T · Memory',
    group: 'LangSmith & Advanced Agent Engineering',
    video: 'Ch. 77–80',
    description: 'Context, durable checkpoints, trimming and long-term stores.',
    chapters: [
      { id: 'ch-77', label: '77. Memory theory' },
      { id: 'ch-78', label: '78. SQLite and Postgres' },
      { id: 'ch-79', label: '79. Trim and summarize' },
      { id: 'ch-80', label: '80. Store' },
    ],
  },
  {
    id: 'U',
    path: '/langsmith/projects',
    title: 'Module U — Projects and corrective RAG',
    short: 'U · Projects',
    group: 'LangSmith & Advanced Agent Engineering',
    video: 'Ch. 81–84',
    description: 'Planning agents, evidence export, CRAG and the release capstone.',
    chapters: [
      { id: 'ch-81', label: '81. Planning' },
      { id: 'ch-82', label: '82. Research export' },
      { id: 'ch-83', label: '83. CRAG' },
      { id: 'ch-84', label: '84. Capstone' },
    ],
  },
]

export const llmEvalsNavItems: NavItem[] = [
  {
    id: 'LE',
    path: llmEvalsPath,
    title: `${llmEvalsTitle} overview`,
    short: 'LLM Evals overview',
    group: llmEvalsTitle,
    video: 'Ch. 85–112',
    description: llmEvalsDescription,
  },
  ...llmEvalsModules.map((mod) => ({
    id: mod.id,
    path: mod.path,
    title: mod.title,
    short: mod.short,
    group: llmEvalsTitle,
    video: mod.kicker,
    description: mod.description,
    chapters: mod.chapters,
  })),
]

export const navItems: NavItem[] = [
  ...campusNavItems,
  ...advancedNavItems,
  ...langgraphNavItems,
  ...langsmithNavItems,
  ...llmEvalsNavItems,
]

export const navGroups = [
  'Foundations',
  'Core Building Blocks',
  'Orchestration',
  'RAG Pipeline',
  'RAG Applications',
  'Agents & Tools',
  'Advanced RAG Engineering',
  'LangGraph Engineering',
  'LangSmith & Advanced Agent Engineering',
  llmEvalsTitle,
] as const

const numberedChapters = navItems.flatMap((item) =>
  (item.chapters ?? []).map((chapter) => ({ ...chapter, path: item.path })),
)

export const lessonCounts = {
  foundations: campusNavItems.length,
  numberedChapters: numberedChapters.length,
  total: campusNavItems.length + numberedChapters.length,
}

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

export function getChapterNeighbors(chapterId: string) {
  const index = numberedChapters.findIndex(({ id }) => id === chapterId)
  return {
    prev: index > 0 ? numberedChapters[index - 1] : null,
    next: index >= 0 ? numberedChapters[index + 1] ?? null : null,
  }
}
