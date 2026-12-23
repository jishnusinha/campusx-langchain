import { curriculum } from './curriculum'

export type LangGraphModule = {
  id: string
  path: string
  title: string
  short: string
  kicker: string
  description: string
  chapters: { id: string; label: string }[]
}

export const langgraphModules: LangGraphModule[] = [
  {
    id: 'H',
    path: '/langgraph/foundations',
    title: 'Module H — Graph foundations',
    short: 'H · Foundations',
    kicker: 'Chapters 29–32',
    description: 'Why LangGraph exists, first graphs, state schemas, reducers and supersteps.',
    chapters: [
      { id: 'ch-29', label: '29. Why LangGraph exists' },
      { id: 'ch-30', label: '30. Environment and first graph' },
      { id: 'ch-31', label: '31. Nodes, edges and schemas' },
      { id: 'ch-32', label: '32. Reducers and supersteps' },
    ],
  },
  {
    id: 'I',
    path: '/langgraph/workflows',
    title: 'Module I — Workflow patterns',
    short: 'I · Workflows',
    kicker: 'Chapters 33–37',
    description: 'Sequential, parallel, conditional, cyclic and dynamic worker graphs.',
    chapters: [
      { id: 'ch-33', label: '33. Sequential workflows' },
      { id: 'ch-34', label: '34. Parallel fan-out and fan-in' },
      { id: 'ch-35', label: '35. Conditional routing' },
      { id: 'ch-36', label: '36. Evaluator-optimizer loops' },
      { id: 'ch-37', label: '37. Send and Command' },
    ],
  },
  {
    id: 'J',
    path: '/langgraph/persistence',
    title: 'Module J — State, persistence and durable workflows',
    short: 'J · Persistence',
    kicker: 'Chapters 38–42',
    description: 'Messages, checkpoints, time travel, interrupts and fault recovery.',
    chapters: [
      { id: 'ch-38', label: '38. Messages and add_messages' },
      { id: 'ch-39', label: '39. Checkpointers and threads' },
      { id: 'ch-40', label: '40. Time travel and forks' },
      { id: 'ch-41', label: '41. Human approval interrupts' },
      { id: 'ch-42', label: '42. Durable recovery' },
    ],
  },
  {
    id: 'K',
    path: '/langgraph/chat-application',
    title: 'Module K — Chat application engineering',
    short: 'K · Chat apps',
    kicker: 'Chapters 43–46',
    description: 'Streamlit structure, streaming, thread registries and SQLite persistence.',
    chapters: [
      { id: 'ch-43', label: '43. Streamlit backend and UI' },
      { id: 'ch-44', label: '44. Streaming events' },
      { id: 'ch-45', label: '45. Threads, titles and resume' },
      { id: 'ch-46', label: '46. SQLite persistence' },
    ],
  },
  {
    id: 'L',
    path: '/langgraph/agents',
    title: 'Module L — Tools, agents, subgraphs and MCP',
    short: 'L · Agents',
    kicker: 'Chapters 47–50',
    description: 'Tool protocol, bounded agents, subgraphs and allowlisted MCP tools.',
    chapters: [
      { id: 'ch-47', label: '47. Tools and ToolMessage' },
      { id: 'ch-48', label: '48. Bounded tool agents' },
      { id: 'ch-49', label: '49. Subgraphs and handoffs' },
      { id: 'ch-50', label: '50. MCP and allowlists' },
    ],
  },
  {
    id: 'M',
    path: '/langgraph/rag-memory',
    title: 'Module M — LangGraph RAG and memory',
    short: 'M · RAG & memory',
    kicker: 'Chapters 51–54',
    description: 'Authorized RAG graphs, corrective loops, agentic retrieval and stores.',
    chapters: [
      { id: 'ch-51', label: '51. Deterministic RAG graph' },
      { id: 'ch-52', label: '52. Corrective retrieval loops' },
      { id: 'ch-53', label: '53. Agentic multi-hop RAG' },
      { id: 'ch-54', label: '54. Checkpoints versus stores' },
    ],
  },
  {
    id: 'N',
    path: '/langgraph/quality',
    title: 'Module N — Advanced APIs and quality engineering',
    short: 'N · Quality',
    kicker: 'Chapters 55–58',
    description: 'Functional API, async budgets, testing, observability and security.',
    chapters: [
      { id: 'ch-55', label: '55. Graph API vs Functional API' },
      { id: 'ch-56', label: '56. Async and concurrency' },
      { id: 'ch-57', label: '57. Testing graphs' },
      { id: 'ch-58', label: '58. Observability and security' },
    ],
  },
  {
    id: 'O',
    path: '/langgraph/production',
    title: 'Module O — Serving and capstone',
    short: 'O · Production',
    kicker: 'Chapters 59–60',
    description: 'Local serving, thread authorization and the handbook capstone.',
    chapters: [
      { id: 'ch-59', label: '59. Serving and lifecycle' },
      { id: 'ch-60', label: '60. Handbook assistant capstone' },
    ],
  },
]

const MODULE_STARTS = [
  '# LangGraph Module H — Graph foundations',
  '# LangGraph Module I — Workflow patterns',
  '# LangGraph Module J — State, persistence and durable workflows',
  '# LangGraph Module K — Conversational application engineering',
  '# LangGraph Module L — Tools, agents, subgraphs and MCP',
  '# LangGraph Module M — LangGraph RAG and memory',
  '# LangGraph Module N — Advanced APIs and quality engineering',
  '# LangGraph Module O — Serving and capstone',
]

const APPENDIX_START = '## LangGraph interview revision matrix'

function splitAt(source: string, marker: string) {
  const index = source.indexOf(marker)
  if (index < 0) throw new Error(`Missing LangGraph marker: ${marker}`)
  return index
}

export function getLangGraphOverviewMarkdown() {
  const source = curriculum.langgraphMarkdown
  const start = splitAt(source, '# LangGraph Module H')
  const appendix = splitAt(source, APPENDIX_START)
  return `${source.slice(0, start).trim()}\n\n${source.slice(appendix).trim()}`
}

export function getLangGraphModuleMarkdown(moduleId: string) {
  const source = curriculum.langgraphMarkdown
  const index = langgraphModules.findIndex((mod) => mod.id === moduleId)
  if (index < 0) throw new Error(`Unknown LangGraph module ${moduleId}`)
  const start = splitAt(source, MODULE_STARTS[index])
  const end =
    index < MODULE_STARTS.length - 1
      ? splitAt(source, MODULE_STARTS[index + 1])
      : splitAt(source, APPENDIX_START)
  return source.slice(start, end).trim()
}
