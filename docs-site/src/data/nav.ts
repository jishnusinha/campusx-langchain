export type NavItem = {
  id: string
  path: string
  title: string
  short: string
  group: string
  video: string
  description: string
}

export const navItems: NavItem[] = [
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

export const navGroups = [
  'Foundations',
  'Core Building Blocks',
  'Orchestration',
  'RAG Pipeline',
  'RAG Applications',
  'Agents & Tools',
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
