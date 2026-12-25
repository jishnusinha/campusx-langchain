import { Navigate, Route, Routes } from 'react-router-dom'
import { Layout } from './components/Layout'
import Home from './pages/Home'
import Introduction from './pages/Introduction'
import Components from './pages/Components'
import Models from './pages/Models'
import Prompts from './pages/Prompts'
import StructuredOutput from './pages/StructuredOutput'
import OutputParsers from './pages/OutputParsers'
import Chains from './pages/Chains'
import Runnables from './pages/Runnables'
import DocumentLoaders from './pages/DocumentLoaders'
import TextSplitters from './pages/TextSplitters'
import VectorStores from './pages/VectorStores'
import Retrievers from './pages/Retrievers'
import RagTheory from './pages/RagTheory'
import RagProject from './pages/RagProject'
import Tools from './pages/Tools'
import ToolCalling from './pages/ToolCalling'
import Agents from './pages/Agents'
import AdvancedOverview from './pages/advanced/AdvancedOverview'
import {
  AdvancedBeyondText,
  AdvancedFundamentals,
  AdvancedIndexing,
  AdvancedIntelligent,
  AdvancedProduction,
  AdvancedQuery,
  AdvancedRetrieval,
} from './pages/advanced/AdvancedModulePage'
import LangGraphOverview from './pages/langgraph/LangGraphOverview'
import {
  LangGraphAgents,
  LangGraphChat,
  LangGraphFoundations,
  LangGraphPersistence,
  LangGraphProduction,
  LangGraphQuality,
  LangGraphRagMemory,
  LangGraphWorkflows,
} from './pages/langgraph/LangGraphModulePage'
import LangSmithOverview from './pages/langsmith/LangSmithOverview'
import {
  LangSmithEvaluation,
  LangSmithFoundations,
  LangSmithIntegrations,
  LangSmithMemory,
  LangSmithProjects,
  LangSmithTracing,
} from './pages/langsmith/LangSmithModulePage'
import LLMEvalsOverview from './pages/llm-evals/LLMEvalsOverview'
import { LLMEvalsModulePage } from './pages/llm-evals/LLMEvalsModulePage'
import { llmEvalsModules, llmEvalsPath } from './lib/llmEvals'
import {
  SyntaxGuideAll,
  SyntaxGuideCategory,
  SyntaxGuideInterview,
  SyntaxGuideOverview,
} from './pages/syntax/SyntaxGuidePages'
import DsaOverview from './pages/dsa/DsaOverview'
import DsaSlugPage from './pages/dsa/DsaSlugPage'
import PythonRefresherOverview from './pages/python-refresher/PythonRefresherOverview'
import PythonRefresherLessonPage from './pages/python-refresher/PythonRefresherLessonPage'

export default function App() {
  return (
    <Routes>
      <Route element={<Layout />}>
        <Route index element={<Home />} />
        <Route path="python-refresher" element={<PythonRefresherOverview />} />
        <Route path="python-refresher/:lessonSlug" element={<PythonRefresherLessonPage />} />
        <Route path="introduction" element={<Introduction />} />
        <Route path="components" element={<Components />} />
        <Route path="models" element={<Models />} />
        <Route path="prompts" element={<Prompts />} />
        <Route path="structured-output" element={<StructuredOutput />} />
        <Route path="output-parsers" element={<OutputParsers />} />
        <Route path="chains" element={<Chains />} />
        <Route path="runnables" element={<Runnables />} />
        <Route path="document-loaders" element={<DocumentLoaders />} />
        <Route path="text-splitters" element={<TextSplitters />} />
        <Route path="vector-stores" element={<VectorStores />} />
        <Route path="retrievers" element={<Retrievers />} />
        <Route path="rag" element={<RagTheory />} />
        <Route path="rag-project" element={<RagProject />} />
        <Route path="tools" element={<Tools />} />
        <Route path="tool-calling" element={<ToolCalling />} />
        <Route path="agents" element={<Agents />} />
        <Route path="advanced-rag" element={<AdvancedOverview />} />
        <Route path="advanced-rag/fundamentals" element={<AdvancedFundamentals />} />
        <Route path="advanced-rag/indexing" element={<AdvancedIndexing />} />
        <Route path="advanced-rag/retrieval" element={<AdvancedRetrieval />} />
        <Route path="advanced-rag/query" element={<AdvancedQuery />} />
        <Route path="advanced-rag/intelligent" element={<AdvancedIntelligent />} />
        <Route path="advanced-rag/beyond-text" element={<AdvancedBeyondText />} />
        <Route path="advanced-rag/production" element={<AdvancedProduction />} />
        <Route path="langgraph" element={<LangGraphOverview />} />
        <Route path="langgraph/foundations" element={<LangGraphFoundations />} />
        <Route path="langgraph/workflows" element={<LangGraphWorkflows />} />
        <Route path="langgraph/persistence" element={<LangGraphPersistence />} />
        <Route path="langgraph/chat-application" element={<LangGraphChat />} />
        <Route path="langgraph/agents" element={<LangGraphAgents />} />
        <Route path="langgraph/rag-memory" element={<LangGraphRagMemory />} />
        <Route path="langgraph/quality" element={<LangGraphQuality />} />
        <Route path="langgraph/production" element={<LangGraphProduction />} />
        <Route path="langsmith" element={<LangSmithOverview />} />
        <Route path="langsmith/foundations" element={<LangSmithFoundations />} />
        <Route path="langsmith/tracing" element={<LangSmithTracing />} />
        <Route path="langsmith/evaluation" element={<LangSmithEvaluation />} />
        <Route path="langsmith/integrations" element={<LangSmithIntegrations />} />
        <Route path="langsmith/memory" element={<LangSmithMemory />} />
        <Route path="langsmith/projects" element={<LangSmithProjects />} />
        <Route path={llmEvalsPath} element={<LLMEvalsOverview />} />
        {llmEvalsModules.map((mod) => (
          <Route key={mod.id} path={mod.path} element={<LLMEvalsModulePage moduleId={mod.id} />} />
        ))}
        <Route path="dsa-with-python" element={<DsaOverview />} />
        <Route path="dsa-with-python/:slug" element={<DsaSlugPage />} />
        <Route path="syntax-guide" element={<SyntaxGuideOverview />} />
        <Route path="syntax-guide/all" element={<SyntaxGuideAll />} />
        <Route path="syntax-guide/interview" element={<SyntaxGuideInterview />} />
        <Route path="syntax-guide/:categoryId" element={<SyntaxGuideCategory />} />
        <Route path="*" element={<Navigate to="/" replace />} />
      </Route>
    </Routes>
  )
}
