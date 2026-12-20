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

export default function App() {
  return (
    <Routes>
      <Route element={<Layout />}>
        <Route index element={<Home />} />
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
        <Route path="*" element={<Navigate to="/" replace />} />
      </Route>
    </Routes>
  )
}
