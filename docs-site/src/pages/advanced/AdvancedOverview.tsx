import { Link } from 'react-router-dom'
import { DocHero, DocPager, FeatureGrid } from '../../components/DocPrimitives'
import { FlowDiagram } from '../../components/Diagram'
import { MarkdownRenderer } from '../../components/MarkdownRenderer'
import { advancedModules, getOverviewMarkdown } from '../../lib/advancedRag'

export default function AdvancedOverview() {
  return (
    <>
      <DocHero
        kicker="Advanced RAG Engineering"
        title="From naive retrieval to production-grade RAG"
        subtitle="A 28-chapter extension for learners who already know embeddings, vector stores, LCEL and basic RAG. Each technique is taught twice: first from scratch in Python, then with industry libraries and search engines. Diagrams, lab code, exercises, interview checks and the enterprise capstone remain below."
        toc={[
          { id: 'curriculum-map', label: 'Curriculum map' },
          { id: 'two-ways-to-learn-every-technique', label: 'Two learning approaches' },
          { id: 'interview-revision-matrix', label: 'Interview matrix' },
          { id: 'industry-tool-selection-guide', label: 'Tool selection guide' },
          { id: 'reading-list-and-official-references', label: 'References' },
        ]}
      />

      <FlowDiagram
        nodes={[
          { label: 'A–B Index & diagnose', tone: 'ink' },
          { label: 'C–D Retrieve & query', tone: 'accent' },
          { label: 'E Feedback loops', tone: 'warm' },
          { label: 'F–G Production', tone: 'accent' },
        ]}
        caption="Seven modules covering all 28 chapters"
      />

      <FeatureGrid
        items={advancedModules.map((mod) => ({
          title: mod.short,
          body: mod.description,
        }))}
      />

      <div className="topic-grid" style={{ marginBottom: '2rem' }}>
        {advancedModules.map((mod) => (
          <Link key={mod.path} to={mod.path} className="topic-card">
            <div className="num">{mod.kicker}</div>
            <h3>{mod.title}</h3>
            <p>{mod.description}</p>
          </Link>
        ))}
      </div>

      <MarkdownRenderer markdown={getOverviewMarkdown()} hideFirstH1 />
      <p>
        After chapter 28, continue with <Link to="/langgraph">LangGraph Engineering</Link> for stateful
        orchestration, checkpoints and durable approvals. Retrieval quality remains the subject of this RAG curriculum.
        After chapter 60, <Link to="/langsmith">LangSmith and advanced agent engineering</Link> covers tracing, evaluation and corrective retrieval.
      </p>
      <DocPager path="/advanced-rag" />
    </>
  )
}
