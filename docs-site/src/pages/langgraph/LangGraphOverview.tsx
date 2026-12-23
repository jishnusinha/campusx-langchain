import { Link } from 'react-router-dom'
import { DocHero, DocPager, FeatureGrid } from '../../components/DocPrimitives'
import { FlowDiagram } from '../../components/Diagram'
import { MarkdownRenderer } from '../../components/MarkdownRenderer'
import { getLangGraphOverviewMarkdown, langgraphModules } from '../../lib/langgraph'

export default function LangGraphOverview() {
  return (
    <>
      <DocHero
        kicker="LangGraph Engineering"
        title="From a first graph to durable agent workflows"
        subtitle="A 32-chapter extension after Advanced RAG. Each chapter starts with the mechanism, then the current LangGraph API, then the production constraint. Default labs are offline. GitHub Pages hosts these lessons only."
        toc={[
          { id: 'how-to-use-this-curriculum', label: 'How to use this curriculum' },
          { id: 'source-map-from-the-campusx-langgraph-notes', label: 'Source map' },
          { id: 'lab-setup', label: 'Lab setup' },
          { id: 'langgraph-interview-revision-matrix', label: 'Interview matrix' },
          { id: 'langgraph-glossary', label: 'Glossary' },
          { id: 'langgraph-reading-list-and-official-references', label: 'References' },
        ]}
      />

      <FlowDiagram
        nodes={[
          { label: 'H–I Graphs', tone: 'ink' },
          { label: 'J–K Durable chat', tone: 'accent' },
          { label: 'L–M Agents and RAG', tone: 'warm' },
          { label: 'N–O Quality and capstone', tone: 'accent' },
        ]}
        caption="Eight modules covering chapters 29–60"
      />

      <FeatureGrid
        items={langgraphModules.map((mod) => ({
          title: mod.short,
          body: mod.description,
        }))}
      />

      <div className="topic-grid" style={{ marginBottom: '2rem' }}>
        {langgraphModules.map((mod) => (
          <Link key={mod.path} to={mod.path} className="topic-card">
            <div className="num">{mod.kicker}</div>
            <h3>{mod.title}</h3>
            <p>{mod.description}</p>
          </Link>
        ))}
      </div>

      <MarkdownRenderer markdown={getLangGraphOverviewMarkdown()} hideFirstH1 />
      <p>
        After chapter 60, continue with <Link to="/langsmith">LangSmith and advanced agent engineering</Link> for
        tracing, evaluation, memory and corrective RAG.
      </p>
      <DocPager path="/langgraph" />
    </>
  )
}
