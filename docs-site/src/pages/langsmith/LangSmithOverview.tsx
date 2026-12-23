import { Link } from 'react-router-dom'
import { DocHero, DocPager, FeatureGrid } from '../../components/DocPrimitives'
import { FlowDiagram } from '../../components/Diagram'
import { MarkdownRenderer } from '../../components/MarkdownRenderer'
import { getLangSmithOverviewMarkdown, langsmithModules } from '../../lib/langsmith'

export default function LangSmithOverview() {
  return (
    <>
      <DocHero
        kicker="LangSmith & Advanced Agent Engineering"
        title="Observe, evaluate and bound agent workflows"
        subtitle="A 24-chapter extension after LangGraph. Default labs are offline. GitHub Pages hosts these lessons only."
        toc={[
          { id: 'how-to-use-this-curriculum', label: 'How to use this curriculum' },
          { id: 'source-map-from-the-campusx-langsmith-notes', label: 'Source map' },
          { id: 'lab-setup', label: 'Lab setup' },
          { id: 'langsmith-interview-revision-matrix', label: 'Interview matrix' },
          { id: 'langsmith-glossary', label: 'Glossary' },
          { id: 'langsmith-reading-list-and-official-references', label: 'References' },
        ]}
      />

      <FlowDiagram
        nodes={[
          { label: 'P–Q Observe', tone: 'ink' },
          { label: 'R Evaluate', tone: 'accent' },
          { label: 'S–T Integrate and remember', tone: 'warm' },
          { label: 'U Projects', tone: 'accent' },
        ]}
        caption="Six modules covering chapters 61–84"
      />

      <FeatureGrid
        items={langsmithModules.map((mod) => ({
          title: mod.short,
          body: mod.description,
        }))}
      />

      <div className="topic-grid" style={{ marginBottom: '2rem' }}>
        {langsmithModules.map((mod) => (
          <Link key={mod.path} to={mod.path} className="topic-card">
            <div className="num">{mod.kicker}</div>
            <h3>{mod.title}</h3>
            <p>{mod.description}</p>
          </Link>
        ))}
      </div>

      <MarkdownRenderer markdown={getLangSmithOverviewMarkdown()} hideFirstH1 />
      <DocPager path="/langsmith" />
    </>
  )
}
