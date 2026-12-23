import { Link } from 'react-router-dom'
import { DocHero, DocPager } from '../../components/DocPrimitives'
import { MarkdownRenderer } from '../../components/MarkdownRenderer'
import {
  getLlmEvalsOverview,
  llmEvalsChapterCount,
  llmEvalsDescription,
  llmEvalsModules,
  llmEvalsPath,
  llmEvalsTitle,
} from '../../lib/llmEvals'

export default function LLMEvalsOverview() {
  const { markdown, toc } = getLlmEvalsOverview()

  return (
    <>
      <DocHero
        kicker={`${llmEvalsChapterCount} chapters · Modules V–AA`}
        title={`${llmEvalsTitle} — From First Test to Production Release`}
        subtitle={llmEvalsDescription}
        toc={toc}
      />
      <div className="topic-grid" style={{ marginBottom: '2rem' }}>
        {llmEvalsModules.map((mod) => (
          <Link key={mod.path} to={mod.path} className="topic-card">
            <div className="num">{mod.kicker}</div>
            <h3>{mod.title}</h3>
            <p>{mod.description}</p>
          </Link>
        ))}
      </div>
      <MarkdownRenderer markdown={markdown} hideFirstH1 />
      <DocPager path={llmEvalsPath} />
    </>
  )
}
