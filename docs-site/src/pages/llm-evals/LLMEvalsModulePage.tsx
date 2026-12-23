import { Callout } from '../../components/Callout'
import { ChapterPager, DocHero, DocPager } from '../../components/DocPrimitives'
import { MarkdownRenderer } from '../../components/MarkdownRenderer'
import { getLlmEvalsModuleMarkdown, llmEvalsModules } from '../../lib/llmEvals'

export function LLMEvalsModulePage({ moduleId }: { moduleId: string }) {
  const mod = llmEvalsModules.find((item) => item.id === moduleId)
  if (!mod) return null

  return (
    <>
      <DocHero
        kicker={`LLM Evals · ${mod.kicker}`}
        title={mod.title}
        subtitle={mod.description}
        toc={mod.chapters}
      />
      <Callout type="info" title="Chapter navigation">
        <p>Jump to a chapter from the sidebar or the links above. The companion labs live in <code>examples/llm-evals</code> and run offline by default.</p>
      </Callout>
      <MarkdownRenderer
        markdown={getLlmEvalsModuleMarkdown(moduleId)}
        hideFirstH1
        scopeChapterHeadings
        afterChapter={(id) => <ChapterPager chapterId={id} />}
      />
      <DocPager path={mod.path} />
    </>
  )
}
