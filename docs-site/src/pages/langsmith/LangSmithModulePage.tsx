import { ChapterPager, DocHero, DocPager } from '../../components/DocPrimitives'
import { Callout } from '../../components/Callout'
import { MarkdownRenderer } from '../../components/MarkdownRenderer'
import { getLangSmithModuleMarkdown, langsmithModules } from '../../lib/langsmith'

export function LangSmithModulePage({ moduleId }: { moduleId: string }) {
  const mod = langsmithModules.find((item) => item.id === moduleId)
  if (!mod) return null

  return (
    <>
      <DocHero
        kicker={`LangSmith · ${mod.kicker}`}
        title={mod.title}
        subtitle={mod.description}
        toc={mod.chapters}
      />
      <Callout type="info" title="Chapter navigation">
        <p>
          Use the pills above or the sidebar chapter list to jump. Offline labs live in
          examples/langsmith. Optional tracing uploads and provider calls are labeled and are not
          required for the default tests.
        </p>
      </Callout>
      <MarkdownRenderer
        markdown={getLangSmithModuleMarkdown(moduleId)}
        hideFirstH1
        afterChapter={moduleId === 'U' ? (id) => id === 'ch-84' && <ChapterPager chapterId={id} /> : undefined}
      />
      <DocPager path={mod.path} />
    </>
  )
}

export function LangSmithFoundations() {
  return <LangSmithModulePage moduleId="P" />
}
export function LangSmithTracing() {
  return <LangSmithModulePage moduleId="Q" />
}
export function LangSmithEvaluation() {
  return <LangSmithModulePage moduleId="R" />
}
export function LangSmithIntegrations() {
  return <LangSmithModulePage moduleId="S" />
}
export function LangSmithMemory() {
  return <LangSmithModulePage moduleId="T" />
}
export function LangSmithProjects() {
  return <LangSmithModulePage moduleId="U" />
}
