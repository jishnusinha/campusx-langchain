import { DocHero, DocPager } from '../../components/DocPrimitives'
import { Callout } from '../../components/Callout'
import { MarkdownRenderer } from '../../components/MarkdownRenderer'
import { getLangGraphModuleMarkdown, langgraphModules } from '../../lib/langgraph'

export function LangGraphModulePage({ moduleId }: { moduleId: string }) {
  const mod = langgraphModules.find((item) => item.id === moduleId)
  if (!mod) return null

  return (
    <>
      <DocHero
        kicker={`LangGraph · ${mod.kicker}`}
        title={mod.title}
        subtitle={mod.description}
        toc={mod.chapters}
      />
      <Callout type="info" title="Chapter navigation">
        <p>
          Use the pills above or the sidebar chapter list to jump. Offline labs live in
          examples/langgraph. Optional provider examples are labeled and are not required for the
          default tests.
        </p>
      </Callout>
      <MarkdownRenderer markdown={getLangGraphModuleMarkdown(moduleId)} hideFirstH1 />
      <DocPager path={mod.path} />
    </>
  )
}

export function LangGraphFoundations() {
  return <LangGraphModulePage moduleId="H" />
}
export function LangGraphWorkflows() {
  return <LangGraphModulePage moduleId="I" />
}
export function LangGraphPersistence() {
  return <LangGraphModulePage moduleId="J" />
}
export function LangGraphChat() {
  return <LangGraphModulePage moduleId="K" />
}
export function LangGraphAgents() {
  return <LangGraphModulePage moduleId="L" />
}
export function LangGraphRagMemory() {
  return <LangGraphModulePage moduleId="M" />
}
export function LangGraphQuality() {
  return <LangGraphModulePage moduleId="N" />
}
export function LangGraphProduction() {
  return <LangGraphModulePage moduleId="O" />
}
