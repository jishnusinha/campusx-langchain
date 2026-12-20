import { DocHero, DocPager } from '../../components/DocPrimitives'
import { Callout } from '../../components/Callout'
import { MarkdownRenderer } from '../../components/MarkdownRenderer'
import { advancedModules, getModuleMarkdown } from '../../lib/advancedRag'

export function AdvancedModulePage({ moduleId }: { moduleId: string }) {
  const mod = advancedModules.find((item) => item.id === moduleId)
  if (!mod) return null

  return (
    <>
      <DocHero
        kicker={`Advanced RAG · ${mod.kicker}`}
        title={mod.title}
        subtitle={mod.description}
        toc={mod.chapters}
      />
      <Callout type="info" title="Chapter navigation">
        <p>
          Use the pills above or the sidebar chapter list to jump. Code labeled runnable core depends
          on the shared lab in Chapter 2. Illustrative snippets are educational adaptations, not full
          research reproductions. No benchmark numbers on this site are claimed as measured results.
        </p>
      </Callout>
      <MarkdownRenderer markdown={getModuleMarkdown(moduleId)} hideFirstH1 />
      <DocPager path={mod.path} />
    </>
  )
}

export function AdvancedFundamentals() {
  return <AdvancedModulePage moduleId="A" />
}
export function AdvancedIndexing() {
  return <AdvancedModulePage moduleId="B" />
}
export function AdvancedRetrieval() {
  return <AdvancedModulePage moduleId="C" />
}
export function AdvancedQuery() {
  return <AdvancedModulePage moduleId="D" />
}
export function AdvancedIntelligent() {
  return <AdvancedModulePage moduleId="E" />
}
export function AdvancedBeyondText() {
  return <AdvancedModulePage moduleId="F" />
}
export function AdvancedProduction() {
  return <AdvancedModulePage moduleId="G" />
}
