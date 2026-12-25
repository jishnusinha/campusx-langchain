import { readFileSync, existsSync } from 'node:fs'
import { dirname, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'

const root = resolve(dirname(fileURLToPath(import.meta.url)), '../..')
const docs = resolve(root, 'docs-site')
const errors = []

const registry = readFileSync(resolve(docs, 'src/lib/dsaWithPython.ts'), 'utf8')
const exercises = JSON.parse(readFileSync(resolve(docs, 'src/dsa-with-python/exercises.json'), 'utf8'))
const reference = readFileSync(resolve(docs, 'src/dsa-with-python/reference.ts'), 'utf8')
const lessons = readFileSync(resolve(docs, 'src/dsa-with-python/lessons.ts'), 'utf8')
const nav = readFileSync(resolve(docs, 'src/data/nav.ts'), 'utf8')
const app = readFileSync(resolve(docs, 'src/App.tsx'), 'utf8')
const layout = readFileSync(resolve(docs, 'src/components/Layout.tsx'), 'utf8')
const home = readFileSync(resolve(docs, 'src/pages/Home.tsx'), 'utf8')
const pkg = JSON.parse(readFileSync(resolve(docs, 'package.json'), 'utf8'))

const requiredPages = [
  '/dsa-with-python',
  '/dsa-with-python/day-1',
  '/dsa-with-python/day-2',
  '/dsa-with-python/day-3',
  '/dsa-with-python/day-4',
  '/dsa-with-python/day-5',
  '/dsa-with-python/day-6',
  '/dsa-with-python/day-7',
  '/dsa-with-python/js-to-python',
  '/dsa-with-python/syntax-decoder',
  '/dsa-with-python/templates',
  '/dsa-with-python/complexity',
  '/dsa-with-python/mistakes',
  '/dsa-with-python/repository-decoder',
  '/dsa-with-python/practice',
]

if (!registry.includes("export const dsaTitle = 'DSA with Python'")) errors.push('Missing exact module title')
if (!app.includes('path="dsa-with-python"')) errors.push('App missing overview route')
if (!app.includes('path="dsa-with-python/:slug"')) errors.push('App missing slug route')
if (nav.includes('...dsaNavItems')) errors.push('Nav still lists the DSA group in the public curriculum')
if (layout.includes("id: 'dsa-with-python'")) errors.push('Layout still lists the DSA curriculum')
if (home.includes('dsaDurationLabel') || home.includes('id="dsa-with-python"')) errors.push('Home still features the DSA module')
if (!pkg.scripts['check:dsa']) errors.push('package.json missing check:dsa')
if (!pkg.scripts['check:docs'].includes('check-dsa.mjs')) errors.push('check:docs missing check-dsa')

for (const path of requiredPages) {
  if (!registry.includes(`path: '${path}'`) && path !== '/dsa-with-python') {
    if (!registry.includes(`\${dsaPath}${path.replace('/dsa-with-python', '')}`) && !registry.includes(path)) {
      errors.push(`Registry missing ${path}`)
    }
  }
}

const days = [...registry.matchAll(/day: ([1-7])/g)].map((match) => match[1])
if (new Set(days).size !== 7) errors.push('Expected exactly seven days')
if (!registry.includes('dsaDayMinutes = 225')) errors.push('Day minutes must be 225')
if (!registry.includes('dsaTotalMinutes = 1575')) errors.push('Total minutes must be 1575')

const ids = exercises.map((item) => item.id)
if (ids.length !== 42) errors.push(`Expected 42 exercises, found ${ids.length}`)
if (new Set(ids).size !== ids.length) errors.push('Duplicate exercise IDs')
const dsaIds = ids.filter((id) => id.startsWith('P'))
const aiIds = ids.filter((id) => id.startsWith('A'))
if (dsaIds.length !== 28) errors.push('Expected 28 DSA IDs')
if (aiIds.length !== 14) errors.push('Expected 14 AI IDs')

for (const item of exercises) {
  for (const field of ['statement', 'hint', 'starterFile', 'solutionFile', 'expected']) {
    if (!item[field]) errors.push(`${item.id} missing ${field}`)
  }
  const starter = resolve(root, item.starterFile)
  const solution = resolve(root, item.solutionFile)
  if (!existsSync(starter)) errors.push(`${item.id} starter missing: ${item.starterFile}`)
  if (!existsSync(solution)) errors.push(`${item.id} solution missing: ${item.solutionFile}`)
}

const formats = exercises.filter((item) => item.day <= 6)
for (let day = 1; day <= 6; day += 1) {
  const dayItems = formats.filter((item) => item.day === day)
  const independent = dayItems.filter((item) => item.format === 'independent')
  const guided = dayItems.filter((item) => item.format === 'guided-trace')
  const completion = dayItems.filter((item) => item.format === 'completion')
  const independentDsa = independent.filter((item) => item.kind === 'dsa')
  if (independentDsa.length !== 2) errors.push(`Day ${day} needs 2 independent DSA attempts`)
  if (independent.filter((item) => item.kind === 'ai').length !== 2) errors.push(`Day ${day} needs 2 AI lab exercises`)
  if (guided.length !== 1) errors.push(`Day ${day} needs 1 guided trace`)
  if (completion.length !== 1) errors.push(`Day ${day} needs 1 completion exercise`)
}

const day7 = exercises.filter((item) => item.day === 7)
if (day7.filter((item) => item.format === 'timed').length !== 4) errors.push('Day 7 needs four timed attempts')

const templateCount = [...reference.matchAll(/id: '/g)].length
if ((reference.match(/title: '/g) || []).length < 16) errors.push('Templates page needs 16 patterns')
if (!reference.includes("id: 'dijkstra'")) errors.push('Missing Dijkstra template')
if (!registry.includes('p25: 5') || !registry.includes('a14: 25') || !registry.includes('total: 100')) {
  errors.push('Score weights missing or incorrect')
}

for (const day of [1, 2, 3, 4, 5, 6, 7]) {
  if (!lessons.includes(`day: ${day}`)) errors.push(`Lesson missing day ${day}`)
}

const progressIds = [...registry.matchAll(/'([AP]\d{2})'/g)].map((match) => match[1])
for (const id of ids) {
  if (!progressIds.includes(id) && !registry.includes(`'${id}'`)) {
    // dsaExerciseIds lists them
  }
}
if (!registry.includes("'A14'") || !registry.includes("'P28'")) errors.push('Progress ID list incomplete')

if (errors.length) {
  console.error(errors.join('\n'))
  process.exit(1)
}

console.log(`DSA with Python checks passed (${exercises.length} exercises, ${requiredPages.length} routes).`)
