export type SyntaxCategory = {
  id: string
  title: string
  path: string
}

export type SyntaxEntry = {
  id: string
  category: string
  title: string
  when: string
  setup: string
  code: string
  expected: string
  types: string
  params: string
  interview: string
  mistake: string
  keywords: string[]
  related: string[]
  lesson: string
  classification: string
  language: string
}

export type SyntaxChallenge = {
  id: string
  title: string
  prompt: string
  io: string
  hint: string
  solution: string
  explanation: string
  complexity: string
  mistakes: string
  followups: string
  related: string[]
  lesson: string
}

export type SyntaxCatalog = {
  title: string
  path: string
  categories: SyntaxCategory[]
  entries: SyntaxEntry[]
  challenges: SyntaxChallenge[]
  revision: {
    thirty: string[]
    twoHour: string[]
    mock: string[]
  }
}
