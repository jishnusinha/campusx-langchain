import { readFileSync, writeFileSync } from 'node:fs'
import { dirname, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'

const root = resolve(dirname(fileURLToPath(import.meta.url)), '../..')
const catalogPath = resolve(root, 'docs-site/src/dsa-with-python/exercises.json')
const catalog = JSON.parse(readFileSync(catalogPath, 'utf8'))

const files = {
  dsa: readFileSync(resolve(root, 'examples/dsa-with-python/dsa_lab/dsa.py'), 'utf8'),
  ai: readFileSync(resolve(root, 'examples/dsa-with-python/dsa_lab/ai.py'), 'utf8'),
  a13: readFileSync(resolve(root, 'examples/dsa-with-python/dsa_lab/a13.py'), 'utf8'),
  capstone: readFileSync(resolve(root, 'examples/dsa-with-python/dsa_lab/capstone.py'), 'utf8'),
}

const names = {
  P01: 'p01_fizz_buzz', P02: 'p02_is_palindrome', P03: 'p03_max_profit', P04: 'p04_reverse_string',
  P05: 'p05_contains_duplicate', P06: 'p06_two_sum', P07: 'p07_group_anagrams', P08: 'p08_is_anagram',
  P09: 'p09_binary_search', P10: 'p10_merge_intervals', P11: 'p11_product_except_self', P12: 'p12_subsets',
  P13: 'p13_reverse_list', P14: 'p14_merge_two_lists', P15: 'p15_has_cycle', P16: 'class Trie',
  P17: 'p17_pivot_index', P18: 'p18_find_max_average', P19: 'p19_length_of_longest_substring',
  P20: 'p20_subarray_sum', P21: 'p21_is_valid_parentheses', P22: 'p22_top_k_frequent',
  P23: 'p23_level_order', P24: 'p24_num_islands', P25: 'p25_two_sum_sorted',
  P26: 'p26_daily_temperatures', P27: 'p27_max_depth', P28: 'p28_climb_stairs',
  A01: 'a01_filter_transcripts', A02: 'a02_build_prompt', A03: 'a03_filter_docs', A04: 'a04_group_chunks',
  A05: 'a05_format_docs', A06: 'a06_rank_pairs', A07: 'a07_uppercase_then_exclaim', A08: 'a08_validate_review',
  A09: 'a09_stream_jsonl', A10: 'a10_rank_vectors', A11: 'a11_top_k_chunks', A12: 'a12_bfs_workflow',
}

function extract(source, marker) {
  const start = source.indexOf(marker.startsWith('class ') ? marker : `def ${marker}`)
  if (start < 0) throw new Error(`Missing ${marker}`)
  const rest = source.slice(start)
  const next = rest.search(/\n(?:def |class )/)
  return (next < 0 ? rest : rest.slice(0, next)).trim()
}

for (const item of catalog) {
  if (item.id === 'A13') item.solutionCode = files.a13
  else if (item.id === 'A14') item.solutionCode = files.capstone
  else if (item.id.startsWith('P')) item.solutionCode = extract(files.dsa, names[item.id])
  else item.solutionCode = extract(files.ai, names[item.id])
  item.starterCode = readFileSync(resolve(root, item.starterFile), 'utf8')
}

writeFileSync(catalogPath, JSON.stringify(catalog, null, 2))
console.log('Attached starter and solution code')
