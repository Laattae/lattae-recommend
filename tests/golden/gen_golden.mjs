// Generates golden outputs by running the REAL lattae-app ranking.ts, so the Python
// port in recommend/feed/ranking.py can be tested for byte-for-byte behavioural parity.
//
// Run:  node --experimental-strip-types tests/golden/gen_golden.mjs
// (Node >= 22 strips the type-only import in ranking.ts; no build step needed.)
//
// Regenerate whenever ranking.ts changes. The produced golden.json / golden_reactions.json
// are committed and consumed by tests/test_ranking_golden.py (which does NOT need Node).

import { readFileSync, writeFileSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'

import { recommend, updateReaction } from '../../../lattae-app/src/feed/ranking.ts'

const here = dirname(fileURLToPath(import.meta.url))
const read = (name) => JSON.parse(readFileSync(join(here, name), 'utf8'))

// --- recommend() ---
const fixtures = read('fixtures.json')
const golden = {}
for (const c of fixtures.cases) {
  const byId = new Map(c.items.map((v) => [v.id, v]))
  const recent = (c.options.recent ?? []).map((id) => byId.get(id)).filter(Boolean)
  const result = recommend(c.items, c.stocks, c.preferences, c.history ?? {}, {
    now: c.options.now,
    exclude: new Set(c.options.exclude ?? []),
    limit: c.options.limit,
    offset: c.options.offset ?? 0,
    recent,
  })
  golden[c.name] = result.map((r) => ({
    feedId: r.video.id,
    articleId: r.video.articleId,
    score: r.score,
    reasons: r.reasons,
    exploration: r.exploration,
  }))
}
writeFileSync(join(here, 'golden.json'), JSON.stringify(golden, null, 2) + '\n')

// --- updateReaction() ---
const reactions = read('reactions.json')
const goldenReactions = {}
for (const c of reactions.cases) {
  const out = updateReaction(c.previous ?? undefined, c.video, c.action, c.now)
  goldenReactions[c.name] = {
    seenAt: out.seenAt,
    watchRatio: out.watchRatio,
    skipped: out.skipped,
    liked: out.liked,
    saved: out.saved,
    updatedAt: out.updatedAt,
  }
}
writeFileSync(join(here, 'golden_reactions.json'), JSON.stringify(goldenReactions, null, 2) + '\n')

console.log(`wrote golden.json (${Object.keys(golden).length} cases) and golden_reactions.json (${Object.keys(goldenReactions).length} cases)`)
