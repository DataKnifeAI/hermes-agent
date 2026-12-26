import { describe, expect, it } from 'vitest'

import { isLocalProvider, LOCAL_PROVIDER_SLUGS } from './local-models-flag'

// Every managed local engine row from inventory.py is subject to the --local gate,
// not only the llama.cpp "Local" row (LiteRT-LM is the NVIDIA RTX 30+ sibling).
describe('isLocalProvider', (): void => {
  it('covers both managed local engine slugs', (): void => {
    expect(LOCAL_PROVIDER_SLUGS).toEqual(['llamacpp', 'litert'])
    expect(isLocalProvider({ slug: 'llamacpp' })).toBe(true)
    expect(isLocalProvider({ slug: 'litert' })).toBe(true)
    expect(isLocalProvider({ slug: 'LiteRT' })).toBe(true)
  })

  it('recognizes the backend runtime source even without a known slug', (): void => {
    expect(isLocalProvider({ slug: 'anything', source: 'litert-runtime' })).toBe(true)
    expect(isLocalProvider({ slug: 'anything', source: 'local-runtime' })).toBe(true)
    expect(isLocalProvider({ slug: 'anything', source: 'custom' })).toBe(false)
  })

  it('leaves hosted providers and empty values alone', (): void => {
    expect(isLocalProvider({ slug: 'nous', source: 'builtin' })).toBe(false)
    expect(isLocalProvider({ slug: 'openrouter' })).toBe(false)
    expect(isLocalProvider({})).toBe(false)
    expect(isLocalProvider(null)).toBe(false)
    expect(isLocalProvider(undefined)).toBe(false)
  })
})
