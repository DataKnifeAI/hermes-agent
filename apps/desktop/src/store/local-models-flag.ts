import { atom } from 'nanostores'

import { isBrowserHostedDesktop } from '@/lib/platform'

/**
 * Feature-flag gate for every local-models surface in the GUI.
 *
 * On by default on macOS, Windows, and Linux x64/arm64 (`electron/feature-flags.ts`).
 * Elsewhere the app must be launched with `--local` (`hermes desktop --local` or
 * the flag on the executable); without it the Desktop App shows no local-models
 * surface at all, even where local models are configured and running.
 */
export const $localModelsEnabled = atom<boolean>(
  typeof window !== 'undefined' && window.hermesDesktop?.localModelsEnabled === true
)

/**
 * Provider slugs of Hermes-managed local engines. `llamacpp` is the default Local engine
 * (inventory._local_runtime_row); `litert` is the NVIDIA RTX 30+ LiteRT-LM sibling
 * (inventory._litert_runtime_row). Both rows also carry `source: "<engine>-runtime"`.
 */
export const LOCAL_PROVIDER_SLUGS = ['llamacpp', 'litert'] as const

/** Whether a provider row (or a bare slug) is a Hermes-managed local engine row. */
export const isLocalProvider = (
  provider: { slug?: string | null; source?: string | null } | null | undefined
): boolean => {
  if (!provider) {
    return false
  }
  const source = String(provider.source ?? '')
  if (source === 'local-runtime' || source === 'litert-runtime') {
    return true
  }
  const slug = String(provider.slug ?? '').trim().toLowerCase()
  return (LOCAL_PROVIDER_SLUGS as readonly string[]).includes(slug)
}

/**
 * Whether an already-advertised managed local provider may appear in the model selectors.
 *
 * `$localModelsEnabled` gates local-runtime MANAGEMENT (status polling, downloads, Settings) and is
 * Electron-only: the browser bridge never carries the `--local` launch flag. Selecting a model the
 * backend already lists as configured needs no runtime control, so the Webapp shows it. Native
 * Desktop keeps the strict flag, including an explicit `false`.
 */
export const localModelsSelectable = (): boolean => $localModelsEnabled.get() || isBrowserHostedDesktop()
