/**
 * Reshow clock for the local-models campaign tips in the rotation (today: the
 * engine update). A tip ignored (timed out) may return, but on a much longer
 * clock than the rotation's: it is the same message twice, not a tour moving on.
 */

import type { LocalCatalogModel, LocalModelsStatus } from '@/types/hermes'

export const LOCAL_TIP_RESHOW_MS = 7 * 24 * 60 * 60_000

/**
 * Machines qualify when the catalog has a model that FITS (the backend's
 * physics check, same answer the pane's hero uses) and nothing is servable
 * yet — no runtime or no staged models. A set-up machine never qualifies, so
 * completing setup retires this tip without any bookkeeping.
 *
 * `connectionMode` must be 'local': on a remote backend (cloud resolves to
 * remote) the models would run on the far machine, and a bubble promising
 * "stays on your computer" would be promising someone else's computer.
 */
export function localSetupEligible(
  connectionMode: null | string,
  status: LocalModelsStatus | null,
  catalog: readonly LocalCatalogModel[] | null
): boolean {
  if (connectionMode !== 'local' || !status || !catalog) {
    return false
  }

  // vLLM uses HF weights, not the GGUF catalog — this tip is the llama.cpp offer.
  if (status.engine === 'vllm' || status.engine === 'vllm-cpu') {
    return false
  }

  const needsSetup = !status.runtime_installed || status.models.length === 0

  return needsSetup && catalog.some(model => model.fits)
}

/** Due = never shown, or shown long enough ago that repeating it reads as a
 *  reminder rather than a nag. Retirement is the caller's ledger, not ours. */
export function localTipDue(now: number, shownAt: number | undefined): boolean {
  return shownAt === undefined || now - shownAt >= LOCAL_TIP_RESHOW_MS
}
