import type {
  LocalCatalogModel,
  LocalEngine,
  LocalHardware,
  LocalModelsStatus,
  LocalRuntimeJob
} from '@/types/hermes'

import { hermesApi, profileScoped } from './client'

export interface LocalModelsScope {
  connectionId: string | null
  profile: string
}

/** POST /vllm/use and /server start block until GET /v1/models is 200.
 *  Must cover CUDA-graph cold start (~2–3 min) plus tool-call verify — the
 *  30s fetch default reports "vLLM failed to start" while the pid is still
 *  capturing graphs. Keep >= hermes_cli READY_TIMEOUT_S (180s). */
export const VLLM_START_REQUEST_TIMEOUT_MS = 240_000

// The desktop surface of the managed llama.cpp runtime: status/catalog
// reads, download/install/activate jobs, and server control.

export function getLocalModelsStatus(scope?: LocalModelsScope): Promise<LocalModelsStatus> {
  return hermesApi<LocalModelsStatus>({
    ...(scope ?? profileScoped()),
    path: '/api/local-models/status'
  })
}

export function getLocalHardware(scope?: LocalModelsScope): Promise<LocalHardware> {
  return hermesApi<LocalHardware>({
    ...(scope ?? profileScoped()),
    path: '/api/local-models/hardware'
  })
}

export function getLocalCatalog(scope?: LocalModelsScope): Promise<{ models: LocalCatalogModel[] }> {
  return hermesApi<{ models: LocalCatalogModel[] }>({
    ...(scope ?? profileScoped()),
    path: '/api/local-models/catalog'
  })
}

export function installLocalRuntime(
  backend?: string,
  scope?: LocalModelsScope
): Promise<{ backend: string; job_id: string; tag: string }> {
  return hermesApi<{ backend: string; job_id: string; tag: string }>({
    ...(scope ?? profileScoped()),
    body: { backend: backend ?? null },
    method: 'POST',
    path: '/api/local-models/runtime/install'
  })
}

export interface QuickstartResponse {
  display_name: string
  download_bytes: number
  job_id: string
  model_id: string
  needs_download: boolean
  needs_runtime: boolean
}

export function quickstartLocalModels(modelId?: string, scope?: LocalModelsScope): Promise<QuickstartResponse> {
  return hermesApi<QuickstartResponse>({
    ...(scope ?? profileScoped()),
    body: { model_id: modelId ?? null },
    method: 'POST',
    path: '/api/local-models/quickstart'
  })
}

export function downloadLocalModel(
  modelId: string,
  scope?: LocalModelsScope
): Promise<{ already_downloaded?: boolean; job_id: null | string }> {
  return hermesApi<{ already_downloaded?: boolean; job_id: null | string }>({
    ...(scope ?? profileScoped()),
    body: { model_id: modelId },
    method: 'POST',
    path: '/api/local-models/download'
  })
}

export function deleteLocalModel(modelId: string, scope?: LocalModelsScope): Promise<{ ok: boolean }> {
  return hermesApi<{ ok: boolean }>({
    ...(scope ?? profileScoped()),
    method: 'DELETE',
    path: `/api/local-models/models/${encodeURIComponent(modelId)}`
  })
}

export function getLocalRuntimeJob(jobId: string, scope?: LocalModelsScope): Promise<LocalRuntimeJob> {
  return hermesApi<LocalRuntimeJob>({
    ...(scope ?? profileScoped()),
    path: `/api/local-models/jobs/${encodeURIComponent(jobId)}`
  })
}

export function getLocalModelsJobs(scope?: LocalModelsScope): Promise<{ jobs: LocalRuntimeJob[] }> {
  return hermesApi<{ jobs: LocalRuntimeJob[] }>({
    ...(scope ?? profileScoped()),
    path: '/api/local-models/jobs'
  })
}

// Pause/resume a download-phase job (catalog model, quickstart, runtime
// install/update, HF-browsed). The backend answers {ok, paused} /
// {ok, resumed} — a false flag (no live download handle, e.g. a
// quickstart engine leg) is reported to the caller, not treated as success.
export function pauseLocalDownload(jobId: string, scope?: LocalModelsScope): Promise<{ ok: boolean; paused: boolean }> {
  return hermesApi<{ ok: boolean; paused: boolean }>({
    ...(scope ?? profileScoped()),
    body: { job_id: jobId },
    method: 'POST',
    path: '/api/local-models/download/pause'
  })
}

export function resumeLocalDownload(
  jobId: string,
  scope?: LocalModelsScope
): Promise<{ ok: boolean; resumed: boolean }> {
  return hermesApi<{ ok: boolean; resumed: boolean }>({
    ...(scope ?? profileScoped()),
    body: { job_id: jobId },
    method: 'POST',
    path: '/api/local-models/download/resume'
  })
}

export function activateLocalModel(modelId: string, scope?: LocalModelsScope): Promise<{ job_id: string }> {
  return hermesApi<{ job_id: string }>({
    ...(scope ?? profileScoped()),
    body: { model_id: modelId },
    method: 'POST',
    path: '/api/local-models/activate'
  })
}

export function ejectLocalModel(modelId: string, scope?: LocalModelsScope): Promise<{ ok: boolean }> {
  return hermesApi<{ ok: boolean }>({
    ...(scope ?? profileScoped()),
    body: { model_id: modelId },
    method: 'POST',
    path: '/api/local-models/eject'
  })
}

export function setLocalServer(action: 'start' | 'stop', scope?: LocalModelsScope): Promise<{ ok: boolean }> {
  return hermesApi<{ ok: boolean }>({
    ...(scope ?? profileScoped()),
    body: { action },
    method: 'POST',
    path: '/api/local-models/server',
    timeoutMs: action === 'start' ? VLLM_START_REQUEST_TIMEOUT_MS : undefined
  })
}

export function setLocalEngine(engine: LocalEngine): Promise<{ engine: LocalEngine; ok: boolean }> {
  return hermesApi<{ engine: LocalEngine; ok: boolean }>({
    ...profileScoped(),
    body: { engine },
    method: 'POST',
    path: '/api/local-models/engine'
  })
}

export function setVllmDevice(device: 'cpu' | 'gpu'): Promise<{ engine: LocalEngine; ok: boolean; vllm_device: 'cpu' | 'gpu' }> {
  return hermesApi<{ engine: LocalEngine; ok: boolean; vllm_device: 'cpu' | 'gpu' }>({
    ...profileScoped(),
    body: { device },
    method: 'POST',
    path: '/api/local-models/vllm/device'
  })
}

export interface VllmRecommend {
  config: Record<string, number | string>
  feasible: boolean
  gpu_memory_utilization: number
  kv_cache_dtype: string
  max_model_len: number
  model: string
  quantization: string
  reason: string
  served_model_name: string
  tier: null | string
}

export function getVllmRecommend(): Promise<VllmRecommend> {
  return hermesApi<VllmRecommend>({
    ...profileScoped(),
    path: '/api/local-models/vllm/recommend'
  })
}

export function installVllm(): Promise<{ job_id: string }> {
  return hermesApi<{ job_id: string }>({
    ...profileScoped(),
    method: 'POST',
    path: '/api/local-models/vllm/install'
  })
}

export interface VllmUseResult {
  already_downloaded?: boolean
  base_url?: string
  job_id?: null | string
  model?: string
  needs_download?: boolean
  ok: boolean
}

export function useVllm(model?: string): Promise<VllmUseResult> {
  return hermesApi<VllmUseResult>({
    ...profileScoped(),
    body: model ? { model } : {},
    method: 'POST',
    path: '/api/local-models/vllm/use',
    timeoutMs: VLLM_START_REQUEST_TIMEOUT_MS
  })
}

export function downloadVllmModel(model: string): Promise<{ already_downloaded?: boolean; job_id: null | string; model: string }> {
  return hermesApi<{ already_downloaded?: boolean; job_id: null | string; model: string }>({
    ...profileScoped(),
    body: { model },
    method: 'POST',
    path: '/api/local-models/vllm/download'
  })
}

export interface VllmInventoryModel {
  active: boolean
  added_by_you?: boolean
  cached: boolean
  capabilities?: string[]
  created_at?: string
  display_name: string
  fit?: 'fits-gpu' | 'needs-ram' | 'too-big' | 'unknown'
  fit_detail?: string
  fits?: boolean | null
  hide_by_default?: boolean
  id: string
  min_vram_bytes?: number
  quantization?: string
  recommended: boolean
  served_model_name: string
  size_bytes: number
  size_label: string
}

export function getVllmModels(): Promise<{ models: VllmInventoryModel[] }> {
  return hermesApi<{ models: VllmInventoryModel[] }>({
    ...profileScoped(),
    path: '/api/local-models/vllm/models'
  })
}

export function searchVllmModels(q: string, limit = 20): Promise<{ hits: HFSearchHit[] }> {
  return hermesApi<{ hits: HFSearchHit[] }>({
    ...profileScoped(),
    path: `/api/local-models/vllm/search?q=${encodeURIComponent(q)}&limit=${limit}`
  })
}

export function setVllmModel(model: string): Promise<{ model: string; ok: boolean; served_model_name: string }> {
  return hermesApi<{ model: string; ok: boolean; served_model_name: string }>({
    ...profileScoped(),
    body: { model },
    method: 'POST',
    path: '/api/local-models/vllm/set'
  })
}

export function deleteVllmModel(modelId: string): Promise<{ ok: boolean }> {
  return hermesApi<{ ok: boolean }>({
    ...profileScoped(),
    method: 'DELETE',
    path: `/api/local-models/vllm/models/${encodeURIComponent(modelId)}`
  })
}

export interface VllmVersionCheck {
  configured_tag: string
  installed: string
  latest: string
  tag: string
  update_available: boolean
}

export function checkVllmUpdate(): Promise<VllmVersionCheck> {
  return hermesApi<VllmVersionCheck>({
    ...profileScoped(),
    method: 'POST',
    path: '/api/local-models/vllm/check-update'
  })
}

export function updateVllm(): Promise<{ job_id: string }> {
  return hermesApi<{ job_id: string }>({
    ...profileScoped(),
    method: 'POST',
    path: '/api/local-models/vllm/update'
  })
}

// ── Hugging Face browser + sideload ─────────────────────────────

export interface HFSearchHit {
  repo: string
  downloads: number
  likes: number
  updated: string
  gated: boolean
  cached?: boolean
  capabilities?: string[]
  created_at?: string
  fit?: 'fits-gpu' | 'needs-ram' | 'too-big' | 'unknown'
  fit_detail?: string
  quantization?: string
  recommended?: boolean
  size_bytes?: number
  size_label?: string
}

export interface HFFileGroup {
  label: string
  paths: string[]
  total_bytes: number
  fit: 'fits-gpu' | 'needs-ram' | 'too-big' | 'unknown'
}

export function searchHFModels(
  q: string,
  limit: number = 20,
  scope?: LocalModelsScope
): Promise<{ hits: HFSearchHit[] }> {
  return hermesApi<{ hits: HFSearchHit[] }>({
    ...(scope ?? profileScoped()),
    path: `/api/local-models/search?q=${encodeURIComponent(q)}&limit=${limit}`
  })
}

export function listHFRepoFiles(repo: string, scope?: LocalModelsScope): Promise<{ files: HFFileGroup[] }> {
  return hermesApi<{ files: HFFileGroup[] }>({
    ...(scope ?? profileScoped()),
    path: `/api/local-models/search/files?repo=${encodeURIComponent(repo)}`
  })
}

export function downloadBrowsedModel(
  repo: string,
  paths: string[],
  scope?: LocalModelsScope
): Promise<{ already_downloaded?: boolean; job_id: null | string; model_id: string }> {
  return hermesApi<{ already_downloaded?: boolean; job_id: null | string; model_id: string }>({
    ...(scope ?? profileScoped()),
    body: { paths, repo },
    method: 'POST',
    path: '/api/local-models/download-browsed'
  })
}

export function sideloadLocalModel(
  path: string,
  scope?: LocalModelsScope
): Promise<{ already_present?: boolean; model_id: string; ok: boolean }> {
  return hermesApi<{ already_present?: boolean; model_id: string; ok: boolean }>({
    ...(scope ?? profileScoped()),
    body: { path },
    method: 'POST',
    path: '/api/local-models/sideload'
  })
}
