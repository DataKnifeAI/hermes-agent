import { useIsMutating, useQuery, useQueryClient } from '@tanstack/react-query'
import { type ReactElement, type ReactNode, useEffect, useRef, useState } from 'react'
import { useNavigate } from 'react-router'

import { NEW_CHAT_ROUTE } from '@/app/routes'
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select'
import { getVllmModels, setLocalEngine, setVllmDevice } from '@/hermes'
import { useI18n } from '@/i18n'
import { Cpu, Zap } from '@/lib/icons'
import { cn } from '@/lib/utils'
import { notifyError } from '@/store/notifications'
import {
  localModelsCatalogOptions,
  localModelsHardwareOptions,
  localModelsKey,
  type LocalModelsOwner,
  refreshLocalModels,
  useLocalModelsOwner,
  useLocalModelsStatus,
  useLocalRuntimeJobs
} from '@/store/local-runtime-jobs'
import { usePortalShell } from '@/store/shell-variant'
import type { LocalEngine, LocalModelsStatus, LocalRuntimeJob } from '@/types/hermes'

import { CONTROL_TEXT } from './constants'
import { isActiveStatus } from './local-models-actions'
import { LocalModelsBrowseSection } from './local-models-browse'
import { LocalModelsHardwareSection } from './local-models-hardware-section'
import { isVllmEngine } from './local-models-machine-stats'
import { LocalModelsModelsSection } from './local-models-models-section'
import { LocalModelsOwnerProvider, useScopedLocalModelsOwner } from './local-models-owner'
import { LocalModelsQuickstart } from './local-models-quickstart'
import { LocalModelsRuntimeSection } from './local-models-runtime-section'
import { Pill, SettingsContent, SettingsSkeleton } from './primitives'
import { ActiveProfileNote } from './profile-scope'
import { SettingsOverview } from './settings-card'
import { type VllmDeviceRuntimePart, vllmDevicesRuntimeParts, vllmInstalledVersionsLine } from './vllm-engine-chip'
import { VllmModelsPane } from './vllm-models-pane'

interface LocalModelsSettingsProps {
  /** The standalone Providers page's sub-view switcher (Portal only). */
  header?: ReactNode
}

function engineOf(status: LocalModelsStatus | null | undefined): LocalEngine {
  return isVllmEngine(status?.engine) ? 'vllm' : 'llamacpp'
}

function vllmDeviceOf(status: LocalModelsStatus | null | undefined): 'cpu' | 'gpu' {
  if (status?.vllm_device === 'cpu' || status?.engine === 'vllm-cpu') {
    return 'cpu'
  }

  return 'gpu'
}

function VllmDeviceSelect({
  device,
  disabled,
  onChange
}: {
  device: 'cpu' | 'gpu'
  disabled?: boolean
  onChange: (next: 'cpu' | 'gpu') => void
}) {
  const { t } = useI18n()
  const copy = t.settings.localModels

  return (
    <label className="flex flex-col items-start gap-1 text-left">
      <span className="text-[0.72rem] text-muted-foreground">{copy.deviceLabel}</span>
      <Select disabled={disabled} onValueChange={next => onChange(next === 'cpu' ? 'cpu' : 'gpu')} value={device}>
        <SelectTrigger aria-label={copy.deviceLabel} className={cn('min-w-28', CONTROL_TEXT)}>
          <SelectValue />
        </SelectTrigger>
        <SelectContent>
          <SelectItem value="gpu">{copy.deviceGpu}</SelectItem>
          <SelectItem value="cpu">{copy.deviceCpu}</SelectItem>
        </SelectContent>
      </Select>
    </label>
  )
}

function VllmDevicesStatus({ parts }: { parts: VllmDeviceRuntimePart[] }) {
  const { t } = useI18n()
  const copy = t.settings.localModels

  return (
    <span className="inline-flex flex-wrap items-center gap-x-2 gap-y-1">
      {parts.map((part, index) => {
        const Icon = part.device === 'gpu' ? Zap : Cpu
        const name = part.device === 'gpu' ? copy.deviceGpu : copy.deviceCpu

        return (
          <span key={part.device} className="inline-flex items-center gap-1">
            {index > 0 ? (
              <span aria-hidden="true" className="text-muted-foreground">
                ·
              </span>
            ) : null}
            <span aria-label={name} className="inline-flex" role="img">
              <Icon aria-hidden className="size-3.5 shrink-0" />
            </span>
            <Pill tone={part.tone}>{part.label}</Pill>
          </span>
        )
      })}
    </span>
  )
}

function EngineSelect({
  disabled,
  engine,
  onChange
}: {
  disabled?: boolean
  engine: LocalEngine
  onChange: (next: LocalEngine) => void
}) {
  const { t } = useI18n()
  const copy = t.settings.localModels

  return (
    <label className="flex flex-col items-start gap-1 text-left">
      <span className="text-[0.72rem] text-muted-foreground">{copy.engineLabel}</span>
      <Select disabled={disabled} onValueChange={next => onChange(next as LocalEngine)} value={engine}>
        <SelectTrigger aria-label={copy.engineLabel} className={cn('min-w-44', CONTROL_TEXT)}>
          <SelectValue />
        </SelectTrigger>
        <SelectContent>
          <SelectItem value="llamacpp">{copy.engineLlama}</SelectItem>
          <SelectItem value="vllm">{copy.engineVllm}</SelectItem>
        </SelectContent>
      </Select>
    </label>
  )
}

function EngineControls({
  device,
  disabled,
  engine,
  onDeviceChange,
  onEngineChange,
  status
}: {
  device: 'cpu' | 'gpu'
  disabled?: boolean
  engine: LocalEngine
  onDeviceChange: (next: 'cpu' | 'gpu') => void
  onEngineChange: (next: LocalEngine) => void
  status: LocalModelsStatus
}) {
  const { t } = useI18n()
  const copy = t.settings.localModels
  const deviceParts = isVllmEngine(engine) ? vllmDevicesRuntimeParts(status.managed_engines, copy) : null
  const versionLine = isVllmEngine(engine)
    ? vllmInstalledVersionsLine(status.managed_engines, copy, {
        device,
        version: status.vllm_version || status.tag
      })
    : null

  return (
    <div className="mb-6 flex flex-wrap items-end gap-3">
      <EngineSelect disabled={disabled} engine={engine} onChange={onEngineChange} />
      {isVllmEngine(engine) ? <VllmDeviceSelect device={device} disabled={disabled} onChange={onDeviceChange} /> : null}
      {deviceParts ? <VllmDevicesStatus parts={deviceParts} /> : null}
      {versionLine ? <span className="text-[0.72rem] text-muted-foreground">{versionLine}</span> : null}
    </div>
  )
}

export function LocalModelsSettings({ header }: LocalModelsSettingsProps = {}): ReactElement {
  const owner: LocalModelsOwner = useLocalModelsOwner()

  return (
    <LocalModelsOwnerProvider key={JSON.stringify(localModelsKey(owner))} value={owner}>
      <ScopedLocalModelsSettings header={header} />
    </LocalModelsOwnerProvider>
  )
}

function ScopedLocalModelsSettings({ header }: LocalModelsSettingsProps): ReactElement {
  const { t } = useI18n()
  const copy = t.settings.localModels
  const redesign = usePortalShell()
  const owner: LocalModelsOwner = useScopedLocalModelsOwner()
  const queryClient = useQueryClient()
  const installStarting: boolean = useIsMutating({ mutationKey: localModelsKey(owner, 'install') }) > 0
  const { data: status } = useLocalModelsStatus(owner, true, true)
  const vllm = isVllmEngine(status?.engine)
  const { data: hardware } = useQuery(localModelsHardwareOptions(owner))
  const { data: catalog } = useQuery({
    ...localModelsCatalogOptions(owner),
    enabled: Boolean(status) && !vllm
  })
  const { data: vllmModels = [] } = useQuery({
    enabled: vllm,
    queryFn: () => getVllmModels().then(data => data.models),
    queryKey: localModelsKey(owner, 'vllm-models')
  })
  // Quickstart escape hatch: true once the user asks for the full pane
  // (model list, HF browser) instead of the one-button setup card.
  const [configure, setConfigure] = useState<boolean>(false)
  const [engineBusy, setEngineBusy] = useState(false)

  const jobs: readonly LocalRuntimeJob[] = useLocalRuntimeJobs(
    owner,
    (value: readonly LocalRuntimeJob[]): readonly LocalRuntimeJob[] => value
  )

  // Setup flows end at the action, not the settings pane: when quickstart
  // finishes while the user is still HERE watching it, land them on a new
  // chat with the model ready to try. Unmount cancels the intent — a user
  // who navigated away mid-download keeps their place (no focus theft).
  // (Lives above the loading return: hooks run unconditionally.)
  const navigate = useNavigate()
  const seenQuickstarts = useRef(new Set<string>())

  const runningQuickstart = jobs.find(j => j.kind === 'quickstart' && isActiveStatus(j.status))

  useEffect(() => {
    // Event detection, not value mirroring: the ref only remembers which
    // job ids THIS mount saw running, so a 'done' already in the list on
    // mount (stale history) never triggers a navigation.
    const seen = seenQuickstarts.current

    for (const j of jobs) {
      if (j.kind !== 'quickstart') {
        continue
      }

      if (j.status === 'running') {
        seen.add(j.job_id)
      } else if (j.status === 'done' && seen.has(j.job_id)) {
        seen.delete(j.job_id)
        navigate(NEW_CHAT_ROUTE)
      }
    }
  }, [jobs, navigate])

  if (!status || (!vllm && !catalog)) {
    return <SettingsSkeleton sections={[{ rows: 2 }, { rows: 4 }]} />
  }

  const lastError = jobs.find(j => j.status === 'error')

  // Until something is servable (runtime + at least one model), the pane
  // leads with the quickstart hero. A running quickstart pins this view so
  // its progress has a home even after a remount.
  const qJob = runningQuickstart ?? null

  const needsSetup = !status.runtime_installed || status.models.length === 0
  // The setup hero is reserved for an automatic recommendation. A
  // spilled model remains visible below, but setup must not silently choose it.
  const heroModel = catalog?.find(c => c.recommended && c.fits) ?? null

  // An active runtime install/update or model download needs the FULL pane
  // (its row lives there with its controls) — the setup hero must not hide
  // it on a remount.
  const otherActiveJob = jobs.some(
    j => (j.kind === 'runtime-install' || j.kind === 'model-download') && isActiveStatus(j.status)
  )

  const failedInstall: boolean = jobs.some(
    (job: LocalRuntimeJob): boolean => job.kind === 'runtime-install' && job.status === 'error'
  )

  if (
    !vllm &&
    (qJob || (needsSetup && !configure && heroModel)) &&
    !otherActiveJob &&
    !installStarting &&
    !failedInstall
  ) {
    return (
      <LocalModelsQuickstart
        header={header}
        heroModel={heroModel}
        job={qJob}
        lastError={lastError}
        onConfigure={() => setConfigure(true)}
      />
    )
  }

  const selectedEngine = engineOf(status)
  const selectedDevice = vllmDeviceOf(status)

  async function handleEngineChange(next: LocalEngine) {
    if (next === engineOf(status)) {
      return
    }

    setEngineBusy(true)

    try {
      await setLocalEngine(next)
      refreshLocalModels(owner, queryClient)
    } catch (err) {
      notifyError(err, copy.quickstartFailed)
    } finally {
      setEngineBusy(false)
    }
  }

  async function handleDeviceChange(next: 'cpu' | 'gpu') {
    if (next === vllmDeviceOf(status)) {
      return
    }

    setEngineBusy(true)

    try {
      await setVllmDevice(next)
      refreshLocalModels(owner, queryClient)
    } catch (err) {
      notifyError(err, copy.quickstartFailed)
    } finally {
      setEngineBusy(false)
    }
  }

  const engineSwitch = (
    <EngineControls
      device={selectedDevice}
      disabled={engineBusy}
      engine={selectedEngine}
      onDeviceChange={next => void handleDeviceChange(next)}
      onEngineChange={next => void handleEngineChange(next)}
      status={status}
    />
  )

  const sections = vllm ? (
    <>
      {engineSwitch}
      <VllmModelsPane
        activeModelId={status.active_model_id}
        models={vllmModels}
        onChanged={() => {
          refreshLocalModels(owner, queryClient)
        }}
        servedModelName={status.served_model_name}
      />
    </>
  ) : (
    <>
      {engineSwitch}
      <LocalModelsRuntimeSection jobs={jobs} lastError={lastError} status={status} />
      <LocalModelsHardwareSection hardware={hardware} />
      <LocalModelsModelsSection catalog={catalog ?? []} jobs={jobs} lastError={lastError} status={status} />
      <LocalModelsBrowseSection />
    </>
  )

  return (
    <SettingsContent>
      {header}
      <ActiveProfileNote className={redesign ? undefined : 'mb-5'} />
      {redesign ? <SettingsOverview>{sections}</SettingsOverview> : sections}
    </SettingsContent>
  )
}
