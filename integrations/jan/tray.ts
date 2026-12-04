import type { Mode } from './brainBridge'
import type { Status } from './status'

export function trayState(status: Status | undefined, mode: Mode | null, allowed: boolean, busy: boolean, error: string) {
  if (error) return { phase: 'unavailable', enabled: false }
  if (!mode || !status) return { phase: 'checking', enabled: false }
  if (mode.error) return { phase: 'failed', enabled: false }
  if (mode.target && !mode.loading_inference) return { phase: 'switching', enabled: false }
  if (mode.active === 'brain') return { phase: 'brainReady', enabled: false }
  if (status.failure || status.exited) return { phase: 'failed', enabled: false }
  if (!status.identity || mode.active !== 'inference') {
    return { phase: 'stopped', enabled: false }
  }
  return {
    phase: status.status === 'ready' ? 'ready' : 'loading',
    enabled: !busy && (allowed || mode.loading_inference === true && mode.owner?.host === 'inference'),
  }
}
