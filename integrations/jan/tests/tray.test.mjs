// node --test integrations/jan/tests/tray.test.mjs (no bundler).
import assert from 'node:assert/strict'
import { registerHooks } from 'node:module'
import { resolve } from 'node:path'
import { pathToFileURL } from 'node:url'
import test from 'node:test'
import { inferenceAllowed, startupModel, trayState } from '../tray.ts'

test('startup restores only an opted-in last model after a clean stop, independent of visibility', () => {
  const status = { runtime_available: true }
  const idle = { selected: 'inference', active: 'none', state: 'idle', target: null }
  const stopped = { ...idle, transition_id: 'last-stop', clean_stop: true }
  assert.equal(startupModel(status, idle, true, 'last'), 'last')
  assert.equal(startupModel(status, stopped, true, 'last'), 'last')
  assert.equal(startupModel(status, stopped, false, 'last'), null)
  assert.equal(startupModel(status, stopped, true, null), null)
  for (const change of [{ clean_stop: false }, { selected: 'brain' }, { state: 'recovering' },
    { target: 'inference' }, { active: 'inference' }, { owner: { host: 'standalone' } }]) {
    assert.equal(startupModel(status, { ...stopped, ...change }, true, 'last'), null)
  }
  for (const change of [{ identity: {} }, { failure: 'oom' }, { runtime_available: false }]) {
    assert.equal(startupModel({ ...status, ...change }, stopped, true, 'last'), null)
  }
  const failed = { ...idle, state: 'launch_failed', error: { code: 'launch_failed' } }
  assert.equal(startupModel(status, failed, true, 'last'), null)
  assert.equal(inferenceAllowed(failed), true)
  assert.equal(inferenceAllowed({ ...failed, target: 'inference' }), false)
  assert.equal(inferenceAllowed({ ...failed, active: 'inference' }), false)
})

const running = { active: 'inference', owner: { host: 'inference' } }
const ready = { status: 'ready', identity: { pid: 123 } }
const loading = { status: 'loading', identity: ready.identity }
for (const [name, status, mode, allowed, busy, error, phase, enabled] of [
  ['startup', undefined, null, false, false, '', 'checking', false],
  ['idle', {}, { active: 'none' }, true, false, '', 'stopped', false],
  ['ready', ready, running, true, false, '', 'ready', true],
  ['ordinary load', loading, { ...running, target: 'inference', loading_inference: true }, false, false, '', 'loading', true],
  ['action in progress', ready, running, true, true, '', 'ready', false],
  ['Brain engine', ready, { active: 'brain' }, false, false, '', 'brainReady', false],
  ['handoff to Inference', loading, { ...running, target: 'inference' }, false, false, '', 'switching', false],
  ['foreign owner', ready, { ...running, owner: { host: 'standalone' }, error: {} }, false, false, '', 'failed', false],
  ['engine crash', { failure: 'exit 1' }, { active: 'none' }, true, false, '', 'failed', false],
  ['process vanished without logging', { exited: { reason: 'exited' } }, { active: 'none' }, true, false, '', 'failed', false],
  ['unverified listener', { ...loading, failure: 'status unavailable' }, running, true, false, '', 'failed', false],
  ['manager crash after ready', ready, running, true, false, 'pipe closed', 'unavailable', false],
]) {
  test(name, () => assert.deepEqual(trayState(status, mode, allowed, busy, error), { phase, enabled }))
}

// Exercise the generated General store and Zustand's actual persist/rehydrate
// path. Use the installed Jan packages read-only, substituting only the IPC.
test('General settings survive a fresh store, including an upgrade from older settings', {
  skip: !process.env.TRAY_TEST_JAN && 'set TRAY_TEST_JAN to an applied Jan fixture',
}, async () => {
  const web = resolve(process.env.TRAY_TEST_JAN, 'web-app/src')
  const packages = pathToFileURL(resolve(process.env.JAN_SOURCE || process.env.TRAY_TEST_JAN, 'web-app/package.json')).href
  const files = {
    '@/constants/localStorage': 'constants/localStorage.ts',
    '@/lib/backendStorage': 'lib/backendStorage.ts',
  }
  const mocks = {
    '@/lib/platform/utils': 'export const isPlatformTauri = () => true',
    '@/hooks/useServiceHub': 'export const getServiceHub = () => ({ core: () => ({ invoke: globalThis.settingsIPC }) })',
    '@/lib/extension': 'export const ExtensionManager = {}',
  }
  const hooks = registerHooks({ resolve(id, ctx, next) {
    if (Object.hasOwn(files, id)) return { shortCircuit: true, url: pathToFileURL(resolve(web, files[id])).href }
    if (Object.hasOwn(mocks, id)) return { shortCircuit: true, url: 'data:text/javascript,' + encodeURIComponent(mocks[id]) }
    return next(id, id.startsWith('zustand') ? { ...ctx, parentURL: packages } : ctx)
  } })
  const disk = new Map()
  globalThis.settingsIPC = async (op, { key, value }) => {
    assert.equal(key, 'setting-general')
    if (op === 'settings_get') return disk.get(key) ?? null
    assert.equal(op, 'settings_set')
    disk.set(key, value)
  }
  const load = async n => {
    const { useGeneralSetting: store } = await import(pathToFileURL(resolve(web, 'hooks/useGeneralSetting.ts')).href + '?boot=' + n)
    await store.persist.rehydrate()
    return store.getState()
  }
  try {
    const defaults = await load(1)
    assert.deepEqual([defaults.closeToTray, defaults.startInTray], [true, false])
    disk.set('setting-general', JSON.stringify({ state: { currentLanguage: 'zh-CN' }, version: 0 }))
    const upgraded = await load(2)
    assert.deepEqual([upgraded.closeToTray, upgraded.startInTray], [true, false])
    upgraded.setCloseToTray(false)
    upgraded.setStartInTray(true)
    const rebooted = await load(3)
    assert.deepEqual([rebooted.closeToTray, rebooted.startInTray, rebooted.currentLanguage], [false, true, 'zh-CN'])
  } finally {
    delete globalThis.settingsIPC
    hooks.deregister()
  }
})
