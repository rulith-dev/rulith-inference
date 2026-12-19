import { afterEach, beforeEach, expect, it, vi } from 'vitest'
import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { TooltipProvider } from '@/components/ui/tooltip'
import ConfigurationView from './ConfigurationView'
import DownloadsView from './DownloadsView'
import { autoloadEnabled, LAST_MODEL_KEY, request, useStrixLlamaNetwork, useStrixLlamaStatus } from './status'
import { useModelStore } from './store'

vi.mock('@/i18n/react-i18next-compat', () => ({ useTranslation: () => ({ t: (key: string) => key, i18n: { language: 'en' } }) }))
vi.mock('@/containers/RenderMarkdown', () => ({ RenderMarkdown: () => null }))
vi.mock('@/hooks/useServiceHub', () => ({ useServiceHub: () => ({}) }))
vi.mock('./status', async importOriginal => ({ ...await importOriginal<typeof import('./status')>(), request: vi.fn() }))

const catalog = { models: [], roots: [], scanned_at: '' }
beforeEach(() => {
  vi.mocked(request).mockReset().mockResolvedValue({})
  useStrixLlamaNetwork.setState({ refresh: vi.fn() })
  useModelStore.setState({ catalog })
})
afterEach(() => {
  cleanup()
  localStorage.clear()
  useModelStore.setState(useModelStore.getInitialState(), true)
  useStrixLlamaNetwork.setState(useStrixLlamaNetwork.getInitialState(), true)
  useStrixLlamaStatus.setState(useStrixLlamaStatus.getInitialState(), true)
})

it('keeps startup opt-in across remounts and allows disabling it after the model is removed', () => {
  localStorage.setItem(LAST_MODEL_KEY, 'gone')
  const toggle = () => screen.getByRole('switch', { name: 'strixllama:config.startup.autoload' })
  const view = render(<ConfigurationView />)
  expect(toggle()).not.toBeChecked()
  fireEvent.click(toggle())
  expect(autoloadEnabled()).toBe(true)
  view.unmount()
  render(<ConfigurationView />)
  expect(toggle()).toBeChecked()
  fireEvent.click(toggle())
  expect(autoloadEnabled()).toBe(false)
  expect(localStorage.getItem(LAST_MODEL_KEY)).toBe('gone')
})

it('offers only the three supported reasoning levels on the Nano profile', async () => {
  const model = { id: 'nano', name: 'Nano', filename: 'nano.gguf', path: 'nano.gguf', size: 32, role: 'model', architecture: 'nemochonk' }
  const profile = { thinking: 'low', context: 131072, gpu_layers: 999, threads: 8, batch: 2048, ubatch: 512,
    mtp: false, draft: '', draft_max: 1, draft_min: 0.6, ngram_spec: false, kv: 'f16', flash_attention: 'on',
    qsa: false, trunk_decode_q6k: false, parallel: 1, kv_pool: 0, vision: false, mmproj: '',
    prompt_cache_disk: false, prompt_cache_disk_mib: 65536, host_experts: false, image_min_tokens: 0 }
  useModelStore.setState({ catalog: { ...catalog, models: [model] }, selected: model.id, profile, saved: profile,
    companions: { draft: null, draft_head: false, mmproj: false, thinking_levels: ['low', 'high', 'max'] } })
  render(<TooltipProvider><ConfigurationView /></TooltipProvider>)
  fireEvent.keyDown(screen.getByRole('button', { name: 'strixllama:config.generation.thinking' }), { key: 'Enter' })
  const options = await screen.findAllByRole('menuitem')
  expect(options.map(option => option.textContent)).toEqual(['low', 'high', 'max'].map(level => `strixllama:config.generation.thinkingLevel.${level}`))
  fireEvent.click(options[2])
  expect(useModelStore.getState().profile?.thinking).toBe('max')
})

function plannedModel(architecture: string, draft = '') {
  const model = { id: architecture, name: architecture, filename: 'local.gguf', path: 'local.gguf', size: 32, role: 'model', architecture }
  const glimmer = architecture === 'muse-glimmer'
  const profile = { thinking: glimmer ? 'xhigh' : 'low', context: 65536, gpu_layers: 999, threads: 8, batch: 2048, ubatch: glimmer ? 2048 : 1024,
    mtp: !glimmer, draft, draft_max: glimmer ? 15 : 3, draft_min: 0, ngram_spec: false, kv: 'f16', flash_attention: 'on',
    qsa: false, trunk_decode_q6k: false, parallel: 1, kv_pool: 0, vision: false, mmproj: '',
    prompt_cache_disk: false, prompt_cache_disk_mib: 65536, host_experts: false, image_min_tokens: 0 }
  const models = [model, { ...model, id: 'other', role: 'draft', architecture: 'dflash', path: 'other.gguf' }]
  if (draft) models.push({ ...model, id: 'draft', role: 'draft', architecture: 'dflash', filename: draft, path: draft })
  useModelStore.setState({ catalog: { ...catalog, models }, selected: model.id, profile, saved: profile,
    companions: { draft: draft || null, draft_head: false, mmproj: false, mtp_file: glimmer, mtp_builtin: !glimmer,
      draft_paths: draft ? [draft] : [], thinking_levels: glimmer ? ['low', 'medium', 'high', 'xhigh'] : ['low', 'high', 'max'],
      fit: glimmer ? { contexts: [32768, 65536], gpu_budget: 21000000000 }
        : { contexts: [], gpu_budget: 64000000000, error: 'nano_carve', params: { carve: 32 } } } })
  render(<TooltipProvider><ConfigurationView /></TooltipProvider>)
}

it('offers only fitting contexts and the matching optional DFlash file', async () => {
  plannedModel('muse-glimmer', 'matched.gguf')
  const toggle = screen.getByRole('switch', { name: 'strixllama:config.glimmer.toggle' })
  expect(toggle).not.toBeChecked()
  expect(toggle).toBeEnabled()
  fireEvent.click(toggle)
  expect(useModelStore.getState().profile?.mtp).toBe(true)
  expect(screen.getByLabelText('strixllama:config.speculative.draftMax')).toHaveAttribute('max', '15')
  expect(screen.getByRole('button', { name: 'strixllama:config.speculative.draftModel' })).toHaveTextContent('matched.gguf')
  fireEvent.keyDown(screen.getByRole('button', { name: 'strixllama:config.context.length' }), { key: 'Enter' })
  expect((await screen.findAllByRole('menuitem')).map(item => item.textContent)).toEqual([32768, 65536].map(size => size.toLocaleString()))
})

it('shows the fixed Glimmer read-in batch used by the memory estimate', () => {
  plannedModel('muse-glimmer')
  fireEvent.click(screen.getByText('strixllama:config.advanced.title'))
  for (const key of ['batch', 'ubatch']) {
    const field = screen.getByLabelText(`strixllama:config.advanced.${key}`)
    expect(field).toBeDisabled()
    expect(field).toHaveValue(2048)
  }
})

it('does not offer an unrelated drafter or a thinking-off option for Glimmer', async () => {
  plannedModel('muse-glimmer')
  expect(screen.getByRole('switch', { name: 'strixllama:config.glimmer.toggle' })).toBeDisabled()
  fireEvent.keyDown(screen.getByRole('button', { name: 'strixllama:config.generation.thinking' }), { key: 'Enter' })
  expect((await screen.findAllByRole('menuitem')).map(item => item.textContent)).toEqual(
    ['low', 'medium', 'high', 'xhigh'].map(level => `strixllama:config.generation.thinkingLevel.${level}`))
})

it('explains insufficient Nano memory and shows its embedded head and license', () => {
  plannedModel('nemochonk')
  expect(screen.getByText('strixllama:errors.nano_carve')).toBeVisible()
  expect(screen.getByText('strixllama:config.nemo.card')).toBeVisible()
  expect(screen.getByRole('button', { name: 'strixllama:config.context.length' })).toBeDisabled()
  expect(screen.getByRole('switch', { name: 'strixllama:config.speculative.mtp' })).toBeChecked()
  expect(screen.getByRole('switch', { name: 'strixllama:config.context.hostExperts' })).toBeDisabled()
})

it('checks fit before stopping the loaded model', async () => {
  const model = { id: 'nano', name: 'Nano', filename: 'nano.gguf', path: 'nano.gguf', size: 32, role: 'model', architecture: 'nemochonk' }
  useModelStore.setState({ catalog: { ...catalog, models: [model] }, selected: model.id })
  useStrixLlamaStatus.setState({ status: { status: 'ready', endpoint: '', runtime: '', identity: { pid: 123 } } })
  vi.mocked(request).mockResolvedValue({ companions: { fit: { contexts: [], error: 'nano_carve', params: { carve: 32 } } } })
  expect(await useModelStore.getState().load('nano')).toBe(false)
  expect(await useModelStore.getState().reload()).toBe(false)
  expect(vi.mocked(request).mock.calls.map(args => args[0])).toEqual(['profile', 'profile'])
  expect(String(useModelStore.getState().error)).toContain('nano_carve')
})

it('offers the pinned Glimmer card with images selected and DFlash opt-in', async () => {
  const files = ['model', 'projection', 'draft'].map(role => ({ name: `${role}.gguf`, role, size: 100, required: role === 'model' }))
  const model = { id: 'glimmer', name: 'Muse Glimmer 1.5 30B', owner: 'meta-models', repo: 'Muse-Glimmer-1.5-30B-GGUF',
    variant: 'INT4-Q4_K', commit: 'pinned', catalog_variants_only: true, capabilities: ['images', 'dflash'], files, fits: true }
  vi.mocked(request).mockResolvedValueOnce({ models: [model], active: null, jobs: [], drives: [], sources: { hf: 'HF' } })
  render(<TooltipProvider><DownloadsView /></TooltipProvider>)
  const draft = await screen.findByRole('switch', { name: 'strixllama:dl.with.dflash' })
  expect(draft).not.toBeChecked()
  expect(screen.getByRole('switch', { name: 'strixllama:dl.with.projection' })).toBeChecked()
  expect(request).toHaveBeenCalledWith('dl_readme', expect.objectContaining({ commit: 'pinned' }))
  expect(vi.mocked(request).mock.calls.map(args => args[0])).not.toContain('dl_repo')
  fireEvent.click(draft)
  expect(draft).toBeChecked()
})

it('shows all four pinned Nano parts, the licence and a removable projector', async () => {
  const files = [19182656, 23957866624, 23957866656, 7247931424, 3375478816].map((size, index) => ({
    name: `part${index}.gguf`, role: index < 4 ? 'model' : 'projection', size, required: index < 4,
  }))
  const model = { id: 'nano', name: 'Mistral 5 Nano Preview', owner: 'Rulith', repo: 'NemoChonk-Nano-95B-A7B-Preview-Rulith-GGUF',
    variant: 'MXFP4-Q8_0', commit: 'a'.repeat(40), catalog_variants_only: true, license: 'LICENSE.md', capabilities: ['images', 'tools', 'mtp'], files, fits: true }
  vi.mocked(request).mockResolvedValueOnce({ models: [model], active: null, jobs: [], drives: [], sources: { hf: 'HF' } })
  render(<TooltipProvider><DownloadsView /></TooltipProvider>)
  expect(await screen.findByText('strixllama:config.nemo.card')).toBeVisible()
  expect(screen.getByRole('button', { name: 'strixllama:dl.license' })).toBeEnabled()
  expect(request).toHaveBeenCalledWith('dl_readme', expect.objectContaining({ commit: model.commit }))
  expect(vi.mocked(request).mock.calls.map(args => args[0])).not.toContain('dl_repo')
  fireEvent.click(screen.getByRole('button', { name: 'strixllama:dl.filesCount' }))
  const checks = screen.getAllByRole('checkbox')
  expect(checks).toHaveLength(5)
  for (const part of checks.slice(0, 4)) {
    expect(part).toBeChecked()
    expect(part).toBeDisabled()
  }
  expect(checks[4]).toBeChecked()
  fireEvent.click(screen.getByRole('switch', { name: 'strixllama:dl.with.projection' }))
  expect(checks[4]).not.toBeChecked()
})
