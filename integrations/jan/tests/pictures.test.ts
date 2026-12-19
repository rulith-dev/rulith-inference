import { afterEach, describe, expect, it, vi } from 'vitest'
import type { UIMessage } from '@ai-sdk/react'
import { convertToModelMessages, generateText, streamText } from 'ai'
import { newUserThreadContent } from '@/lib/completion'
import { coalesceMessagesForAlternation, CustomChatTransport } from '@/lib/custom-chat-transport'
import { convertThreadMessagesToUIMessages } from '@/lib/messages'
import { ModelFactory } from '@/lib/model-factory'
import { dateNote, withDateNotes } from './dates'
import { picturesFirst } from './pictures'

vi.mock('@/hooks/useServiceHub', () => ({
  useServiceStore: { getState: () => ({ serviceHub: {} }) },
}))
afterEach(() => { vi.unstubAllGlobals() })

const text = (text: string) => ({ type: 'text' as const, text })
const image = (data: string) => ({ type: 'image_url', image_url: { url: 'data:image/jpeg;base64,' + data } })
const first = image('YQ==')
const second = image('Yg==')
const question = text('Compare these.')
const documentText = text('File: report.txt\n' + 'word '.repeat(12000))

describe('picture placement in requests', () => {
  it.each([
    [[question, first], [first, question]],
    [[question, documentText, first], [first, question, documentText]],
    [[question, first, second], [first, second, question]],
    [[question, first, documentText, second], [first, second, question, documentText]],
    [[first, second], [first, second]],
  ])('keeps the pictures together before all text, case %#', (content, expected) => {
    const body = { messages: [{ role: 'user', name: 'me', content }], stream: true }
    const before = JSON.stringify(body)
    const out = picturesFirst(body)
    expect(out).toEqual({ messages: [{ role: 'user', name: 'me', content: expected }], stream: true })
    expect(picturesFirst(out)).toEqual(out)
    expect(JSON.stringify(body)).toBe(before)
  })

  it('keeps tool results paired and leaves plain strings and other roles alone', () => {
    const plain = { role: 'user', content: 'hello' }
    const assistant = { role: 'assistant', content: [question, first] }
    const tool = { role: 'tool', tool_call_id: 'a', content: [question, second, first] }
    const json = { role: 'tool', tool_call_id: 'b', content: JSON.stringify([question, first]) }
    expect(picturesFirst({ messages: [plain, assistant, tool, json] })).toEqual({
      messages: [plain, assistant, { ...tool, content: [second, first, question] }, json],
    })
  })

  it('orders the combined user message only for the local provider', async () => {
    const when = new Date(2026, 9, 24, 10)
    const metadata = { createdAt: when }
    const history: UIMessage[] = [
      { id: 'a', role: 'user', metadata, parts: [text('Context')] },
      { id: 'b', role: 'user', metadata, parts: [
        question, { type: 'file', mediaType: 'image/jpeg', url: first.image_url.url },
      ] },
    ]
    const combined = text(dateNote(when) + '\n\nContext\n\nCompare these.')
    expect(JSON.parse(await send(history, true)).messages).toEqual([
      { role: 'user', content: [first, combined] },
    ])
    expect(JSON.parse(await send(history, true, 'other')).messages).toEqual([
      { role: 'user', content: [combined, first] },
    ])
  })

  it('preserves a tool output serialized as JSON without interpreting it as a picture', async () => {
    const output = [text('result'), { type: 'image', data: 'YQ==', mimeType: 'image/jpeg' }]
    const raw = await send([
      { id: 'ask', role: 'user', parts: [question] },
      { id: 'tool', role: 'assistant', parts: [{
        type: 'tool-read', toolCallId: 'call', state: 'output-available', input: {}, output,
      }] },
    ], true)
    expect(JSON.parse(raw).messages[2]).toMatchObject({
      role: 'tool', tool_call_id: 'call', content: JSON.stringify(output),
    })
  })

  it('sends saved text-first threads without changing the display or earlier request bytes', async () => {
    const when = new Date(2026, 9, 24, 10)
    const saved = newUserThreadContent('thread', 'Compare these.', [
      { type: 'image', name: 'a.jpg', base64: 'YQ==', mimeType: 'image/jpeg' },
      { type: 'document', name: 'report.txt', injectionMode: 'inline', inlineContent: 'contents' },
      { type: 'image', name: 'b.jpg', base64: 'Yg==', mimeType: 'image/jpeg' },
    ], 'old')
    saved.created_at = when.getTime()
    const stored = JSON.stringify([saved])
    const [loaded] = convertThreadMessagesToUIMessages(JSON.parse(stored))
    expect(loaded.parts.map((p) => p.type)).toEqual(['text', 'file', 'file'])
    const original = JSON.stringify(loaded)
    const prompt = saved.content[0].text!.value
    const full = prompt + '\n\nFile: report.txt\ncontents'
    const alone = await send([loaded], false)
    expect(JSON.parse(alone).messages).toEqual([
      { role: 'user', content: [first, second, text(dateNote(when) + '\n\n' + full)] },
    ])

    // A later message on the same day gets no date note and shares its parts with the UI.
    const reply: UIMessage = { id: 'reply', role: 'assistant', parts: [{ type: 'text', text: 'ok' }] }
    const history: UIMessage[] = [
      { id: 'start', role: 'user', parts: [text('hello')], metadata: { createdAt: when } },
      reply, loaded,
    ]
    const before = await send(history, true)
    const messages = JSON.parse(before).messages
    expect(messages[2]).toEqual({ role: 'user', content: [first, second, text(full)] })
    const after = await send([...history, { ...reply, id: 'answer' }, { ...loaded, id: 'next' }], true)
    const prefix = '"messages":' + JSON.stringify(messages).slice(0, -1)
    expect(before).toContain(prefix + ']')
    expect(after).toContain(prefix + ',')
    expect(JSON.parse(after).messages[4]).toEqual(messages[2])
    expect(JSON.stringify(loaded)).toBe(original)
  })
})

// Exercise the actual request serializer with a local fetch stub for both send paths.
async function send(history: UIMessage[], stream: boolean, provider = 'strixllama') {
  let raw = ''
  vi.stubGlobal('fetch', async (_: unknown, init: RequestInit) => {
    raw = String(init.body)
    const choice = { index: 0, finish_reason: 'stop' }
    if (stream) {
      const chunk = { choices: [{ ...choice, delta: { content: 'ok' } }] }
      return new Response('data: ' + JSON.stringify(chunk) + '\n\ndata: [DONE]\n\n', {
        headers: { 'Content-Type': 'text/event-stream' },
      })
    }
    return Response.json({ choices: [{ ...choice, message: { role: 'assistant', content: 'ok' } }] })
  })
  const model = await ModelFactory.createModel('fixture', {
    provider, base_url: 'https://fixture.invalid/v1', active: true, settings: [], models: [],
  })
  const expanded = new CustomChatTransport().mapUserInlineAttachments(withDateNotes(history))
  const messages = await convertToModelMessages(coalesceMessagesForAlternation(expanded))
  const options = { model, messages, maxRetries: 0 }
  if (stream) await streamText(options).text
  else await generateText(options)
  if (provider === 'strixllama') expect(JSON.parse(raw).cache_prompt).toBe(true)
  return raw
}
