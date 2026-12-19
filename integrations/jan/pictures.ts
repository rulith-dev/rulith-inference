// The request already includes date notes and inline documents. Keep each turn
// intact and apply the same ordering on its first send and every replay.
export function picturesFirst(body: Record<string, unknown>) {
  if (!Array.isArray(body.messages)) return body

  const messages = body.messages.map((message) => {
    const { role, content } = message
    if ((role !== 'user' && role !== 'tool') || !Array.isArray(content)) return message
    const pictures = content.filter((part) => part.type === 'image_url')
    if (!pictures.length) return message
    const rest = content.filter((part) => part.type !== 'image_url')
    return { ...message, content: [...pictures, ...rest] }
  })
  return { ...body, messages }
}
