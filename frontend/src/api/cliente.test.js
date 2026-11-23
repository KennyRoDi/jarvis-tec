import { afterEach, describe, expect, it, vi } from 'vitest'
import { CANCELADO, clasificarImagen, solicitar, TIEMPO_AGOTADO } from './cliente'

/** `fetch` falso que respeta el `signal`: responde `cuerpo` tras `demoraMs` o rechaza con AbortError si lo abortan. */
function fetchFalso({ demoraMs = 0, cuerpo = { ok: true }, demoraCuerpoMs = 0 } = {}) {
  return vi.fn((_ruta, { signal }) => new Promise((resolver, rechazar) => {
    const abortar = () => rechazar(Object.assign(new Error('abortado'), { name: 'AbortError' }))
    if (signal.aborted) return abortar()
    signal.addEventListener('abort', abortar)
    setTimeout(() => resolver({
      ok: true,
      status: 200,
      json: () => new Promise((listo, fallo) => {
        signal.addEventListener('abort', () => fallo(Object.assign(new Error('abortado'), { name: 'AbortError' })))
        setTimeout(() => listo(cuerpo), demoraCuerpoMs)
      }),
    }), demoraMs)
  }))
}

afterEach(() => {
  vi.useRealTimers()
  vi.unstubAllGlobals()
})

describe('solicitar (A11)', () => {
  it('responde el cuerpo', async () => {
    vi.stubGlobal('fetch', fetchFalso({ cuerpo: { clase: 'neutral' } }))
    await expect(solicitar('/api/x')).resolves.toEqual({ clase: 'neutral' })
  })

  it('cancelada por quien llama rechaza con CANCELADO, no con TIEMPO_AGOTADO', async () => {
    vi.stubGlobal('fetch', fetchFalso({ demoraMs: 1000 }))
    const control = new AbortController()
    const promesa = solicitar('/api/x', { signal: control.signal })
    control.abort()
    await expect(promesa).rejects.toMatchObject({ codigo: CANCELADO })
  })

  it('con el signal ya abortado no llega a esperar', async () => {
    vi.stubGlobal('fetch', fetchFalso({ demoraMs: 1000 }))
    const control = new AbortController()
    control.abort()
    await expect(solicitar('/api/x', { signal: control.signal })).rejects.toMatchObject({ codigo: CANCELADO })
  })

  it('el tiempo límite cubre también la lectura del cuerpo', async () => {
    vi.useFakeTimers()
    vi.stubGlobal('fetch', fetchFalso({ demoraMs: 10, demoraCuerpoMs: 5000 }))
    const promesa = solicitar('/api/x', { tiempoLimiteMs: 100 })
    const esperado = expect(promesa).rejects.toMatchObject({ codigo: TIEMPO_AGOTADO })
    await vi.advanceTimersByTimeAsync(200)
    await esperado
  })

  it('clasificarImagen pasa el signal a fetch', async () => {
    const falso = fetchFalso({ demoraMs: 1000 })
    vi.stubGlobal('fetch', falso)
    const control = new AbortController()
    const promesa = clasificarImagen(new Blob(['x'], { type: 'image/jpeg' }), { modelo: 'm', signal: control.signal })
    control.abort()
    await expect(promesa).rejects.toMatchObject({ codigo: CANCELADO })
    expect(falso.mock.calls[0][1].body.get('modelo')).toBe('m')
  })
})
