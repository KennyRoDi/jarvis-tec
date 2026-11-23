import { describe, expect, it, vi } from 'vitest'

import { mocks } from '../api/mocks'
import {
  agregarAlHistorial, describirInfoVoz, describirIntencion, formatoMs, MAX_BYTES, MAX_HISTORIAL,
  transcribirEInterpretar, validarArchivoAudio,
} from './PanelAudio.logica'

const archivo = (type, size = 1000) => ({ type, size })

describe('validarArchivoAudio', () => {
  it.each(['audio/wav', 'audio/x-wav', 'audio/wave', 'audio/webm;codecs=opus', 'audio/ogg', 'AUDIO/WAV'])('acepta %s', (tipo) => {
    expect(validarArchivoAudio(archivo(tipo))).toBeNull()
  })

  it.each(['audio/mpeg', 'audio/mp4', 'video/webm', ''])('rechaza %s', (tipo) => {
    expect(validarArchivoAudio(archivo(tipo))).toMatch(/Formato no soportado/)
  })

  it('rechaza vacío y más de 5 MB, y acepta justo 5 MB', () => {
    expect(MAX_BYTES).toBe(5242880)
    expect(validarArchivoAudio(archivo('audio/wav', 0))).toMatch(/vacío/)
    expect(validarArchivoAudio(archivo('audio/wav', 5242880))).toBeNull()
    expect(validarArchivoAudio(archivo('audio/wav', 5242881))).toMatch(/5.0 MB; el máximo es 5 MB/)
    expect(validarArchivoAudio(null)).toMatch(/ningún archivo/)
  })
})

describe('transcribirEInterpretar', () => {
  it('arma la fila con la transcripción, las dos latencias y la intención', async () => {
    const api = {
      transcribir: vi.fn(async () => ({ texto: ' jarvis precio del bitcoin para mañana ', confianza: 0.93, proveedor: 'propio', duracion_s: 2.4, latencia_ms: 490.2 })),
      interpretarComando: vi.fn(async () => ({ reconocido: true, modelo: 'bitcoin', parametros: { dias_adelante: 1 } })),
    }
    const tiempos = [1000, 1612.4]
    const fila = await transcribirEInterpretar('blob', 'grabado', api, () => tiempos.shift())
    expect(api.transcribir).toHaveBeenCalledWith('blob')
    expect(api.interpretarComando).toHaveBeenCalledWith('jarvis precio del bitcoin para mañana')
    expect(fila).toEqual({
      origen: 'grabado', texto: 'jarvis precio del bitcoin para mañana', confianza: 0.93, proveedor: 'propio',
      duracionS: 2.4, latenciaServidorMs: 490.2, idaYVueltaMs: 612,
      intencion: { reconocido: true, modelo: 'bitcoin', resumen: 'bitcoin · dias_adelante: 1' },
    })
  })

  it('sin texto no interpreta nada', async () => {
    const api = { transcribir: async () => ({ texto: '  ', confianza: 0 }), interpretarComando: vi.fn() }
    const fila = await transcribirEInterpretar('blob', 'archivo', api, () => 0)
    expect(api.interpretarComando).not.toHaveBeenCalled()
    expect(fila.texto).toBe('')
    expect(fila.intencion).toEqual({ reconocido: false, modelo: null, resumen: 'no se entendió el audio' })
    expect(fila.proveedor).toBe('—')
  })

  it('deja pasar el error de la API (el panel lo muestra)', async () => {
    const error = new Error('Sin conexión con el backend.')
    const api = { transcribir: async () => { throw error }, interpretarComando: vi.fn() }
    await expect(transcribirEInterpretar('blob', 'grabado', api)).rejects.toBe(error)
  })

  it('funciona con los mocks del contrato', async () => {
    const fila = await transcribirEInterpretar(new Blob(['x'], { type: 'audio/wav' }), 'grabado', mocks)
    expect(fila.proveedor).toBe('mock')
    expect(fila.intencion.modelo).toBe('bitcoin')
  }, 5000)
})

describe('describirIntencion', () => {
  it('no reconocido es «sin comando»', () => {
    expect(describirIntencion({ reconocido: false, modelo: null, parametros: {} })).toEqual({ reconocido: false, modelo: null, resumen: 'sin comando' })
  })

  it('sin parámetros es solo el modelo', () => {
    expect(describirIntencion({ reconocido: true, modelo: 'vino', parametros: {} }).resumen).toBe('vino')
  })
})

describe('historial, info y formato', () => {
  it(`guarda las últimas ${MAX_HISTORIAL}, la nueva primero`, () => {
    let historial = []
    for (let numero = 1; numero <= 7; numero += 1) historial = agregarAlHistorial(historial, numero)
    expect(historial).toEqual([7, 6, 5, 4, 3])
  })

  it('describe la info de voz con y sin modelo propio', () => {
    expect(describirInfoVoz(null)).toEqual({ proveedor: '—', modelo: 'consultando…' })
    expect(describirInfoVoz({ proveedor: 'azure', modelo: { nombre: null, disponible: false } }).modelo).toBe('modelo propio no descargado')
    expect(describirInfoVoz({ proveedor: 'propio', modelo: { nombre: 'xlsr', disponible: true, cer_val: 0.0936, wer_val: 0.4605 } }))
      .toEqual({ proveedor: 'propio', modelo: 'xlsr · CER 0.094 · WER 0.461' })
    expect(describirInfoVoz({ proveedor: 'propio', modelo: { nombre: 'xlsr', disponible: true, cer_val: null, wer_val: null } }).modelo).toBe('xlsr')
  })

  it('formatea milisegundos', () => {
    expect([formatoMs(490.2), formatoMs(999.6), formatoMs(1667.9), formatoMs(null)]).toEqual(['490 ms', '1000 ms', '1.67 s', '—'])
  })
})
