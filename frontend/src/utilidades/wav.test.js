import { describe, expect, it } from 'vitest'
import { codificarWav, duracionMs, remuestrear, unirBloques } from './wav'

const texto = (vista, desde, largo) => String.fromCharCode(...Array.from({ length: largo }, (_, indice) => vista.getUint8(desde + indice)))

describe('codificarWav', () => {
  it('escribe un encabezado PCM 16 bits mono de 44 bytes', () => {
    const buffer = codificarWav(new Float32Array(160), 16000)
    const vista = new DataView(buffer)
    expect(buffer.byteLength).toBe(44 + 320)
    expect(texto(vista, 0, 4)).toBe('RIFF')
    expect(vista.getUint32(4, true)).toBe(36 + 320)
    expect(texto(vista, 8, 8)).toBe('WAVEfmt ')
    expect(vista.getUint16(20, true)).toBe(1) // PCM
    expect(vista.getUint16(22, true)).toBe(1) // mono
    expect(vista.getUint32(24, true)).toBe(16000)
    expect(vista.getUint32(28, true)).toBe(32000)
    expect(vista.getUint16(32, true)).toBe(2)
    expect(vista.getUint16(34, true)).toBe(16)
    expect(texto(vista, 36, 4)).toBe('data')
    expect(vista.getUint32(40, true)).toBe(320)
  })

  it('convierte las muestras a enteros de 16 bits y recorta fuera de −1…1', () => {
    const vista = new DataView(codificarWav(Float32Array.from([0, 1, -1, 0.5, 2, -3])))
    const valores = Array.from({ length: 6 }, (_, indice) => vista.getInt16(44 + indice * 2, true))
    expect(valores).toEqual([0, 32767, -32768, 16383, 32767, -32768])
  })
})

describe('remuestrear', () => {
  it('de 48 kHz a 16 kHz promedia de 3 en 3', () => {
    const salida = remuestrear(Float32Array.from([0.3, 0.3, 0.3, -0.6, 0, 0]), 48000, 16000)
    expect(salida).toHaveLength(2)
    expect(salida[0]).toBeCloseTo(0.3)
    expect(salida[1]).toBeCloseTo(-0.2)
  })

  it('con razón no entera conserva la duración', () => {
    const entrada = new Float32Array(44100).fill(0.25) // 1 s a 44.1 kHz
    const salida = remuestrear(entrada, 44100, 16000)
    expect(duracionMs(salida.length, 16000)).toBeCloseTo(1000, -1)
    expect(salida.every((muestra) => Math.abs(muestra - 0.25) < 1e-6)).toBe(true)
  })

  it('al subir interpola en línea recta', () => {
    expect(Array.from(remuestrear(Float32Array.from([0, 1]), 8000, 16000))).toEqual([0, 0.5, 1, 1])
  })

  it('a la misma frecuencia devuelve una copia', () => {
    const entrada = Float32Array.from([0.1, 0.2])
    const salida = remuestrear(entrada, 16000, 16000)
    expect(Array.from(salida)).toEqual(Array.from(entrada))
    expect(salida).not.toBe(entrada)
  })
})

it('unirBloques concatena en orden', () => {
  expect(Array.from(unirBloques([Float32Array.from([1, 2]), Float32Array.from([3])]))).toEqual([1, 2, 3])
})
