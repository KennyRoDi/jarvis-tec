import { describe, expect, it } from 'vitest'

import { mocks } from '../api/mocks'
import { estadoObjetivo, filasDesdeResumen, OPERACIONES, totalMediciones } from './PanelMetricas.logica'

const fila = (operacion, proveedor, p95, n = 3) => ({ operacion, proveedor, n, media_ms: 1, mediana_ms: 1, p95_ms: p95, ultima_ms: 1 })

describe('estadoObjetivo', () => {
  it('voz: cumple justo bajo 5 s y no en 5 s', () => {
    expect(OPERACIONES['voz.transcribir'].objetivoMs).toBe(5000)
    expect(estadoObjetivo('voz.transcribir', 4999.9)).toBe('cumple')
    expect(estadoObjetivo('voz.transcribir', 5000)).toBe('revisar')
  })

  it('imagen: 200 ms es el límite de 5 FPS', () => {
    expect(estadoObjetivo('vision.clasificar', 199.9)).toBe('cumple')
    expect(estadoObjetivo('vision.clasificar', 200)).toBe('revisar')
  })

  it('emoción, video y desconocidas no tienen objetivo de latencia', () => {
    expect(estadoObjetivo('vision.emocion', 10)).toBe('sin_objetivo')
    expect(estadoObjetivo('vision.video', 10)).toBe('sin_objetivo')
    expect(estadoObjetivo('otra', 10)).toBe('sin_objetivo')
    expect(estadoObjetivo('voz.transcribir', null)).toBe('sin_objetivo')
  })
})

describe('filasDesdeResumen', () => {
  it('ordena por operación del contrato y luego por proveedor, con nombre, objetivo y estado', () => {
    const filas = filasDesdeResumen({
      operaciones: [
        fila('vision.video', 'mock', 50), fila('otra.cosa', 'x', 1), fila('voz.transcribir', 'propio', 800),
        fila('vision.clasificar', 'propio', 250), fila('voz.transcribir', 'azure', 6000),
      ],
    })
    expect(filas.map((una) => `${una.operacion}/${una.proveedor}/${una.estado}`)).toEqual([
      'voz.transcribir/azure/revisar', 'voz.transcribir/propio/cumple', 'vision.clasificar/propio/revisar',
      'vision.video/mock/sin_objetivo', 'otra.cosa/x/sin_objetivo',
    ])
    expect(filas[1]).toMatchObject({ nombre: 'Voz a texto', objetivo: '< 5 s por audio corto', n: 3 })
    expect(filas[4]).toMatchObject({ nombre: 'otra.cosa', objetivo: '—' })
  })

  it('sin mediciones da una lista vacía', () => {
    expect(filasDesdeResumen({ operaciones: [] })).toEqual([])
    expect(filasDesdeResumen(null)).toEqual([])
    expect(totalMediciones([])).toBe(0)
  })

  it('funciona con el mock del contrato', async () => {
    const filas = filasDesdeResumen(await mocks.metricasLatencia())
    expect(filas.length).toBeGreaterThan(0)
    expect(totalMediciones(filas)).toBe(filas.reduce((suma, una) => suma + una.n, 0))
    expect(filas.every((una) => una.nombre && una.estado)).toBe(true)
  })
})
