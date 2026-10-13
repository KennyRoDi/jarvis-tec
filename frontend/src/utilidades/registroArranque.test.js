import { describe, expect, it } from 'vitest'
import { lineasRegistro, prefijo, saludoArranque } from './registroArranque'

const TODO_BIEN = {
  salud: { ok: true, version: '0.1.0' },
  modelos: { ok: true, total: 10, entrenados: 10 },
  camara: 'concedido',
  microfono: 'concedido',
}

describe('prefijo', () => {
  it('rellena con puntos hasta el ancho del diseño', () => {
    expect(prefijo('CONECTANDO API REST')).toBe('> CONECTANDO API REST ....................... ')
    expect(prefijo('CONECTANDO API REST')).toHaveLength(46)
  })
})

describe('lineasRegistro', () => {
  it('sin resultados: 7 líneas en espera', () => {
    const lineas = lineasRegistro({})
    expect(lineas).toHaveLength(7)
    expect(lineas.every((linea) => linea.pendiente && linea.estado === '....' && !linea.aviso)).toBe(true)
  })

  it('todo en orden: sin avisos y con datos reales', () => {
    const lineas = lineasRegistro(TODO_BIEN)
    expect(lineas.map((linea) => linea.estado)).toEqual(['OK', 'EN LÍNEA', '10/10 ENTRENADOS', 'OK', 'OK', 'LISTO', 'LISTO'])
    expect(lineas[0].prefijo).toContain('v0.1.0')
    expect(lineas.some((linea) => linea.aviso)).toBe(false)
  })

  it('modelos pendientes: agrega la advertencia en ámbar', () => {
    const lineas = lineasRegistro({ ...TODO_BIEN, modelos: { ok: true, total: 10, entrenados: 9 } })
    expect(lineas).toHaveLength(8)
    expect(lineas[2].estado).toBe('9/10 ENTRENADOS')
    expect(lineas[3]).toMatchObject({ estado: '1 MODELO PENDIENTE', aviso: true })
  })

  it('backend caído: API, modelos y agentes en ámbar', () => {
    const lineas = lineasRegistro({ ...TODO_BIEN, salud: { ok: false }, modelos: { ok: false } })
    expect(lineas[0]).toMatchObject({ estado: 'OK', aviso: false })
    expect(lineas[0].prefijo).toContain('v—')
    expect(lineas[1]).toMatchObject({ estado: 'SIN CONEXIÓN', aviso: true })
    expect(lineas[2]).toMatchObject({ estado: 'NO DISPONIBLE', aviso: true })
    expect(lineas.slice(-2).map((linea) => linea.estado)).toEqual(['NO DISPONIBLE', 'NO DISPONIBLE'])
  })

  it('permisos denegados o sin respuesta en ámbar', () => {
    const lineas = lineasRegistro({ ...TODO_BIEN, camara: 'denegado', microfono: 'sin_respuesta' })
    expect(lineas[3]).toMatchObject({ estado: 'DENEGADO', aviso: true })
    expect(lineas[4]).toMatchObject({ estado: 'SIN RESPUESTA', aviso: true })
    expect(lineas[5]).toMatchObject({ estado: 'NO DISPONIBLE', aviso: true })
  })
})

describe('saludoArranque', () => {
  it('cambia según lo que falló', () => {
    expect(saludoArranque(TODO_BIEN)).toBe('Sistemas en línea. Bienvenido.')
    expect(saludoArranque({ ...TODO_BIEN, camara: 'denegado' })).toBe('Sistemas en línea con advertencias.')
    expect(saludoArranque({ ...TODO_BIEN, salud: { ok: false } })).toBe('Sin conexión con el backend.')
  })
})
