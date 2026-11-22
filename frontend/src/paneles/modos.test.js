import { describe, expect, it } from 'vitest'
import { esModo, MODO_ASISTENTE, MODOS } from './modos'
import { PANELES } from './index'

describe('modos de la interfaz (Etapa 2)', () => {
  it('ids únicos, el asistente primero y cada modo nuevo con su panel y su tarea del backlog', () => {
    const ids = MODOS.map((modo) => modo.id)
    expect(new Set(ids).size).toBe(ids.length)
    expect(ids[0]).toBe(MODO_ASISTENTE)
    expect(Object.keys(PANELES).sort()).toEqual(ids.filter((id) => id !== MODO_ASISTENTE).sort())
    for (const modo of MODOS.filter((candidato) => candidato.id !== MODO_ASISTENTE)) {
      expect(modo.tarea, modo.id).toMatch(/^[AV]-\d{2}$/)
    }
  })

  it('esModo rechaza valores desconocidos', () => {
    expect(esModo('imagen')).toBe(true)
    expect(esModo('otro')).toBe(false)
    expect(esModo(undefined)).toBe(false)
  })
})
