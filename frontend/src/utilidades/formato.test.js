import { describe, expect, it } from 'vitest'
import { formatearHora, numeroModelo } from './formato'

describe('formatearHora', () => {
  it('rellena con ceros', () => {
    expect(formatearHora(new Date(2026, 9, 10, 9, 5, 7))).toBe('09:05:07')
  })
})

describe('numeroModelo', () => {
  it('extrae el número del id', () => {
    expect(numeroModelo('modelo_02_autos')).toBe('02')
    expect(numeroModelo('modelo_10_sp500')).toBe('10')
  })

  it('devuelve guiones si el id no sigue la convención', () => {
    expect(numeroModelo('otro')).toBe('--')
    expect(numeroModelo(undefined)).toBe('--')
  })
})
