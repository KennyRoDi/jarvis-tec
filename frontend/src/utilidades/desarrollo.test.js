import { describe, expect, it } from 'vitest'
import { leerParametrosDesarrollo } from './desarrollo'

describe('leerParametrosDesarrollo', () => {
  it('lee los parámetros del prototipo', () => {
    expect(leerParametrosDesarrollo('?model=7&run=1&err=noface&boot=off')).toEqual({
      modelo: 7,
      ejecutar: true,
      error: 'noface',
      sinArranque: true,
    })
  })

  it('ignora valores inválidos', () => {
    expect(leerParametrosDesarrollo('?model=abc&run=si&err=otro')).toEqual({
      modelo: null,
      ejecutar: false,
      error: null,
      sinArranque: false,
    })
  })
})
