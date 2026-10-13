import { describe, expect, it } from 'vitest'
import {
  beatSimulado,
  capas,
  caracteresVisibles,
  despliegue,
  envolventeBeat,
  salidaCubica,
  finDespliegue,
  inicioLinea,
  linea,
  MOMENTOS,
  progresoEntre,
} from './lineaTiempo'

describe('progresoEntre y salidaCubica', () => {
  it('progresoEntre es lineal y se recorta a 0–1', () => {
    expect(progresoEntre(0, 1, 3)).toBe(0)
    expect(progresoEntre(2, 1, 3)).toBe(0.5)
    expect(progresoEntre(5, 1, 3)).toBe(1)
  })

  it('salidaCubica es una salida cúbica', () => {
    expect(salidaCubica(0)).toBe(0)
    expect(salidaCubica(1)).toBe(1)
    expect(salidaCubica(0.5)).toBeCloseTo(0.875)
  })
})

describe('línea de tiempo', () => {
  it('la línea cruza en 0.6 s, parpadea entre 0.8 y 1.5 s y se apaga a los 2.3 s', () => {
    expect(linea(0.6).escala).toBe(1)
    expect(linea(0.85).opacidad).toBe(0.12)
    expect(linea(1.0).opacidad).toBe(1)
    expect(linea(2.3).opacidad).toBe(0)
  })

  it('las capas siguen los tiempos del storyboard', () => {
    expect(capas(1.2).radioReticula).toBe(0)
    expect(capas(3).radioReticula).toBe(820)
    expect(capas(3.6).opacidadSombra).toBe(0)
    expect(capas(8).progreso).toBe(0)
    expect(capas(11).progreso).toBe(0.5)
    expect(capas(14).progreso).toBe(1)
    expect(capas(14.4).opacidadRegistro).toBe(0)
    expect(capas(17.2).opacidadOmitir).toBe(0)
    expect(capas(20).volumen).toBe(0)
  })

  it('el beat entra a los 3 s y se apaga a los 19.6 s; el simulado late cada 0.5 s', () => {
    expect(envolventeBeat(2.9)).toBe(0)
    expect(envolventeBeat(10)).toBe(1)
    expect(envolventeBeat(19.6)).toBe(0)
    expect(beatSimulado(2)).toBe(0)
    expect(beatSimulado(3.5)).toBe(1)
    expect(beatSimulado(3.75)).toBeLessThan(0.15)
  })

  it('el saludo es a los 18 s y la secuencia dura 20.2 s', () => {
    expect(MOMENTOS.SALUDO).toBe(18)
    expect(MOMENTOS.FIN).toBe(20.2)
  })
})

describe('registro', () => {
  it('una línea cada 0.6 s desde los 3 s, tecleada en 0.42 s', () => {
    expect(inicioLinea(0)).toBe(3)
    expect(inicioLinea(7)).toBeCloseTo(7.2)
    expect(caracteresVisibles(2.9, 0, 40)).toBe(-1)
    expect(caracteresVisibles(3.22, 0, 40)).toBe(20)
    expect(caracteresVisibles(3.5, 0, 40)).toBe(40)
  })
})

describe('despliegue', () => {
  const desde = { desplazamientoX: 300, desplazamientoY: -100 }
  const fijo = () => 0.9

  it('cada elemento empieza 0.28 s después del anterior', () => {
    expect(despliegue(14, 0, desde)).toEqual({ oculto: true })
    expect(despliegue(14.27, 1, desde)).toEqual({ oculto: true })
    expect(despliegue(14.3, 1, desde).oculto).toBe(false)
  })

  it('sale del centro del núcleo con escala 0.15 y llega a su lugar', () => {
    const inicio = despliegue(14.001, 0, desde, fijo)
    expect(inicio.x).toBeCloseTo(300, -1)
    expect(inicio.escala).toBeCloseTo(0.15, 1)
    const llegada = despliegue(14.69, 0, desde, fijo)
    expect(llegada.glitch).toBe(false)
    expect(llegada.escala).toBeGreaterThan(0.99)
  })

  it('tiene glitch entre 0.7 y 1.15 s y luego se limpia', () => {
    expect(despliegue(14.8, 0, desde, fijo)).toMatchObject({ glitch: true, opacidad: 1 })
    expect(despliegue(14.8, 0, desde, () => 0.1)).toMatchObject({ glitch: true, opacidad: 0.35 })
    expect(despliegue(15.15, 0, desde)).toBeNull()
  })

  it('los 11 elementos terminan antes del saludo', () => {
    expect(finDespliegue(11)).toBeCloseTo(17.95)
    expect(finDespliegue(11)).toBeLessThan(MOMENTOS.SALUDO)
  })
})
