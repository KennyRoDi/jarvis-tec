import { describe, expect, it } from 'vitest'
import { aceptaEntrada, estadoVisual, EVENTOS as E, ESTADOS as S, interrumpeVoz, transicion } from './maquinaNucleo'

describe('transicion', () => {
  it.each([
    [S.APAGADO, E.ENCENDER, S.ARRANCANDO],
    [S.APAGADO, E.OMITIR, S.REPOSO],
    [S.ARRANCANDO, E.SALUDAR, S.HABLANDO],
    [S.ARRANCANDO, E.OMITIR, S.REPOSO],
    [S.REPOSO, E.PULSAR_MIC, S.ESCUCHANDO],
    [S.REPOSO, E.ENVIAR_TEXTO, S.PENSANDO],
    [S.REPOSO, E.EJECUTAR_MODELO, S.PENSANDO],
    [S.ESCUCHANDO, E.SOLTAR_MIC, S.PENSANDO],
    [S.ESCUCHANDO, E.CANCELAR_MIC, S.REPOSO],
    [S.PENSANDO, E.RESPONDER, S.HABLANDO],
    [S.PENSANDO, E.FALLAR, S.HABLANDO],
    [S.HABLANDO, E.VOZ_TERMINADA, S.REPOSO],
    [S.HABLANDO, E.INTERRUMPIR, S.REPOSO],
  ])('%s + %s → %s', (desde, evento, hacia) => {
    expect(transicion(desde, evento)).toBe(hacia)
  })

  it('arranque completo: encender → saludo → reposo', () => {
    const recorrido = [E.ENCENDER, E.SALUDAR, E.VOZ_TERMINADA].reduce(
      (estados, evento) => [...estados, transicion(estados.at(-1), evento)],
      [S.APAGADO],
    )
    expect(recorrido).toEqual([S.APAGADO, S.ARRANCANDO, S.HABLANDO, S.REPOSO])
  })

  it('durante el arranque solo se puede saludar u omitir', () => {
    for (const evento of [E.PULSAR_MIC, E.ENVIAR_TEXTO, E.EJECUTAR_MODELO, E.RESPONDER, E.VOZ_TERMINADA, E.REINICIAR, E.ENCENDER]) {
      expect(transicion(S.ARRANCANDO, evento), evento).toBe(S.ARRANCANDO)
    }
    expect(transicion(S.APAGADO, E.SALUDAR)).toBe(S.APAGADO)
  })

  it('«Repetir arranque» vuelve a apagado desde reposo o cortando la voz, pero no a media interacción', () => {
    expect(transicion(S.REPOSO, E.REINICIAR)).toBe(S.APAGADO)
    expect(interrumpeVoz(S.HABLANDO, E.REINICIAR)).toBe(true)
    expect(transicion(S.HABLANDO, E.REINICIAR)).toBe(S.APAGADO)
    expect(transicion(S.ESCUCHANDO, E.REINICIAR)).toBe(S.ESCUCHANDO)
    expect(transicion(S.PENSANDO, E.REINICIAR)).toBe(S.PENSANDO)
  })

  it('ignora eventos que no aplican', () => {
    expect(transicion(S.PENSANDO, E.PULSAR_MIC)).toBe(S.PENSANDO)
    expect(transicion(S.ARRANCANDO, E.PULSAR_MIC)).toBe(S.ARRANCANDO)
    expect(transicion(S.APAGADO, E.ENVIAR_TEXTO)).toBe(S.APAGADO)
    expect(transicion(S.REPOSO, E.SOLTAR_MIC)).toBe(S.REPOSO)
    expect(transicion(S.REPOSO, 'EVENTO_INVENTADO')).toBe(S.REPOSO)
  })

  it('el micrófono no graba mientras JARVIS habla: primero interrumpe y luego escucha', () => {
    expect(interrumpeVoz(S.HABLANDO, E.PULSAR_MIC)).toBe(true)
    expect(transicion(S.HABLANDO, E.PULSAR_MIC)).toBe(S.ESCUCHANDO)
  })

  it('un comando o el formulario durante el habla también interrumpen', () => {
    expect(transicion(S.HABLANDO, E.ENVIAR_TEXTO)).toBe(S.PENSANDO)
    expect(transicion(S.HABLANDO, E.EJECUTAR_MODELO)).toBe(S.PENSANDO)
  })

  it('fuera de hablando nada interrumpe la voz', () => {
    expect(interrumpeVoz(S.REPOSO, E.PULSAR_MIC)).toBe(false)
    expect(interrumpeVoz(S.HABLANDO, E.VOZ_TERMINADA)).toBe(false)
  })
})

describe('aceptaEntrada', () => {
  it('solo en reposo y hablando', () => {
    expect(Object.values(S).filter(aceptaEntrada)).toEqual([S.REPOSO, S.HABLANDO])
  })
})

describe('estadoVisual', () => {
  it('apagado y arrancando se dibujan como reposo', () => {
    expect(estadoVisual(S.APAGADO)).toBe(S.REPOSO)
    expect(estadoVisual(S.ARRANCANDO)).toBe(S.REPOSO)
    expect(estadoVisual(S.PENSANDO)).toBe(S.PENSANDO)
  })
})
