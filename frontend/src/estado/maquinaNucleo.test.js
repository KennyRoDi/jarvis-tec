import { describe, expect, it } from 'vitest'
import { aceptaEntrada, estadoVisual, EVENTOS, ESTADOS, interrumpeVoz, transicion } from './maquinaNucleo'

describe('transicion', () => {
  it.each([
    [ESTADOS.APAGADO, EVENTOS.ENCENDER, ESTADOS.ARRANCANDO],
    [ESTADOS.APAGADO, EVENTOS.OMITIR, ESTADOS.REPOSO],
    [ESTADOS.ARRANCANDO, EVENTOS.SALUDAR, ESTADOS.HABLANDO],
    [ESTADOS.ARRANCANDO, EVENTOS.OMITIR, ESTADOS.REPOSO],
    [ESTADOS.REPOSO, EVENTOS.PULSAR_MIC, ESTADOS.ESCUCHANDO],
    [ESTADOS.REPOSO, EVENTOS.ENVIAR_TEXTO, ESTADOS.PENSANDO],
    [ESTADOS.REPOSO, EVENTOS.EJECUTAR_MODELO, ESTADOS.PENSANDO],
    [ESTADOS.ESCUCHANDO, EVENTOS.SOLTAR_MIC, ESTADOS.PENSANDO],
    [ESTADOS.ESCUCHANDO, EVENTOS.CANCELAR_MIC, ESTADOS.REPOSO],
    [ESTADOS.PENSANDO, EVENTOS.RESPONDER, ESTADOS.HABLANDO],
    [ESTADOS.PENSANDO, EVENTOS.FALLAR, ESTADOS.HABLANDO],
    [ESTADOS.HABLANDO, EVENTOS.VOZ_TERMINADA, ESTADOS.REPOSO],
    [ESTADOS.HABLANDO, EVENTOS.INTERRUMPIR, ESTADOS.REPOSO],
  ])('%s + %s → %s', (desde, evento, hacia) => {
    expect(transicion(desde, evento)).toBe(hacia)
  })

  it('arranque completo: encender → saludo → reposo', () => {
    const recorrido = [EVENTOS.ENCENDER, EVENTOS.SALUDAR, EVENTOS.VOZ_TERMINADA].reduce(
      (estados, evento) => [...estados, transicion(estados.at(-1), evento)],
      [ESTADOS.APAGADO],
    )
    expect(recorrido).toEqual([ESTADOS.APAGADO, ESTADOS.ARRANCANDO, ESTADOS.HABLANDO, ESTADOS.REPOSO])
  })

  it('durante el arranque solo se puede saludar u omitir', () => {
    for (const evento of [EVENTOS.PULSAR_MIC, EVENTOS.ENVIAR_TEXTO, EVENTOS.EJECUTAR_MODELO, EVENTOS.RESPONDER, EVENTOS.VOZ_TERMINADA, EVENTOS.REINICIAR, EVENTOS.ENCENDER]) {
      expect(transicion(ESTADOS.ARRANCANDO, evento), evento).toBe(ESTADOS.ARRANCANDO)
    }
    expect(transicion(ESTADOS.APAGADO, EVENTOS.SALUDAR)).toBe(ESTADOS.APAGADO)
  })

  it('«Repetir arranque» vuelve a apagado desde reposo o cortando la voz, pero no a media interacción', () => {
    expect(transicion(ESTADOS.REPOSO, EVENTOS.REINICIAR)).toBe(ESTADOS.APAGADO)
    expect(interrumpeVoz(ESTADOS.HABLANDO, EVENTOS.REINICIAR)).toBe(true)
    expect(transicion(ESTADOS.HABLANDO, EVENTOS.REINICIAR)).toBe(ESTADOS.APAGADO)
    expect(transicion(ESTADOS.ESCUCHANDO, EVENTOS.REINICIAR)).toBe(ESTADOS.ESCUCHANDO)
    expect(transicion(ESTADOS.PENSANDO, EVENTOS.REINICIAR)).toBe(ESTADOS.PENSANDO)
  })

  it('ignora eventos que no aplican', () => {
    expect(transicion(ESTADOS.PENSANDO, EVENTOS.PULSAR_MIC)).toBe(ESTADOS.PENSANDO)
    expect(transicion(ESTADOS.ARRANCANDO, EVENTOS.PULSAR_MIC)).toBe(ESTADOS.ARRANCANDO)
    expect(transicion(ESTADOS.APAGADO, EVENTOS.ENVIAR_TEXTO)).toBe(ESTADOS.APAGADO)
    expect(transicion(ESTADOS.REPOSO, EVENTOS.SOLTAR_MIC)).toBe(ESTADOS.REPOSO)
    expect(transicion(ESTADOS.REPOSO, 'EVENTO_INVENTADO')).toBe(ESTADOS.REPOSO)
  })

  it('el micrófono no graba mientras JARVIS habla: primero interrumpe y luego escucha', () => {
    expect(interrumpeVoz(ESTADOS.HABLANDO, EVENTOS.PULSAR_MIC)).toBe(true)
    expect(transicion(ESTADOS.HABLANDO, EVENTOS.PULSAR_MIC)).toBe(ESTADOS.ESCUCHANDO)
  })

  it('un comando o el formulario durante el habla también interrumpen', () => {
    expect(transicion(ESTADOS.HABLANDO, EVENTOS.ENVIAR_TEXTO)).toBe(ESTADOS.PENSANDO)
    expect(transicion(ESTADOS.HABLANDO, EVENTOS.EJECUTAR_MODELO)).toBe(ESTADOS.PENSANDO)
  })

  it('fuera de hablando nada interrumpe la voz', () => {
    expect(interrumpeVoz(ESTADOS.REPOSO, EVENTOS.PULSAR_MIC)).toBe(false)
    expect(interrumpeVoz(ESTADOS.HABLANDO, EVENTOS.VOZ_TERMINADA)).toBe(false)
  })
})

describe('aceptaEntrada', () => {
  it('solo en reposo y hablando', () => {
    expect(Object.values(ESTADOS).filter(aceptaEntrada)).toEqual([ESTADOS.REPOSO, ESTADOS.HABLANDO])
  })
})

describe('estadoVisual', () => {
  it('apagado y arrancando se dibujan como reposo', () => {
    expect(estadoVisual(ESTADOS.APAGADO)).toBe(ESTADOS.REPOSO)
    expect(estadoVisual(ESTADOS.ARRANCANDO)).toBe(ESTADOS.REPOSO)
    expect(estadoVisual(ESTADOS.PENSANDO)).toBe(ESTADOS.PENSANDO)
  })
})
