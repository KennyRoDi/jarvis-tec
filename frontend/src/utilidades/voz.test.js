import { describe, expect, it } from 'vitest'
import { elegirVoz, normalizar, numeroEntorno } from './voz'

const crearVoz = (name, lang) => ({ name, lang })

// Voces locales típicas de Windows 11 con el paquete de español (WebView2 / Edge sin conexión).
const WINDOWS_LOCALES = [
  crearVoz('Microsoft David - English (United States)', 'en-US'),
  crearVoz('Microsoft Zira - English (United States)', 'en-US'),
  crearVoz('Microsoft Sabina - Spanish (Mexico)', 'es-MX'),
  crearVoz('Microsoft Raul - Spanish (Mexico)', 'es-MX'),
  crearVoz('Microsoft Helena - Spanish (Spain)', 'es-ES'),
  crearVoz('Microsoft Laura - Spanish (Spain)', 'es-ES'),
  crearVoz('Microsoft Pablo - Spanish (Spain)', 'es-ES'),
]

// Edge con voces en línea (Natural).
const EDGE_NATURALES = [
  crearVoz('Microsoft Dalia Online (Natural) - Spanish (Mexico)', 'es-MX'),
  crearVoz('Microsoft Jorge Online (Natural) - Spanish (Mexico)', 'es-MX'),
  crearVoz('Microsoft Alvaro Online (Natural) - Spanish (Spain)', 'es-ES'),
  crearVoz('Microsoft Elvira Online (Natural) - Spanish (Spain)', 'es-ES'),
  crearVoz('Microsoft Raul - Spanish (Mexico)', 'es-MX'),
]

// Linux: Chrome/Chromium con speech-dispatcher y espeak-ng, más las voces de Google.
const LINUX = [
  crearVoz('English (America)+Max', 'en-US'),
  crearVoz('Spanish (Spain)', 'es'),
  crearVoz('Spanish (Latin America)', 'es-419'),
  crearVoz('Google español', 'es-ES'),
  crearVoz('Google español de Estados Unidos', 'es-US'),
]

describe('normalizar', () => {
  it('quita acentos y mayúsculas', () => {
    expect(normalizar('Raúl Álvaro')).toBe('raul alvaro')
    expect(normalizar(undefined)).toBe('')
  })
})

describe('elegirVoz', () => {
  it('Windows: elige la voz masculina de México antes que la de España', () => {
    expect(elegirVoz(WINDOWS_LOCALES)).toMatchObject({ voz: { name: 'Microsoft Raul - Spanish (Mexico)' }, motivo: 'masculina conocida' })
  })

  it('Windows sin voces de México: Pablo de España', () => {
    const soloEspana = WINDOWS_LOCALES.filter((candidata) => candidata.lang !== 'es-MX')
    expect(elegirVoz(soloEspana).voz.name).toBe('Microsoft Pablo - Spanish (Spain)')
  })

  it('Edge con voces naturales: Jorge Online (Natural) antes que Raul', () => {
    expect(elegirVoz(EDGE_NATURALES).voz.name).toBe('Microsoft Jorge Online (Natural) - Spanish (Mexico)')
  })

  it('Linux: sin nombres masculinos, la primera es-* que no es femenina conocida', () => {
    expect(elegirVoz(LINUX)).toMatchObject({ voz: { name: 'Spanish (Spain)' }, motivo: 'español no femenina' })
  })

  it('solo voces femeninas en español: cualquier es-*, priorizando es-MX/US/CR', () => {
    const femeninas = [crearVoz('Microsoft Helena - Spanish (Spain)', 'es-ES'), crearVoz('Microsoft Sabina - Spanish (Mexico)', 'es-MX')]
    expect(elegirVoz(femeninas)).toMatchObject({ voz: { name: 'Microsoft Sabina - Spanish (Mexico)' }, motivo: 'cualquier español' })
  })

  it('sin voces en español: ninguna', () => {
    expect(elegirVoz([crearVoz('Microsoft David', 'en-US')])).toEqual({ voz: null, motivo: 'sin voz en español' })
    expect(elegirVoz([])).toEqual({ voz: null, motivo: 'sin voz en español' })
  })

  it('VITE_VOZ manda si existe (exacta o parcial, sin acentos) y se ignora si no existe', () => {
    expect(elegirVoz(WINDOWS_LOCALES, { preferida: 'Microsoft Helena - Spanish (Spain)' }).voz.name).toBe(
      'Microsoft Helena - Spanish (Spain)',
    )
    expect(elegirVoz(WINDOWS_LOCALES, { preferida: 'pablo' })).toMatchObject({ voz: { name: 'Microsoft Pablo - Spanish (Spain)' }, motivo: 'VITE_VOZ' })
    expect(elegirVoz(WINDOWS_LOCALES, { preferida: 'Inexistente' }).voz.name).toBe('Microsoft Raul - Spanish (Mexico)')
  })

  it('acepta idiomas con guion bajo (Android/Linux) y nombres con acentos', () => {
    expect(elegirVoz([crearVoz('Raúl', 'es_MX'), crearVoz('Laura', 'es_ES')]).voz.name).toBe('Raúl')
  })
})

describe('numeroEntorno', () => {
  it('usa el valor si es un número dentro del rango y si no el de defecto', () => {
    expect(numeroEntorno('0.7', 0.85, 0, 2)).toBe(0.7)
    expect(numeroEntorno(undefined, 0.85, 0, 2)).toBe(0.85)
    expect(numeroEntorno('abc', 1, 0.1, 10)).toBe(1)
    expect(numeroEntorno('5', 0.85, 0, 2)).toBe(0.85)
  })
})
