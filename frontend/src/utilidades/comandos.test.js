import { describe, expect, it } from 'vitest'
import { sugerenciasDeComandos } from './comandos'

const modelos = [
  { slug: 'bitcoin', entrenado: true, comandos: ['precio del bitcoin', 'bitcoin manana'] },
  { slug: 'autos', entrenado: false, comandos: ['precio de un auto'] },
  { slug: 'vino', entrenado: true, comandos: ['calidad del vino'] },
  { slug: 'sp500', entrenado: true, comandos: [] },
  { slug: 'acv', entrenado: true, comandos: ['riesgo de acv'] },
]

describe('sugerenciasDeComandos', () => {
  it('toma el primer comando de 2 modelos entrenados distintos', () => {
    expect(sugerenciasDeComandos(modelos)).toEqual(['JarvisTEC precio del bitcoin', 'JarvisTEC calidad del vino'])
  })

  it('omite modelos pendientes o sin comandos', () => {
    const todas = sugerenciasDeComandos(modelos, { cantidad: 10 })
    expect(todas).toEqual(['JarvisTEC precio del bitcoin', 'JarvisTEC calidad del vino', 'JarvisTEC riesgo de acv'])
  })

  it('rota con `desde` y da la vuelta', () => {
    expect(sugerenciasDeComandos(modelos, { desde: 2 })).toEqual(['JarvisTEC riesgo de acv', 'JarvisTEC precio del bitcoin'])
  })

  it('sin modelos entrenados no sugiere nada', () => {
    expect(sugerenciasDeComandos([{ entrenado: false, comandos: ['x'] }])).toEqual([])
    expect(sugerenciasDeComandos(undefined)).toEqual([])
  })
})
