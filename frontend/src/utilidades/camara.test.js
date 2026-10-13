import { describe, expect, it } from 'vitest'
import { recuadroEnPantalla, rostroPrincipal } from './camara'

const rostro = (ancho, alto, emocion) => ({ rectangulo: { x: 0, y: 0, ancho, alto }, emocion_dominante: emocion })

describe('rostroPrincipal', () => {
  it('elige el de mayor área, no el primero', () => {
    expect(rostroPrincipal([rostro(50, 50, 'a'), rostro(120, 100, 'b'), rostro(100, 110, 'c')]).emocion_dominante).toBe('b')
  })

  it('sin rostros devuelve null', () => {
    expect(rostroPrincipal([])).toBeNull()
    expect(rostroPrincipal(undefined)).toBeNull()
  })
})

describe('recuadroEnPantalla', () => {
  const imagen = { ancho: 640, alto: 480 }

  it('espeja con x\' = anchoImg − (x + ancho) a escala 1', () => {
    expect(recuadroEnPantalla({ x: 100, y: 50, ancho: 160, alto: 160 }, imagen, imagen)).toEqual({ x: 380, y: 50, ancho: 160, alto: 160 })
  })

  it('sin espejo deja la x', () => {
    expect(recuadroEnPantalla({ x: 100, y: 50, ancho: 160, alto: 160 }, imagen, imagen, { espejado: false }).x).toBe(100)
  })

  it('escala a la mitad cuando la caja es la mitad', () => {
    expect(recuadroEnPantalla({ x: 100, y: 50, ancho: 160, alto: 160 }, imagen, { ancho: 320, alto: 240 })).toEqual({ x: 190, y: 25, ancho: 80, alto: 80 })
  })

  it('con object-fit: cover en una caja más ancha recorta arriba y abajo', () => {
    // Caja 320×120: escala = max(0.5, 0.25) = 0.5 → el video mide 320×240 y sobresale 60 px arriba y abajo
    const caja = recuadroEnPantalla({ x: 0, y: 120, ancho: 64, alto: 48 }, imagen, { ancho: 320, alto: 120 })
    expect(caja).toEqual({ x: 288, y: 0, ancho: 32, alto: 24 })
  })

  it('con object-fit: cover en una caja más alta recorta los lados', () => {
    // Caja 240×240: escala = max(0.375, 0.5) = 0.5 → el video mide 320×240 y sobresale 40 px a cada lado
    // Espejo: 640 − (160 + 80) = 400 → 400 × 0.5 − 40 = 160
    const caja = recuadroEnPantalla({ x: 160, y: 0, ancho: 80, alto: 80 }, imagen, { ancho: 240, alto: 240 })
    expect(caja).toEqual({ x: 160, y: 0, ancho: 40, alto: 40 })
  })
})
