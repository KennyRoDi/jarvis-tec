import { describe, expect, it } from 'vitest'
import {
  camposDesdeEsquema,
  convertirEntrada,
  erroresDesdeDetalle,
  parametrosCompletos,
  validarEntrada,
  valoresIniciales,
} from './esquema'

// Fragmentos reales de esquema_entrada (rama feature/modelo-02-autos-seguimiento).
const AUTOS = {
  type: 'object',
  additionalProperties: false,
  required: ['year', 'present_price', 'fuel_type', 'seller_type'],
  properties: {
    year: { type: 'integer', minimum: 1990, maximum: 2026, description: 'Año de fabricación', title: 'Year' },
    present_price: { type: 'number', minimum: 0.1, maximum: 150, description: 'Precio de agencia actual (lakhs INR)' },
    fuel_type: { type: 'string', enum: ['Petrol', 'Diesel', 'CNG'], description: 'Combustible' },
    seller_type: { type: 'string', enum: ['Dealer', 'Individual'] },
  },
}

const CHURN = {
  type: 'object',
  properties: {
    contract: { type: 'string', enum: ['Month-to-month', 'One year', 'Two year'] },
    payment_method: {
      type: 'string',
      enum: ['Electronic check', 'Mailed check', 'Bank transfer (automatic)', 'Credit card (automatic)'],
    },
  },
}

const AGUACATE = {
  type: 'object',
  properties: {
    region: { type: 'string', enum: ['Albany', 'Atlanta', 'Boise', 'Boston', 'TotalUS'], default: 'TotalUS' },
    tipo: { type: 'string', enum: ['conventional', 'organic'], default: 'conventional' },
    fecha: { type: 'string', format: 'date', description: 'Fecha de la estimación' },
  },
}

const BITCOIN = {
  type: 'object',
  properties: { dias_adelante: { type: 'integer', minimum: 1, maximum: 7, default: 1, examples: [1] } },
}

describe('camposDesdeEsquema', () => {
  it('respeta el orden, usa description como etiqueta e ignora el title de pydantic', () => {
    const campos = camposDesdeEsquema(AUTOS)
    expect(campos.map((campo) => campo.nombre)).toEqual(['year', 'present_price', 'fuel_type', 'seller_type'])
    expect(campos[0].etiqueta).toBe('Año de fabricación')
    expect(campos[3].etiqueta).toBe('seller_type')
  })

  it('traduce tipos, límites y obligatorios', () => {
    const [year, precio, combustible] = camposDesdeEsquema(AUTOS)
    expect(year).toMatchObject({ tipo: 'entero', control: 'numero', minimo: 1990, maximo: 2026, obligatorio: true })
    expect(precio).toMatchObject({ tipo: 'numero', minimo: 0.1, maximo: 150 })
    expect(combustible).toMatchObject({ tipo: 'opciones', control: 'botones', anchoDoble: false })
  })

  it('elige botones de una o dos columnas o un selector según el largo de las opciones', () => {
    const [contrato, pago] = camposDesdeEsquema(CHURN)
    expect(contrato).toMatchObject({ control: 'botones', anchoDoble: true })
    expect(pago.control).toBe('selector')
    const [region, tipo] = camposDesdeEsquema(AGUACATE)
    expect(region.control).toBe('selector')
    expect(tipo).toMatchObject({ control: 'botones', anchoDoble: false })
  })

  it('reconoce fechas, booleanos, anyOf con null y $ref', () => {
    const campos = camposDesdeEsquema({
      required: ['opcional', 'nivel'],
      properties: {
        fecha: { type: 'string', format: 'date' },
        activo: { type: 'boolean' },
        opcional: { anyOf: [{ type: 'integer', minimum: 0 }, { type: 'null' }], description: 'Puede faltar' },
        nivel: { $ref: '#/$defs/Nivel' },
      },
      $defs: { Nivel: { type: 'string', enum: ['bajo', 'alto'] } },
    })
    expect(campos.map((campo) => campo.tipo)).toEqual(['fecha', 'booleano', 'entero', 'opciones'])
    expect(campos[2]).toMatchObject({ obligatorio: false, minimo: 0, etiqueta: 'Puede faltar' })
    expect(campos[3]).toMatchObject({ obligatorio: true, opciones: ['bajo', 'alto'] })
  })

  it('funciona con esquemas vacíos (modelos sin entrada)', () => {
    expect(camposDesdeEsquema({ type: 'object', properties: {} })).toEqual([])
    expect(camposDesdeEsquema(undefined)).toEqual([])
  })

  it('soporta 15+ campos', () => {
    const properties = Object.fromEntries(Array.from({ length: 16 }, (_, indice) => [`c${indice}`, { type: 'number' }]))
    expect(camposDesdeEsquema({ properties })).toHaveLength(16)
  })
})

describe('valoresIniciales', () => {
  it('prioriza parámetros del comando, luego el ejemplo, el default y examples', () => {
    const campos = camposDesdeEsquema(AUTOS)
    const valores = valoresIniciales(campos, { year: 2014, present_price: 5.59 }, { year: 2020 })
    expect(valores).toEqual({ year: '2020', present_price: '5.59', fuel_type: 'Petrol', seller_type: 'Dealer' })
    expect(valoresIniciales(camposDesdeEsquema(BITCOIN))).toEqual({ dias_adelante: '1' })
    expect(valoresIniciales(camposDesdeEsquema(AGUACATE))).toEqual({ region: 'TotalUS', tipo: 'conventional', fecha: '' })
  })

  it('redondea a 4 decimales los ejemplos con muchos decimales', () => {
    const campos = camposDesdeEsquema({ properties: { age: { type: 'number' } } })
    expect(valoresIniciales(campos, { age: 32.492813141683776 })).toEqual({ age: '32.4928' })
  })
})

describe('validarEntrada', () => {
  const campos = camposDesdeEsquema(AUTOS)

  it('acepta valores válidos', () => {
    expect(validarEntrada(campos, { year: '2014', present_price: '5.59', fuel_type: 'CNG', seller_type: 'Dealer' })).toEqual({})
  })

  it('marca obligatorios, rangos, enteros y opciones', () => {
    expect(validarEntrada(campos, { year: '1980', present_price: '', fuel_type: 'Gas', seller_type: 'Dealer' })).toEqual({
      year: 'Mínimo 1990',
      present_price: 'Obligatorio',
      fuel_type: 'Opción inválida',
    })
    expect(validarEntrada(campos, { year: '2014.5', present_price: 'abc', fuel_type: 'CNG', seller_type: 'Dealer' })).toEqual({
      year: 'Debe ser un número entero',
      present_price: 'Debe ser un número',
    })
  })

  it('valida fechas y respeta exclusiveMinimum', () => {
    const [fecha] = camposDesdeEsquema(AGUACATE).slice(2)
    expect(validarEntrada([fecha], { fecha: '2018-13-45' })).toEqual({ fecha: 'Fecha inválida (AAAA-MM-DD)' })
    expect(validarEntrada([fecha], { fecha: '2018-03-25' })).toEqual({})
    const [precio] = camposDesdeEsquema({ properties: { precio: { type: 'number', exclusiveMinimum: 0 } } })
    expect(validarEntrada([precio], { precio: '0' })).toEqual({ precio: 'Mayor que 0' })
  })

  it('no exige opcionales vacíos', () => {
    expect(validarEntrada(camposDesdeEsquema(AGUACATE), { region: 'Albany', tipo: 'organic', fecha: '' })).toEqual({})
  })
})

describe('convertirEntrada', () => {
  it('envía números como números y omite opcionales vacíos', () => {
    const entrada = convertirEntrada(camposDesdeEsquema(AUTOS), {
      year: '2014',
      present_price: '5.59',
      fuel_type: 'Petrol',
      seller_type: 'Dealer',
    })
    expect(entrada).toEqual({ year: 2014, present_price: 5.59, fuel_type: 'Petrol', seller_type: 'Dealer' })
    expect(typeof entrada.year).toBe('number')
    expect(convertirEntrada(camposDesdeEsquema(AGUACATE), { region: 'Boise', tipo: 'organic', fecha: '' })).toEqual({
      region: 'Boise',
      tipo: 'organic',
    })
  })
})

describe('parametrosCompletos', () => {
  it('compara contra required', () => {
    expect(parametrosCompletos(BITCOIN, { dias_adelante: 1 })).toBe(true)
    expect(parametrosCompletos(BITCOIN, {})).toBe(true)
    expect(parametrosCompletos(AUTOS, { year: 2014 })).toBe(false)
  })
})

describe('erroresDesdeDetalle', () => {
  it('lee el formato de FastAPI y el de la spec', () => {
    expect(
      erroresDesdeDetalle([
        { loc: ['body', 'year'], msg: 'Input should be greater than or equal to 1990' },
        { campo: 'owner', mensaje: 'Fuera de rango' },
        { loc: ['body'], msg: 'Extra' },
      ]),
    ).toEqual({ year: 'Input should be greater than or equal to 1990', owner: 'Fuera de rango' })
    expect(erroresDesdeDetalle(null)).toEqual({})
  })
})
