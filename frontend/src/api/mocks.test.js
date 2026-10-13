import { describe, expect, it, vi } from 'vitest'
import { camposDesdeEsquema, convertirEntrada, valoresIniciales } from '../utilidades/esquema'
import { mocks as mocksReales } from './mocks'

// Los mocks simulan latencia con setTimeout: con temporizadores falsos cada llamada se resuelve al instante.
vi.useFakeTimers()
const mocks = Object.fromEntries(
  Object.entries(mocksReales).map(([nombre, mockReal]) => [
    nombre,
    async (...args) => {
      const promesa = mockReal(...args)
      promesa.catch(() => {})
      await vi.runAllTimersAsync()
      return promesa
    },
  ]),
)

describe('mocks de modelos', () => {
  it('listan los 10 modelos con los ejemplos de la spec por encima', async () => {
    const { modelos } = await mocks.listarModelos()
    expect(modelos).toHaveLength(10)
    const bitcoin = modelos.find((candidato) => candidato.slug === 'bitcoin')
    expect(bitcoin).toMatchObject({ entrenado: false, comandos: ['precio del bitcoin', 'bitcoin mañana'] })
    expect(modelos.filter((modelo) => modelo.entrenado)).toHaveLength(9)
  })

  it('/info sin entrenar devuelve metricas null (spec §3)', async () => {
    expect((await mocks.infoModelo('bitcoin')).metricas).toBeNull()
    expect((await mocks.infoModelo('autos')).metricas).toEqual({ r2: 0.95, mae: 0.61, rmse: 0.98 })
  })

  it('cada modelo entrenado predice con el formulario generado desde su esquema y su ejemplo', async () => {
    const { modelos } = await mocks.listarModelos()
    for (const { slug, entrenado } of modelos.filter((modelo) => modelo.entrenado)) {
      const info = await mocks.infoModelo(slug)
      const campos = camposDesdeEsquema(info.esquema_entrada)
      const entrada = convertirEntrada(campos, valoresIniciales(campos, info.entrada_ejemplo))
      const respuesta = await mocks.predecir(slug, entrada)
      expect(respuesta.modelo, slug).toBe(slug)
      expect(typeof respuesta.texto).toBe('string')
      expect(entrenado).toBe(true)
    }
  })

  it('autos responde el ejemplo de la spec', async () => {
    const respuesta = await mocks.predecir('autos', {
      year: 2014, present_price: 5.59, kms_driven: 27000, fuel_type: 'Petrol', seller_type: 'Dealer', transmission: 'Manual', owner: 0,
    })
    expect(respuesta.prediccion).toBe(3.42)
  })

  it('503 si el modelo no está entrenado, 404 si no existe', async () => {
    await expect(mocks.predecir('bitcoin', { dias_adelante: 1 })).rejects.toMatchObject({ status: 503, codigo: 'MODELO_NO_ENTRENADO' })
    await expect(mocks.infoModelo('inventado')).rejects.toMatchObject({ status: 404 })
  })

  it('422 con detalle por campo si la entrada no cumple el esquema (también tipos estrictos)', async () => {
    const error = await mocks.predecir('autos', { year: '2014', present_price: 500, fuel_type: 'Gas' }).catch((rechazo) => rechazo)
    expect(error).toMatchObject({ status: 422, codigo: 'VALIDACION' })
    const campos = error.detalle.map((detalle) => detalle.loc[1])
    expect(campos).toEqual(expect.arrayContaining(['year', 'present_price', 'fuel_type', 'kms_driven']))
  })
})
