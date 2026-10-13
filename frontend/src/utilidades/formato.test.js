import { describe, expect, it } from 'vitest'
import { etiquetaTipo, formatearHora, formatearMetrica, formatearNumero, metricasPrincipales, numeroModelo, resultadoCorto } from './formato'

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

describe('etiquetaTipo', () => {
  it('traduce los tipos de la spec y deja en mayúsculas los demás', () => {
    expect(etiquetaTipo('regresion')).toBe('REGRESIÓN')
    expect(etiquetaTipo('clasificacion')).toBe('CLASIFICACIÓN')
    expect(etiquetaTipo('otro')).toBe('OTRO')
  })
})

describe('metricasPrincipales', () => {
  it('toma las del primer nivel en orden de preferencia', () => {
    expect(metricasPrincipales({ rmse: 1.0862, r2: 0.9542, mae: 0.697, modelo: 'random forest' })).toEqual([
      { clave: 'r2', etiqueta: 'R²', valor: 0.9542 },
      { clave: 'mae', etiqueta: 'MAE', valor: 0.697 },
      { clave: 'rmse', etiqueta: 'RMSE', valor: 1.0862 },
    ])
    expect(metricasPrincipales({ roc_auc: 0.84, accuracy: 0.77, f1_macro: 0.72, brier: 0.13 }).map((metrica) => metrica.etiqueta)).toEqual([
      'ACC',
      'F1',
      'AUC',
    ])
  })

  it('busca en bloques anidados sin entrar en líneas base (forma real de bitcoin)', () => {
    const bitcoin = {
      comparacion_cv: { ridge: { r2: 0.1 } },
      horizontes: {
        1: { persistencia: { r2: 0.9902 }, modelo: { r2: 0.9903, mae: 37.799, rmse: 68.0113 } },
        7: { modelo: { r2: 0.9396 } },
      },
      modelo: 'ridge',
    }
    expect(metricasPrincipales(bitcoin).map((metrica) => metrica.valor)).toEqual([0.9903, 37.799, 68.0113])
  })

  it('devuelve una lista vacía sin métricas', () => {
    expect(metricasPrincipales(null)).toEqual([])
    expect(metricasPrincipales({ modelo: 'x' })).toEqual([])
  })
})

describe('formatos numéricos', () => {
  it('formatearMetrica usa 3 cifras significativas', () => {
    expect(formatearMetrica(0.9542)).toBe('0.954')
    expect(formatearMetrica(68.0113)).toBe('68')
    expect(formatearMetrica(37.799)).toBe('37.8')
  })
})

describe('resultadoCorto', () => {
  it('regresión: valor y unidad', () => {
    expect(resultadoCorto({ prediccion: 9, unidad: 'lakhs INR', probabilidades: null })).toBe('9 lakhs INR')
    expect(resultadoCorto({ prediccion: 1.14, unidad: null, probabilidades: null })).toBe('1.14')
  })

  it('clasificación: clase y su probabilidad, también con clases numéricas', () => {
    expect(resultadoCorto({ prediccion: 'baja', probabilidades: { alta: 0.06, baja: 0.5988, media: 0.34 } })).toBe('baja · 60 %')
    expect(resultadoCorto({ prediccion: 2, probabilidades: { 1: 0.11, 2: 0.4406 } })).toBe('2 · 44 %')
  })

  it('recomendación: primeros elementos', () => {
    expect(resultadoCorto({ prediccion: ['a', 'b', 'c', 'd'] })).toBe('a, b, c')
  })
})

describe('formatearNumero', () => {
  it('usa punto decimal y espacio fino de miles, como los textos de la API', () => {
    expect(formatearNumero(342000)).toBe('342\u202f000')
    expect(formatearNumero(2881.625)).toBe('2\u202f881.63')
  })
})
