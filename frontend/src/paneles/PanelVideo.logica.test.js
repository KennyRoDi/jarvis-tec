import { describe, expect, it } from 'vitest'
import {
  advertenciaDe, avisoSinModelos, crearCancelable, crearMedidorFps, crearReintentos, esCancelacion, cuadroEnTiempo, modeloInicial, filasPuntajes, filasResumen, LIMITE_IMAGEN, LIMITE_VIDEO, recuadroRelativo,
  tipoGrabacion, tituloComparacion, validarArchivo,
} from './PanelVideo.logica'

describe('validarArchivo', () => {
  it('acepta los tipos del contrato dentro del límite', () => {
    expect(validarArchivo({ type: 'image/jpeg', size: 10 }, 'imagen')).toBeNull()
    expect(validarArchivo({ type: 'image/png', size: LIMITE_IMAGEN }, 'imagen')).toBeNull()
    expect(validarArchivo({ type: 'video/mp4', size: LIMITE_VIDEO }, 'video')).toBeNull()
    expect(validarArchivo({ type: 'video/webm;codecs=vp8', size: 5 }, 'video')).toBeNull()
  })

  it('rechaza tipo, vacío y tamaño (en el borde exacto)', () => {
    expect(validarArchivo(null, 'imagen')).toMatch(/Elija/)
    expect(validarArchivo({ type: 'image/gif', size: 5 }, 'imagen')).toMatch(/JPEG o PNG/)
    expect(validarArchivo({ type: 'video/mp4', size: 5 }, 'imagen')).toMatch(/JPEG o PNG/)
    expect(validarArchivo({ type: 'image/jpeg', size: 5 }, 'video')).toMatch(/mp4 o webm/)
    expect(validarArchivo({ type: 'image/jpeg', size: 0 }, 'imagen')).toMatch(/vacío/)
    expect(validarArchivo({ type: 'image/jpeg', size: LIMITE_IMAGEN + 1 }, 'imagen')).toMatch(/10 MB/)
    expect(validarArchivo({ type: 'video/webm', size: LIMITE_VIDEO + 1 }, 'video')).toMatch(/100 MB/)
  })
})

describe('cuadroEnTiempo', () => {
  const cuadros = [0, 0.1, 0.2, 0.3, 0.4].map((t_seg, indice) => ({ indice, t_seg }))

  it('devuelve el último cuadro que ya empezó', () => {
    expect(cuadroEnTiempo(cuadros, 0)).toBe(cuadros[0])
    expect(cuadroEnTiempo(cuadros, 0.15)).toBe(cuadros[1])
    expect(cuadroEnTiempo(cuadros, 0.2)).toBe(cuadros[2])
    expect(cuadroEnTiempo(cuadros, 0.399)).toBe(cuadros[3])
    expect(cuadroEnTiempo(cuadros, 9)).toBe(cuadros[4])
  })

  it('tolera el redondeo de t_seg a milisegundos', () => {
    expect(cuadroEnTiempo([{ t_seg: 0 }, { t_seg: 0.033 }], 0.0329999)).toEqual({ t_seg: 0.033 })
  })

  it('antes del primero o sin cuadros es null', () => {
    expect(cuadroEnTiempo([{ t_seg: 0.5 }], 0.4)).toBeNull()
    expect(cuadroEnTiempo([], 1)).toBeNull()
  })
})

describe('filasResumen', () => {
  it('ordena de mayor a menor con sin_rostro al final y calcula fracciones', () => {
    const filas = filasResumen({ sin_rostro: 50, neutral: 30, felicidad: 20, tristeza: 20 })
    expect(filas.map((fila) => fila.clase)).toEqual(['neutral', 'felicidad', 'tristeza', 'sin_rostro'])
    expect(filas[0].fraccion).toBeCloseTo(0.25)
    expect(filas.reduce((suma, fila) => suma + fila.fraccion, 0)).toBeCloseTo(1)
  })

  it('resumen vacío', () => {
    expect(filasResumen({})).toEqual([])
  })
})

describe('filasPuntajes', () => {
  it('conserva el orden del modelo y marca la dominante', () => {
    expect(filasPuntajes({ felicidad: 0.1, tristeza: 0.7, neutral: 0.2 })).toEqual([
      { clase: 'felicidad', valor: 0.1, dominante: false },
      { clase: 'tristeza', valor: 0.7, dominante: true },
      { clase: 'neutral', valor: 0.2, dominante: false },
    ])
    expect(filasPuntajes({})).toEqual([])
    expect(filasPuntajes(null)).toEqual([])
  })
})

describe('crearMedidorFps', () => {
  it('cuenta resultados por segundo en la ventana', () => {
    const medidor = crearMedidorFps(1000)
    expect(medidor.fps()).toBeNull()
    medidor.registrar(0)
    expect(medidor.fps()).toBeNull()
    ;[200, 400, 600, 800].forEach((ms) => medidor.registrar(ms))
    expect(medidor.fps()).toBeCloseTo(5)
  })

  it('olvida las marcas fuera de la ventana', () => {
    const medidor = crearMedidorFps(1000)
    ;[0, 100, 200, 2000, 2100].forEach((ms) => medidor.registrar(ms))
    expect(medidor.fps()).toBeCloseTo(10)
    medidor.reiniciar()
    expect(medidor.fps()).toBeNull()
  })

  it('el borde de la ventana se conserva', () => {
    const medidor = crearMedidorFps(1000)
    ;[0, 500, 1000].forEach((ms) => medidor.registrar(ms))
    expect(medidor.fps()).toBeCloseTo(2)
  })
})

describe('recuadroRelativo', () => {
  it('convierte píxeles a porcentajes', () => {
    expect(recuadroRelativo({ x: 160, y: 120, ancho: 320, alto: 240 }, 640, 480))
      .toEqual({ left: '25%', top: '25%', width: '50%', height: '50%' })
  })

  it('sin rostro o sin tamaño es null', () => {
    expect(recuadroRelativo(null, 640, 480)).toBeNull()
    expect(recuadroRelativo({ x: 0, y: 0, ancho: 1, alto: 1 }, 0, 480)).toBeNull()
  })
})

describe('tipoGrabacion', () => {
  it('prefiere webm y si no hay ninguno es null', () => {
    expect(tipoGrabacion(() => true)).toBe('video/webm;codecs=vp8')
    expect(tipoGrabacion((tipo) => tipo === 'video/mp4')).toBe('video/mp4')
    expect(tipoGrabacion(() => false)).toBeNull()
  })
})

describe('modeloInicial y advertenciaDe (A1)', () => {
  const desarrollo = { nombre: 'mobilenet_v3_fer2013_desarrollo', disponible: true, advertencia: 'FER-2013: DESARROLLO' }
  const propio = { nombre: 'mobilenet_v3', disponible: true, advertencia: null }
  it('empieza en el predeterminado de la API', () => {
    expect(modeloInicial({ predeterminado: 'mobilenet_v3', modelos: [desarrollo, propio] })).toBe('mobilenet_v3')
  })
  it('sin predeterminado (solo de desarrollo) toma el primero disponible', () => {
    const sinDescargar = { nombre: 'efficientnet_b0', disponible: false, advertencia: null }
    expect(modeloInicial({ predeterminado: null, modelos: [sinDescargar, desarrollo] })).toBe(desarrollo.nombre)
    expect(modeloInicial({ predeterminado: null, modelos: [] })).toBeNull()
    expect(modeloInicial(null)).toBeNull()
  })
  it('da la advertencia solo del modelo elegido', () => {
    expect(advertenciaDe([desarrollo, propio], desarrollo.nombre)).toBe('FER-2013: DESARROLLO')
    expect(advertenciaDe([desarrollo, propio], 'mobilenet_v3')).toBeNull()
    expect(advertenciaDe([], null)).toBeNull()
  })
})

describe('tituloComparacion (A1)', () => {
  const disponibles = [
    { nombre: 'mobilenet_v3_fer2013_desarrollo', advertencia: 'FER-2013: DESARROLLO' },
    { nombre: 'mobilenet_v3', advertencia: null },
  ]
  it('marca solo los modelos de desarrollo', () => {
    expect(tituloComparacion(disponibles, 'mobilenet_v3_fer2013_desarrollo')).toBe('MOBILENET_V3_FER2013_DESARROLLO · MODELO DE DESARROLLO')
    expect(tituloComparacion(disponibles, 'mobilenet_v3')).toBe('MOBILENET_V3')
  })
})

describe('crearCancelable (A11)', () => {
  it('iniciar cancela la solicitud anterior y cancelar la actual', () => {
    const cancelable = crearCancelable()
    const primera = cancelable.iniciar()
    const segunda = cancelable.iniciar()
    expect([primera.aborted, segunda.aborted]).toEqual([true, false])
    cancelable.cancelar()
    expect(segunda.aborted).toBe(true)
    cancelable.cancelar() // sin solicitud en curso no falla
  })

  it('esCancelacion reconoce solo el código CANCELADO', () => {
    expect(esCancelacion({ codigo: 'CANCELADO' })).toBe(true)
    expect(esCancelacion({ codigo: 'TIEMPO_AGOTADO' })).toBe(false)
    expect(esCancelacion(null)).toBe(false)
  })
})

describe('avisoSinModelos (M14)', () => {
  it('sin catálogo o con alguno disponible no avisa', () => {
    expect(avisoSinModelos(null)).toBeNull()
    expect(avisoSinModelos({ modelos: [{ nombre: 'a', disponible: true }] })).toBeNull()
  })

  it('explica la lista vacía y los motivos de cada modelo', () => {
    expect(avisoSinModelos({ modelos: [] })).toMatch(/No hay modelos de visión propios descargados/)
    const aviso = avisoSinModelos({ modelos: [
      { nombre: 'a', disponible: false, motivo: 'falta modelo.onnx' }, { nombre: 'b', disponible: false, motivo: null },
    ] })
    expect(aviso).toBe('Ningún modelo de visión se puede usar (a: falta modelo.onnx; b: no está descargado).')
  })
})

describe('crearReintentos (M15)', () => {
  it('se detiene con el máximo de fallos seguidos y un acierto reinicia la cuenta', () => {
    const reintentos = crearReintentos(3)
    expect([reintentos.fallo(), reintentos.fallo()]).toEqual([false, false])
    reintentos.exito()
    expect([reintentos.fallo(), reintentos.fallo(), reintentos.fallo()]).toEqual([false, false, true])
  })
})
