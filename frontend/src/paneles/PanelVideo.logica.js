// Lógica pura de los paneles de Imagen y Video (V-07), sin DOM: la prueban PanelVideo.logica.test.js.

/** Límites y tipos del contrato (specs/api_rest_spec.md §1.3). */
export const LIMITE_IMAGEN = 10 * 1024 * 1024
export const LIMITE_VIDEO = 100 * 1024 * 1024
export const TIPOS_IMAGEN = Object.freeze(['image/jpeg', 'image/png'])
export const TIPOS_VIDEO = Object.freeze(['video/mp4', 'video/webm'])

/** Meta del enunciado para el video y la cámara en vivo. */
export const FPS_MINIMO = 5

/**
 * Error legible si el archivo no se puede enviar, o `null`. Se valida antes de subirlo para no esperar el 413 / 415.
 * @param {{ type?: string, size: number } | null} archivo
 */
export function validarArchivo(archivo, tipo) {
  const [tipos, limite, nombre] = tipo === 'video'
    ? [TIPOS_VIDEO, LIMITE_VIDEO, 'video (mp4 o webm)']
    : [TIPOS_IMAGEN, LIMITE_IMAGEN, 'imagen (JPEG o PNG)']
  if (!archivo) return `Elija una ${nombre}.`
  // MediaRecorder da «video/webm;codecs=vp8»: cuenta el tipo base
  const base = (archivo.type ?? '').split(';')[0].trim()
  if (!tipos.includes(base)) return `El archivo debe ser una ${nombre}.`
  if (archivo.size === 0) return 'El archivo está vacío.'
  if (archivo.size > limite) return `El archivo supera ${limite / (1024 * 1024)} MB.`
  return null
}

/**
 * El último cuadro procesado con `t_seg` ≤ `segundos` (búsqueda binaria; `cuadros` va en orden de `t_seg`).
 * Antes del primero, o sin cuadros, `null`.
 */
export function cuadroEnTiempo(cuadros, segundos) {
  let bajo = 0
  let alto = cuadros.length - 1
  let encontrado = null
  while (bajo <= alto) {
    const medio = (bajo + alto) >> 1
    if (cuadros[medio].t_seg <= segundos + 1e-6) {
      encontrado = cuadros[medio]
      bajo = medio + 1
    } else {
      alto = medio - 1
    }
  }
  return encontrado
}

/**
 * Filas del resumen de `/video` con su porcentaje, de mayor a menor; «sin_rostro» siempre al final.
 * @param {Record<string, number>} resumen
 */
export function filasResumen(resumen) {
  const total = Object.values(resumen).reduce((suma, valor) => suma + valor, 0)
  return Object.entries(resumen)
    .map(([clase, cantidad]) => ({ clase, cantidad, fraccion: total ? cantidad / total : 0 }))
    .sort((a, b) => (a.clase === 'sin_rostro') - (b.clase === 'sin_rostro') || b.cantidad - a.cantidad || a.clase.localeCompare(b.clase))
}

/**
 * Puntajes como filas en el orden del modelo, marcando la dominante.
 * @param {Record<string, number>} puntajes
 */
export function filasPuntajes(puntajes) {
  const entradas = Object.entries(puntajes ?? {})
  const maximo = Math.max(...entradas.map(([, valor]) => valor))
  return entradas.map(([clase, valor]) => ({ clase, valor, dominante: valor === maximo }))
}

/**
 * Medidor de FPS por ventana deslizante: `registrar(ms)` con la marca de cada resultado; `fps()` = resultados por
 * segundo en los últimos `ventanaMs` (necesita al menos 2 marcas).
 */
export function crearMedidorFps(ventanaMs = 3000) {
  let marcas = []
  return {
    registrar(ms) {
      marcas.push(ms)
      marcas = marcas.filter((marca) => marca >= ms - ventanaMs)
    },
    fps() {
      if (marcas.length < 2) return null
      const lapso = marcas[marcas.length - 1] - marcas[0]
      return lapso > 0 ? ((marcas.length - 1) * 1000) / lapso : null
    },
    reiniciar() {
      marcas = []
    },
  }
}

/**
 * Recuadro del rostro (píxeles de la imagen original) en porcentajes del elemento que la muestra, para dibujarlo
 * con CSS sobre la imagen o el video sin importar su tamaño en pantalla.
 */
export function recuadroRelativo(rostro, ancho, alto) {
  if (!rostro || !ancho || !alto) return null
  return {
    left: `${(rostro.x / ancho) * 100}%`,
    top: `${(rostro.y / alto) * 100}%`,
    width: `${(rostro.ancho / ancho) * 100}%`,
    height: `${(rostro.alto / alto) * 100}%`,
  }
}

/** Tipo de MediaRecorder que el navegador admite (webm primero: es lo que acepta la API junto con mp4). */
export function tipoGrabacion(admite) {
  return ['video/webm;codecs=vp8', 'video/webm', 'video/mp4'].find((tipo) => admite(tipo)) ?? null
}

/**
 * Modelo con que empieza el panel: el predeterminado de la API o, si no hay (solo modelos de desarrollo), el primero
 * disponible. Elegirlo aquí es explícito y la advertencia se muestra (ver `advertenciaDe`).
 */
export function modeloInicial(catalogo) {
  return catalogo?.predeterminado ?? catalogo?.modelos.find((info) => info.disponible)?.nombre ?? null
}

/** Advertencia del modelo elegido (p. ej. entrenado con FER-2013 de desarrollo) o `null`. */
export function advertenciaDe(disponibles, modelo) {
  return disponibles.find((info) => info.nombre === modelo)?.advertencia ?? null
}

/** Título de un resultado en la comparación: el nombre y, si es de desarrollo, la marca (el aviso del selector solo
 * cubre el modelo elegido, y en la comparación aparecen todos). */
export function tituloComparacion(disponibles, modelo) {
  return modelo.toUpperCase() + (advertenciaDe(disponibles, modelo) ? ' · MODELO DE DESARROLLO' : '')
}

/**
 * Una solicitud a la vez por panel (A11): `iniciar()` cancela la anterior y da el `signal` de la nueva; `cancelar()`
 * al cambiar de archivo o al desmontar. Así una respuesta vieja no pisa el estado nuevo ni sigue subiendo 100 MB.
 */
export function crearCancelable() {
  let actual = null
  return {
    iniciar() {
      actual?.abort()
      actual = new AbortController()
      return actual.signal
    },
    cancelar() {
      actual?.abort()
      actual = null
    },
  }
}

/** Si `error` es la cancelación de `crearCancelable` (no se muestra: la pidió el propio panel). */
export const esCancelacion = (error) => error?.codigo === 'CANCELADO'

/**
 * Por qué no hay modelos para elegir (M14), o `null` si hay alguno o el catálogo aún no llegó. Sin esto los paneles
 * quedaban deshabilitados sin explicación.
 */
export function avisoSinModelos(catalogo) {
  if (!catalogo || catalogo.modelos.some((info) => info.disponible)) return null
  if (!catalogo.modelos.length) {
    return 'No hay modelos de visión propios descargados (backend/features/vision_facial/modelos/).'
  }
  const motivos = catalogo.modelos.map((info) => `${info.nombre}: ${info.motivo ?? 'no está descargado'}`)
  return `Ningún modelo de visión se puede usar (${motivos.join('; ')}).`
}

/** Duración máxima de una grabación del panel de video (M15): 60 s de webm caben de sobra en los 100 MB del contrato. */
export const LIMITE_GRABACION_MS = 60000

/**
 * Política de reintentos del modo en vivo (M15): un error suelto no detiene la cámara; `maximo` seguidos, sí.
 * `fallo()` devuelve `true` cuando hay que detenerse; `exito()` reinicia la cuenta.
 */
export function crearReintentos(maximo = 3) {
  let seguidos = 0
  return {
    fallo() {
      seguidos += 1
      return seguidos >= maximo
    },
    exito() {
      seguidos = 0
    },
  }
}
