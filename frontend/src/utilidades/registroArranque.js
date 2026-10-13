// Líneas del registro de arranque y saludo a partir de las comprobaciones reales (SPEC §3). Funciones puras.
//
// resultados: { salud, modelos, camara, microfono }; cada uno es undefined mientras no llega:
//   salud     { ok: boolean, version?: string }
//   modelos   { ok: boolean, total?: number, entrenados?: number }
//   camara / microfono   'concedido' | 'denegado' | 'no_encontrado' | 'no_disponible' | 'sin_respuesta'

const ANCHO_PREFIJO = 46
const ESPERA = '....'

const TEXTO_PERMISO = {
  concedido: 'OK',
  denegado: 'DENEGADO',
  no_encontrado: 'NO ENCONTRADO',
  no_disponible: 'NO DISPONIBLE',
  sin_respuesta: 'SIN RESPUESTA',
}

/** «> TEXTO ........ » con puntos hasta el ancho del diseño. */
export function prefijo(texto) {
  const base = `> ${texto} `
  return `${base}${'.'.repeat(Math.max(2, ANCHO_PREFIJO - base.length - 1))} `
}

const linea = (texto, estado, aviso = false) => ({
  prefijo: prefijo(texto),
  estado: estado ?? ESPERA,
  pendiente: estado == null,
  aviso: estado != null && aviso,
})

const permiso = (valor) => (valor == null ? null : (TEXTO_PERMISO[valor] ?? valor.toUpperCase()))

/** Las 7 u 8 líneas del registro (la advertencia solo aparece si hay modelos pendientes). */
export function lineasRegistro({ salud, modelos, camara, microfono } = {}) {
  const apiLista = salud?.ok === true
  const pendientes = modelos?.ok ? modelos.total - modelos.entrenados : 0
  const lineas = [
    linea(`INICIANDO NÚCLEO JARVISTEC ${salud?.version ? `v${salud.version}` : 'v—'}`, salud ? 'OK' : null),
    linea('CONECTANDO API REST', salud ? (apiLista ? 'EN LÍNEA' : 'SIN CONEXIÓN') : null, !apiLista),
    linea('CARGANDO MODELOS DE ML', modelos ? (modelos.ok ? `${modelos.entrenados}/${modelos.total} ENTRENADOS` : 'NO DISPONIBLE') : null, !modelos?.ok),
  ]
  if (pendientes > 0) lineas.push(linea('ADVERTENCIA', `${pendientes} ${pendientes === 1 ? 'MODELO PENDIENTE' : 'MODELOS PENDIENTES'}`, true))
  lineas.push(
    linea('SENSOR ÓPTICO (CÁMARA)', permiso(camara), camara !== 'concedido'),
    linea('SENSOR ACÚSTICO (MICRÓFONO)', permiso(microfono), microfono !== 'concedido'),
  )
  // Los agentes no llaman a Vision ni a Speech (gastaría cuota): dependen de la API y del sensor.
  const agente = (sensor) => (salud == null || sensor == null ? null : apiLista && sensor === 'concedido' ? 'LISTO' : 'NO DISPONIBLE')
  lineas.push(
    linea('AGENTE DE EMOCIONES', agente(camara), agente(camara) !== 'LISTO'),
    linea('AGENTE DE VOZ', agente(microfono), agente(microfono) !== 'LISTO'),
  )
  return lineas
}

/** Saludo de JARVIS al terminar el arranque, según lo que falló. */
export function saludoArranque(resultados = {}) {
  if (resultados.salud?.ok !== true) return 'Sin conexión con el backend.'
  const conAvisos = lineasRegistro(resultados).some((lineaRegistro) => lineaRegistro.aviso || lineaRegistro.pendiente)
  return conAvisos ? 'Sistemas en línea con advertencias.' : 'Sistemas en línea. Bienvenido.'
}
