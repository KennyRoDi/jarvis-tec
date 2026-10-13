// JSON Schema (pydantic v2) → campos de formulario, valores iniciales, validación y conversión de tipos.
// Funciones puras: el formulario no conoce ningún modelo (frontend/SPEC.md §5).

// Capacidad aproximada en caracteres de una columna del formulario para los botones de un enum.
const CAPACIDAD_COLUMNA = 24
const CAPACIDAD_DOBLE = 52
const DECIMALES_INICIALES = 4

/** Resuelve `$ref` locales (#/$defs/...) y `anyOf` con null. Devuelve { esquema, nulo }. */
function normalizar(propiedad, raiz) {
  let esquema = propiedad
  if (esquema?.$ref) {
    const nombre = esquema.$ref.split('/').pop()
    esquema = { ...raiz?.$defs?.[nombre], ...esquema, $ref: undefined }
  }
  const ramas = esquema?.anyOf ?? esquema?.oneOf
  if (Array.isArray(ramas)) {
    const noNulas = ramas.filter((rama) => rama.type !== 'null')
    const nulo = noNulas.length < ramas.length
    const base = normalizar(noNulas[0] ?? {}, raiz).esquema
    const { anyOf: _anyOf, oneOf: _oneOf, ...resto } = esquema
    return { esquema: { ...base, ...resto }, nulo }
  }
  return { esquema: esquema ?? {}, nulo: false }
}

function controlDeOpciones(opciones) {
  const etiquetas = opciones.map((opcion) => String(opcion))
  const capacidad = etiquetas.length * Math.max(...etiquetas.map((etiqueta) => etiqueta.length))
  if (etiquetas.length <= 4 && capacidad <= CAPACIDAD_COLUMNA) return { control: 'botones', anchoDoble: false }
  if (etiquetas.length <= 4 && capacidad <= CAPACIDAD_DOBLE) return { control: 'botones', anchoDoble: true }
  return { control: 'selector', anchoDoble: false }
}

/** Lista de campos en el orden de `properties`. */
export function camposDesdeEsquema(esquemaEntrada) {
  const propiedades = esquemaEntrada?.properties ?? {}
  const requeridos = new Set(esquemaEntrada?.required ?? [])

  return Object.entries(propiedades).map(([nombre, propiedad]) => {
    const { esquema, nulo } = normalizar(propiedad, esquemaEntrada)
    const campo = {
      nombre,
      etiqueta: esquema.description || nombre,
      obligatorio: requeridos.has(nombre) && !nulo,
      defecto: esquema.default,
      ejemplo: esquema.examples?.[0],
      anchoDoble: false,
    }

    if (Array.isArray(esquema.enum)) {
      return { ...campo, tipo: 'opciones', opciones: esquema.enum, ...controlDeOpciones(esquema.enum) }
    }
    switch (esquema.type) {
      case 'boolean':
        return { ...campo, tipo: 'booleano', control: 'botones', opciones: [true, false] }
      case 'integer':
      case 'number':
        return {
          ...campo,
          tipo: esquema.type === 'integer' ? 'entero' : 'numero',
          control: 'numero',
          minimo: esquema.minimum ?? esquema.exclusiveMinimum,
          maximo: esquema.maximum ?? esquema.exclusiveMaximum,
          minimoExclusivo: esquema.exclusiveMinimum != null && esquema.minimum == null,
          maximoExclusivo: esquema.exclusiveMaximum != null && esquema.maximum == null,
        }
      default:
        if (esquema.format === 'date') return { ...campo, tipo: 'fecha', control: 'fecha' }
        return {
          ...campo,
          tipo: 'texto',
          control: 'texto',
          longitudMinima: esquema.minLength,
          longitudMaxima: esquema.maxLength,
          patron: esquema.pattern,
        }
    }
  })
}

/**
 * Valores iniciales del formulario: parámetros del comando → entrada_ejemplo → default → examples → vacío
 * (un enum sin nada usa su primera opción). Los numéricos se guardan como texto, como los da un <input>, con
 * hasta 4 decimales (algunos ejemplos reales traen valores como 32.492813141683776).
 */
export function valoresIniciales(campos, entradaEjemplo = {}, parametros = {}) {
  return Object.fromEntries(
    campos.map((campo) => {
      const candidatos = [parametros?.[campo.nombre], entradaEjemplo?.[campo.nombre], campo.defecto, campo.ejemplo]
      let valor = candidatos.find((valorCandidato) => valorCandidato !== undefined && valorCandidato !== null)
      if (valor === undefined && campo.opciones) valor = campo.opciones[0]
      if (campo.tipo === 'opciones' || campo.tipo === 'booleano') return [campo.nombre, valor ?? null]
      if (valor === undefined) return [campo.nombre, '']
      const legible = typeof valor === 'number' && !Number.isInteger(valor) ? Number(valor.toFixed(DECIMALES_INICIALES)) : valor
      return [campo.nombre, String(legible)]
    }),
  )
}

const vacio = (valor) => valor === undefined || valor === null || valor === ''
const FECHA = /^\d{4}-\d{2}-\d{2}$/

/** Errores de validación local por campo: { nombre: mensaje }. Vacío si todo es válido. */
export function validarEntrada(campos, valores) {
  const errores = {}
  for (const campo of campos) {
    const valor = valores?.[campo.nombre]
    if (vacio(valor)) {
      if (campo.obligatorio) errores[campo.nombre] = 'Obligatorio'
      continue
    }
    const error = validarCampo(campo, valor)
    if (error) errores[campo.nombre] = error
  }
  return errores
}

function validarCampo(campo, valor) {
  switch (campo.tipo) {
    case 'opciones':
      return campo.opciones.includes(valor) ? null : 'Opción inválida'
    case 'booleano':
      return typeof valor === 'boolean' ? null : 'Opción inválida'
    case 'entero':
    case 'numero': {
      const numero = Number(valor)
      if (String(valor).trim() === '' || !Number.isFinite(numero)) return 'Debe ser un número'
      if (campo.tipo === 'entero' && !Number.isInteger(numero)) return 'Debe ser un número entero'
      if (campo.minimo != null && (campo.minimoExclusivo ? numero <= campo.minimo : numero < campo.minimo)) {
        return `${campo.minimoExclusivo ? 'Mayor que' : 'Mínimo'} ${campo.minimo}`
      }
      if (campo.maximo != null && (campo.maximoExclusivo ? numero >= campo.maximo : numero > campo.maximo)) {
        return `${campo.maximoExclusivo ? 'Menor que' : 'Máximo'} ${campo.maximo}`
      }
      return null
    }
    case 'fecha':
      return FECHA.test(valor) && !Number.isNaN(Date.parse(valor)) ? null : 'Fecha inválida (AAAA-MM-DD)'
    default: {
      const texto = String(valor)
      if (campo.longitudMinima != null && texto.length < campo.longitudMinima) return `Mínimo ${campo.longitudMinima} caracteres`
      if (campo.longitudMaxima != null && texto.length > campo.longitudMaxima) return `Máximo ${campo.longitudMaxima} caracteres`
      if (campo.patron && !new RegExp(campo.patron).test(texto)) return 'Formato inválido'
      return null
    }
  }
}

/**
 * Cuerpo para POST /predecir con el tipo de cada campo (los modelos `strict` rechazan "12" en lugar de 12).
 * Los opcionales vacíos se omiten para que el backend aplique su valor por defecto.
 */
export function convertirEntrada(campos, valores) {
  const entrada = {}
  for (const campo of campos) {
    const valor = valores?.[campo.nombre]
    if (vacio(valor)) continue
    if (campo.tipo === 'entero' || campo.tipo === 'numero') entrada[campo.nombre] = Number(valor)
    else entrada[campo.nombre] = valor
  }
  return entrada
}

/** Indica si `parametros` de un comando bastan para predecir sin abrir el formulario (SPEC §8). */
export function parametrosCompletos(esquemaEntrada, parametros = {}) {
  return (esquemaEntrada?.required ?? []).every((nombre) => !vacio(parametros?.[nombre]))
}

/**
 * Errores por campo desde el `detalle` de un 422. Acepta los elementos de FastAPI ({ loc, msg }) y la forma
 * { campo, mensaje } (pendiente de acordar con Dev A, SPEC §5).
 */
export function erroresDesdeDetalle(detalle) {
  if (!Array.isArray(detalle)) return {}
  const errores = {}
  for (const elemento of detalle) {
    // FastAPI: loc = ['body', 'campo', ...]; un loc de un solo elemento se refiere al cuerpo entero.
    const nombreCampo = Array.isArray(elemento?.loc) && elemento.loc.length > 1 ? elemento.loc[1] : null
    const campo = elemento?.campo ?? nombreCampo
    const mensaje = elemento?.mensaje ?? elemento?.msg
    if (typeof campo === 'string' && mensaje && !errores[campo]) errores[campo] = mensaje
  }
  return errores
}
