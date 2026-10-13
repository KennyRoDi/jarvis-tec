// Elección de la voz de JARVIS (SPEC §4). La Web Speech API no expone el género de una voz, así que se elige
// por nombre. Función pura: recibe la lista de voces ({ name, lang }) y no toca speechSynthesis.

/** Nombres masculinos conocidos en español (Windows, Edge y Chrome); coincidencia parcial. */
export const MASCULINAS = ['jorge online (natural)', 'jorge', 'raul', 'pablo', 'alvaro', 'dario', 'gonzalo', 'diego', 'enrique']

/** Nombres femeninos conocidos; la voz «Google español» de Chrome es femenina. */
export const FEMENINAS = ['sabina', 'helena', 'laura', 'dalia', 'paulina', 'monica', 'elvira', 'google espanol']

// Idiomas en orden de preferencia; luego cualquier es-*.
const IDIOMAS = [['es-mx', 'es-us', 'es-cr'], ['es-es']]

/** Minúsculas y sin acentos: «Raúl» → «raul». */
export const normalizar = (texto) =>
  String(texto ?? '')
    .normalize('NFD')
    .replace(/[̀-ͯ]/g, '')
    .toLowerCase()
    .trim()

const idioma = (voz) => normalizar(voz.lang).replace('_', '-')
const esEspanol = (voz) => idioma(voz).startsWith('es')
const contiene = (voz, nombres) => nombres.some((n) => normalizar(voz.name).includes(n))

/** Prioridad de idioma: 0 (es-MX/US/CR), 1 (es-ES), 2 (otro es-*). */
function prioridadIdioma(voz) {
  const i = IDIOMAS.findIndex((grupo) => grupo.includes(idioma(voz)))
  return i === -1 ? IDIOMAS.length : i
}

const porIdioma = (voces) => [...voces].sort((a, b) => prioridadIdioma(a) - prioridadIdioma(b))

/**
 * Elige la voz:
 *   1) la que se llama como `preferida` (VITE_VOZ), si está definida y existe;
 *   2) una masculina conocida en español, priorizando es-MX/es-US/es-CR y luego es-ES (y, dentro del mismo
 *      idioma, el orden de MASCULINAS: «Jorge Online (Natural)» primero);
 *   3) cualquier es-* que no sea femenina conocida;
 *   4) cualquier es-*;
 *   5) ninguna (null): se usa el respaldo del SPEC §4.
 * Devuelve { voz, motivo }.
 */
export function elegirVoz(voces = [], { preferida } = {}) {
  const lista = Array.from(voces ?? [])

  if (preferida) {
    const buscada = normalizar(preferida)
    const voz = lista.find((v) => normalizar(v.name) === buscada) ?? lista.find((v) => normalizar(v.name).includes(buscada))
    if (voz) return { voz, motivo: 'VITE_VOZ' }
  }

  const espanolas = lista.filter(esEspanol)
  const masculinas = espanolas
    .filter((v) => contiene(v, MASCULINAS))
    .sort((a, b) => {
      const porIdiomaAB = prioridadIdioma(a) - prioridadIdioma(b)
      if (porIdiomaAB) return porIdiomaAB
      const rango = (v) => MASCULINAS.findIndex((n) => normalizar(v.name).includes(n))
      return rango(a) - rango(b)
    })
  if (masculinas.length) return { voz: masculinas[0], motivo: 'masculina conocida' }

  const noFemeninas = porIdioma(espanolas.filter((v) => !contiene(v, FEMENINAS)))
  if (noFemeninas.length) return { voz: noFemeninas[0], motivo: 'español no femenina' }

  if (espanolas.length) return { voz: porIdioma(espanolas)[0], motivo: 'cualquier español' }
  return { voz: null, motivo: 'sin voz en español' }
}

/** Número de una variable de entorno dentro de [mínimo, máximo], o el valor por defecto. */
export function numeroEntorno(valor, porDefecto, minimo, maximo) {
  const numero = Number.parseFloat(valor)
  return Number.isFinite(numero) && numero >= minimo && numero <= maximo ? numero : porDefecto
}
