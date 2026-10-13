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
const contiene = (voz, nombres) => nombres.some((nombre) => normalizar(voz.name).includes(nombre))

/** Prioridad de idioma: 0 (es-MX/US/CR), 1 (es-ES), 2 (otro es-*). */
function prioridadIdioma(voz) {
  const posicion = IDIOMAS.findIndex((grupo) => grupo.includes(idioma(voz)))
  return posicion === -1 ? IDIOMAS.length : posicion
}

const porIdioma = (voces) => [...voces].sort((primera, segunda) => prioridadIdioma(primera) - prioridadIdioma(segunda))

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
    const voz = lista.find((candidata) => normalizar(candidata.name) === buscada) ?? lista.find((candidata) => normalizar(candidata.name).includes(buscada))
    if (voz) return { voz, motivo: 'VITE_VOZ' }
  }

  const espanolas = lista.filter(esEspanol)
  const masculinas = espanolas
    .filter((candidata) => contiene(candidata, MASCULINAS))
    .sort((primera, segunda) => {
      const porIdiomaAB = prioridadIdioma(primera) - prioridadIdioma(segunda)
      if (porIdiomaAB) return porIdiomaAB
      const rango = (candidata) => MASCULINAS.findIndex((nombre) => normalizar(candidata.name).includes(nombre))
      return rango(primera) - rango(segunda)
    })
  if (masculinas.length) return { voz: masculinas[0], motivo: 'masculina conocida' }

  const noFemeninas = porIdioma(espanolas.filter((candidata) => !contiene(candidata, FEMENINAS)))
  if (noFemeninas.length) return { voz: noFemeninas[0], motivo: 'español no femenina' }

  if (espanolas.length) return { voz: porIdioma(espanolas)[0], motivo: 'cualquier español' }
  return { voz: null, motivo: 'sin voz en español' }
}

/** Número de una variable de entorno dentro de [mínimo, máximo], o el valor por defecto. */
export function numeroEntorno(valor, porDefecto, minimo, maximo) {
  const numero = Number.parseFloat(valor)
  return Number.isFinite(numero) && numero >= minimo && numero <= maximo ? numero : porDefecto
}
