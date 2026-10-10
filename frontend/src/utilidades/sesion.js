// La intro se muestra una vez por sesión (SPEC §3). sessionStorage puede fallar (modo privado, almacenamiento
// bloqueado): todo va en try/catch y sin él la intro simplemente se vuelve a mostrar.

const CLAVE_INTRO = 'jarvistec.intro'

export function introVista() {
  try {
    return window.sessionStorage.getItem(CLAVE_INTRO) === 'vista'
  } catch {
    return false
  }
}

export function marcarIntroVista() {
  try {
    window.sessionStorage.setItem(CLAVE_INTRO, 'vista')
  } catch {
    // Sin almacenamiento: la intro se mostrará otra vez al recargar.
  }
}

/** Saltar la intro al cargar: VITE_SALTAR_INTRO=true, ya vista en la sesión o ?boot=off (solo desarrollo). */
export function saltarIntroAlCargar({ saltarPorEntorno, sinArranqueDesarrollo }) {
  return Boolean(saltarPorEntorno || sinArranqueDesarrollo || introVista())
}
