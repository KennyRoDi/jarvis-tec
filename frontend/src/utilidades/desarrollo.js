// Parámetros de URL solo de desarrollo (SPEC §10) para reproducir los estados del prototipo.
// ?model=N selecciona el modelo N · ?run=1 lo ejecuta · ?err=api|noface|camdenied|unknown · ?boot=off

const ERRORES = ['api', 'noface', 'camdenied', 'unknown']

export function leerParametrosDesarrollo(busqueda) {
  const parametros = new URLSearchParams(busqueda)
  const numero = Number.parseInt(parametros.get('model'), 10)
  const error = parametros.get('err')
  return {
    modelo: Number.isInteger(numero) && numero > 0 ? numero : null,
    ejecutar: parametros.get('run') === '1',
    error: ERRORES.includes(error) ? error : null,
    sinArranque: parametros.get('boot') === 'off',
  }
}
