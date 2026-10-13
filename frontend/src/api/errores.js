// Errores de la API con el formato de specs/api_rest_spec.md §1.1. Los usan cliente.js y mocks.js.

export class ApiError extends Error {
  constructor(status, { codigo, mensaje, detalle = null }) {
    super(mensaje)
    this.status = status
    this.codigo = codigo
    this.detalle = detalle
  }

  /** El `mensaje` del contrato (§1.1); es el mismo texto que `message`. */
  get mensaje() {
    return this.message
  }
}

// Código propio del frontend (no está en la spec): el backend no responde. Ver frontend/SPEC.md §6.
export const SIN_CONEXION = 'SIN_CONEXION'

export const errorSinConexion = () =>
  new ApiError(0, { codigo: SIN_CONEXION, mensaje: 'Sin conexión con el backend.', detalle: null })
