import path from 'node:path'
import react from '@vitejs/plugin-react'
import { defineConfig, searchForWorkspaceRoot } from 'vite'

// Diseño de referencia local (ignorado por git). Solo se enlaza en desarrollo (frontend/SPEC.md §10).
const RUTA_DISENO = path.resolve(import.meta.dirname, '..', '_diseno')

// https://vite.dev/config/
export default defineConfig(({ command }) => ({
  plugins: [react()],
  define: {
    __RUTA_DISENO__: JSON.stringify(command === 'serve' ? `/@fs/${RUTA_DISENO.split(path.sep).join('/')}` : ''),
  },
  server: {
    // Las llamadas a /api van al backend FastAPI (specs/api_rest_spec.md)
    proxy: { '/api': 'http://localhost:8000' },
    fs: { allow: [searchForWorkspaceRoot(process.cwd()), RUTA_DISENO] },
  },
  test: {
    // Solo lógica pura (SPEC §1): sin DOM
    environment: 'node',
  },
}))
