import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// Same convention as ilrs-engine: proxy /api to the Flask backend so the UI
// uses same-origin relative URLs (no CORS juggling, no hard-coded host).
// secure-rag's API runs on 5001 (ilrs-engine owns 5000).
export default defineConfig({
  plugins: [react()],
  server: {
    port: 5174,
    proxy: {
      '/api': {
        target: 'http://127.0.0.1:5001',
        changeOrigin: true,
      },
    },
  },
})
