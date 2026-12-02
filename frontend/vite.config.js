import vue from '@vitejs/plugin-vue'
import { defineConfig } from 'vite'

// https://vite.dev/config/
export default defineConfig({
  plugins: [vue()],
  server: {
    allowedHosts: true,
    port: 5173,
    strictPort: true,
    proxy: {
      '/health': 'http://127.0.0.1:8000',
      '/upload': 'http://127.0.0.1:8000',
      '/documents': 'http://127.0.0.1:8000',
      '/conversations': 'http://127.0.0.1:8000',
      '/ws/chat': {
        target: 'ws://127.0.0.1:8000',
        ws: true,
      },
    },
  },
})
