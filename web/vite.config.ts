import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// Dev: the Python server (uvicorn server.app:app --port 8000) handles /api, /ws and /models.
const api = "http://localhost:8000";
export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: {
    proxy: { "/api": api, "/models": api, "/ws": { target: api, ws: true } },
  },
});
