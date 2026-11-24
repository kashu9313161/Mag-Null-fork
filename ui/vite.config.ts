import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import { viteStaticCopy } from "vite-plugin-static-copy";

// Cesium loads web workers, images and CSS at runtime from CESIUM_BASE_URL,
// so its prebuilt static folders are copied into the served site as /cesium.
const cesiumSource = "node_modules/cesium/Build/Cesium";
const API = "127.0.0.1:8765"; // where `uvicorn magnull.api.app:app --port 8765` listens

export default defineConfig({
  plugins: [
    react(),
    viteStaticCopy({
      targets: ["Workers", "ThirdParty", "Assets", "Widgets"].map((dir) => ({
        src: `${cesiumSource}/${dir}`,
        dest: "cesium",
      })),
    }),
  ],
  server: {
    // Same-origin proxy to the FastAPI backend: no CORS setup needed.
    // 8765 rather than the common 8000 so other local servers don't collide.
    proxy: {
      "/ws": { target: `ws://${API}`, ws: true },
      "/config": `http://${API}`,
      "/health": `http://${API}`,
    },
  },
});
