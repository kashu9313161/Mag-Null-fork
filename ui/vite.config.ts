import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import { viteStaticCopy } from "vite-plugin-static-copy";

// Cesium loads web workers, images and CSS at runtime from CESIUM_BASE_URL,
// so its prebuilt static folders are copied into the served site as /cesium.
const cesiumSource = "node_modules/cesium/Build/Cesium";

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
    proxy: {
      "/ws": { target: "ws://127.0.0.1:8000", ws: true },
      "/config": "http://127.0.0.1:8000",
      "/health": "http://127.0.0.1:8000",
    },
  },
});
