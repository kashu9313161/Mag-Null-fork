import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import { viteStaticCopy } from "vite-plugin-static-copy";

// Cesium loads web workers, images and CSS at runtime from CESIUM_BASE_URL,
// so its prebuilt static folders are copied into the served site as /cesium.
const cesiumSource = "node_modules/cesium/Build/Cesium";
// Where `uvicorn magnull.api.app:app --port 8765` listens; MAGNULL_API overrides it.
declare const process: { env: Record<string, string | undefined> }; // Node global, untyped here
const API = process.env.MAGNULL_API ?? "127.0.0.1:8765";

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
      "/source": `http://${API}`,
      "/coverage": `http://${API}`,
      "/contacts": `http://${API}`,
      "/alerts": `http://${API}`,
      "/actions": `http://${API}`,
      "/allowlist": `http://${API}`,
      "/evidence": `http://${API}`,
      "/history": `http://${API}`,
      "/export": `http://${API}`,
      "/workflow": `http://${API}`,
    },
  },
});
