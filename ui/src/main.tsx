import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { App } from "./App";
import { Prof } from "./perf";
import "./styles.css";

// Cesium fetches its workers and assets from here at runtime (copied by vite.config.ts).
(window as unknown as { CESIUM_BASE_URL: string }).CESIUM_BASE_URL = "/cesium";

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <Prof id="App">
      <App />
    </Prof>
  </StrictMode>,
);
