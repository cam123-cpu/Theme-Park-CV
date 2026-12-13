import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { Dashboard } from "./App";
import { HttpApi, type Api } from "./lib/api";
import { AppProvider } from "./lib/AppContext";
import { MockBackend } from "./fixtures/mockBackend";
import { FIXTURES, type FixtureId } from "./fixtures/snapshots";
import "./styles.css";

const params = new URLSearchParams(window.location.search);
let api: Api;
if (params.get("mock") === "1") {
  const f = params.get("fixture");
  api = new MockBackend(f && f in FIXTURES ? (f as FixtureId) : "hold_phone");
} else {
  api = new HttpApi("");
}

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <AppProvider api={api}>
      <Dashboard />
    </AppProvider>
  </StrictMode>,
);
