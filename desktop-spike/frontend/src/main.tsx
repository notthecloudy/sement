import { createRoot } from "react-dom/client";
import "./index.css";
import App from "./App";

// No StrictMode: spike page must run exactly once per load (dev double-mount
// would double-dispatch synthetic events against the singleton log).
createRoot(document.getElementById("root")!).render(<App />);
