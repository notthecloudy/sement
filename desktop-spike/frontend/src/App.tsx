import { useEffect, useRef, useState } from "react";
import { Button, Modal, Slider, Tabs } from "@heroui/react";

// M2 desktop spike page: runs gates T1/T2(synthetic)/T3/T6/T7/T8 on load and
// writes one JSON log via the Tauri `write_log` command (console fallback).
// `?soakMs=25000` overrides the T1 soak duration.

type AnyRec = Record<string, unknown>;

const params = new URLSearchParams(location.search);
const SOAK_MS = Math.max(5000, Number(params.get("soakMs") ?? 25000) || 25000);

const supplier = {
  started_at: new Date().toISOString(),
  user_agent: navigator.userAgent,
  platform: navigator.platform,
  soak_ms_requested: SOAK_MS,
  gates: {} as AnyRec,
};

function stats(arr: number[]) {
  if (!arr.length) return { n: 0 };
  const s = [...arr].sort((a, b) => a - b);
  const pct = (p: number) => s[Math.min(s.length - 1, Math.floor((p / 100) * s.length))];
  return {
    n: s.length,
    mean_ms: +(s.reduce((a, b) => a + b, 0) / s.length).toFixed(3),
    p50_ms: +pct(50).toFixed(3),
    p95_ms: +pct(95).toFixed(3),
    p99_ms: +pct(99).toFixed(3),
    max_ms: +s[s.length - 1].toFixed(3),
    fps_mean: +(1000 / (s.reduce((a, b) => a + b, 0) / s.length)).toFixed(2),
    count_gt_16ms: s.filter((v) => v > 16).length,
    count_gt_33ms: s.filter((v) => v > 33.4).length,
  };
}

async function flushLog(tag: string) {
  supplier.gates["last_flush"] = `${tag} @ ${new Date().toISOString()}`;
  const body = JSON.stringify(supplier, null, 2);
  // eslint-disable-next-line no-console
  console.log(`SPIKE_LOG[${tag}] ${body.slice(0, 2000)}`);
  try {
    const { invoke } = await import("@tauri-apps/api/core");
    await invoke("write_log", { name: "spike-results.json", contents: body });
  } catch {
    // Browser-only dev mode: console above is the channel.
  }
}

function pointerFields(e: PointerEvent, source: string): AnyRec {
  let coalesced: AnyRec[] | null = null;
  try {
    const list = e.getCoalescedEvents?.() ?? [];
    coalesced = list.slice(0, 3).map((c) => ({
      pressure: c.pressure, width: c.width, height: c.height,
      tiltX: c.tiltX, tiltY: c.tiltY, twist: c.twist, clientX: c.clientX, clientY: c.clientY,
    }));
  } catch { /* noop */ }
  return {
    source, type: e.type, pointerId: e.pointerId, pointerType: e.pointerType,
    isPrimary: e.isPrimary, pressure: e.pressure, width: e.width, height: e.height,
    tiltX: e.tiltX, tiltY: e.tiltY, twist: e.twist,
    tangentialPressure: (e as PointerEvent & { tangentialPressure?: number }).tangentialPressure ?? null,
    clientX: e.clientX, clientY: e.clientY, offsetX: e.offsetX, offsetY: e.offsetY,
    coalesced_count: coalesced ? (e.getCoalescedEvents?.().length ?? null) : null,
    coalesced_sample: coalesced,
  };
}

export default function App() {
  const glRef = useRef<HTMLCanvasElement>(null);
  const maskRef = useRef<HTMLCanvasElement>(null);
  const wrapRef = useRef<HTMLDivElement>(null);
  const [status, setStatus] = useState("booting");
  const [modalOpen, setModalOpen] = useState(false);
  const [sliderVal, setSliderVal] = useState<number>(40);

  useEffect(() => {
    if ((supplier.gates as AnyRec).__ran) return;
    (supplier.gates as AnyRec).__ran = true;
    let cancelled = false;
    const timers: number[] = [];
    const later = (fn: () => void, ms: number) => { timers.push(window.setTimeout(fn, ms)); };

    const runInner = async () => {
      const gates = supplier.gates;
      const canvas = glRef.current!;
      const mask = maskRef.current!;
      const wrap = wrapRef.current!;

      // ---------- environment / T3 baseline ----------
      const dprEvents: AnyRec[] = [];
      const onResize = () => {
        dprEvents.push({ at: performance.now(), dpr: window.devicePixelRatio, inner: [innerWidth, innerHeight] });
      };
      addEventListener("resize", onResize);
      const mq = matchMedia(`(resolution: ${window.devicePixelRatio}dppx)`);
      mq.addEventListener?.("change", (e) => dprEvents.push({ at: performance.now(), mq_change_matches: e.matches, media: e.media }));

      gates.T3 = {
        devicePixelRatio: window.devicePixelRatio,
        innerWidth, innerHeight,
        screen: { width: screen.width, height: screen.height, availWidth: screen.availWidth, availHeight: screen.availHeight },
        colorDepth: screen.colorDepth,
        dpr_events: dprEvents,
        mixed_monitor_hotplug: "BLOCKED (single display on this host)",
      };

      await flushLog("boot");

      // ---------- T2 pen listener (real events) ----------
      const penEvents: AnyRec[] = [];
      const penHandler = (e: PointerEvent) => {
        const src = e.pointerId >= 9000 ? "synthetic" : "real";
        penEvents.push(pointerFields(e, src));
      };
      canvas.addEventListener("pointerdown", penHandler);
      canvas.addEventListener("pointermove", penHandler);
      canvas.addEventListener("pointerup", penHandler);
      gates.T2 = {
        hardware: "BLOCKED-hardware (no tablet assumed on this host)",
        events: penEvents,
        note: "synthetic entries labelled SYNTHETIC; real entries only from physical pointer",
      };

      // ---------- T7 shortcut listener ----------
      const keyEvents: AnyRec[] = [];
      const results7: AnyRec[] = [];
      const onKey = (e: KeyboardEvent) => {
        keyEvents.push({ type: e.type, key: e.key, code: e.code, ctrlKey: e.ctrlKey, metaKey: e.metaKey, altKey: e.altKey });
        if (e.code === "Space" || (e.code === "Space" && e.ctrlKey) || (e.key === " " && e.ctrlKey)) e.preventDefault();
      };
      const onWheel = (e: WheelEvent) => {
        keyEvents.push({ type: "wheel", ctrlKey: e.ctrlKey, deltaY: e.deltaY, deltaMode: e.deltaMode });
        if (e.ctrlKey) e.preventDefault();
      };
      addEventListener("keydown", onKey, true);
      addEventListener("wheel", onWheel, { capture: true, passive: false });

      // ---------- WebGL2 setup ----------
      const gl = canvas.getContext("webgl2", { antialias: true, powerPreference: "high-performance" });
      const glInfo: AnyRec = { webgl2_available: !!gl };
      let prog: WebGLProgram | null = null;
      if (gl) {
        const debug = gl.getExtension("WEBGL_debug_renderer_info");
        glInfo.max_texture_size = gl.getParameter(gl.MAX_TEXTURE_SIZE);
        glInfo.max_renderbuffer_size = gl.getParameter(gl.MAX_RENDERBUFFER_SIZE);
        glInfo.max_viewport_dims = gl.getParameter(gl.MAX_VIEWPORT_DIMS);
        glInfo.renderer = debug ? gl.getParameter(debug.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER);
        glInfo.vendor = debug ? gl.getParameter(debug.UNMASKED_VENDOR_WEBGL) : gl.getParameter(gl.VENDOR);
        glInfo.renderer_raw = gl.getParameter(gl.RENDERER);
        glInfo.vendor_raw = gl.getParameter(gl.VENDOR);
        glInfo.version = gl.getParameter(gl.VERSION);
        glInfo.shading_language_version = gl.getParameter(gl.SHADING_LANGUAGE_VERSION);
        glInfo.extensions_count = gl.getSupportedExtensions()?.length ?? null;
        const exts = gl.getSupportedExtensions() ?? [];
        glInfo.extensions_sample = exts.filter((x) => /texture|depth|color_buffer|compressed/.test(x)).slice(0, 20);

        try {
        const vs = `#version 300 es
          layout(location=0) in vec2 p; void main(){ gl_Position = vec4(p,0.,1.); }`;
        const fs = `#version 300 es
          precision highp float;
          uniform vec2 u_res; uniform vec2 u_center; uniform float u_scale;
          out vec4 o;
          float hash(vec2 p){ return fract(sin(dot(p, vec2(127.1,311.7)))*43758.5453); }
          void main(){
            vec2 w = u_center + (gl_FragCoord.xy - u_res*0.5) * u_scale;
            vec2 tile = floor(w/512.0);
            vec2 f = fract(w/512.0);
            float h = hash(tile);
            vec3 base = vec3(0.5+0.5*sin(w.x*0.012+h*6.28), 0.5+0.5*sin(w.y*0.011+h*4.0), 0.5+0.5*cos((w.x+w.y)*0.008));
            float border = (f.x<0.004||f.y<0.004||f.x>0.996||f.y>0.996) ? 0.0 : 1.0;
            float checker = mod(tile.x+tile.y,2.0)*0.08;
            o = vec4(base*(0.82+0.18*checker)*border + vec3(0.0,0.0,0.0)*0.0, 1.0);
            if(border==0.0) o = vec4(0.05,0.05,0.05,1.0);
          }`;
        const sh = (type: number, src: string) => {
          const s = gl.createShader(type)!; gl.shaderSource(s, src); gl.compileShader(s);
          if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s) ?? "shader");
          return s;
        };
        prog = gl.createProgram()!;
        gl.attachShader(prog, sh(gl.VERTEX_SHADER, vs));
        gl.attachShader(prog, sh(gl.FRAGMENT_SHADER, fs));
        gl.linkProgram(prog); gl.useProgram(prog);
        const buf = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, buf);
        gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
        gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
        } catch (e) {
          glInfo.shader_error = e instanceof Error ? `${e.name}: ${e.message}` : String(e);
          prog = null;
        }
      }
      let contextLost = 0;
      canvas.addEventListener("webglcontextlost", (e) => { contextLost++; e.preventDefault(); });

      // Size backing store BEFORE T3 checks (default 300x150 otherwise).
      {
        const r = wrap.getBoundingClientRect();
        const d = Math.min(devicePixelRatio || 1, 3);
        canvas.width = Math.max(2, Math.round(r.width * d));
        canvas.height = Math.max(2, Math.round(r.height * d));
        mask.width = canvas.width; mask.height = canvas.height;
        if (gl) gl.viewport(0, 0, canvas.width, canvas.height);
      }

      // ---------- T2 synthetic pen ----------
      const rect = canvas.getBoundingClientRect();
      const cx = rect.left + rect.width / 2, cy = rect.top + rect.height / 2;
      const synthPen = (type: string, pressure: number) => new PointerEvent(type, {
        pointerId: 9001, pointerType: "pen", isPrimary: true, pressure,
        width: 2, height: 2, tiltX: 15, tiltY: -10, twist: 30,
        tangentialPressure: 0.2, buttons: type === "pointerup" ? 0 : 1,
        clientX: cx, clientY: cy, bubbles: true, cancelable: true,
      } as PointerEventInit & { tangentialPressure: number });
      try {
        canvas.dispatchEvent(synthPen("pointerdown", 0.5));
        canvas.dispatchEvent(synthPen("pointermove", 0.7));
        canvas.dispatchEvent(synthPen("pointerup", 0));
      } catch (e) {
        (gates.T2 as AnyRec).synthetic_dispatch_error = e instanceof Error ? `${e.name}: ${e.message}` : String(e);
      }
      (gates.T2 as AnyRec).synthetic_events = penEvents.filter((p) => p.pointerId === 9001);
      (gates.T2 as AnyRec).synthetic_note = "SYNTHETIC PointerEvent dispatch (constructor fields); fields above are what the listener actually received";

      // ---------- T3 pointer-accuracy self-test (synthetic, known coords) ----------
      const mapping: AnyRec[] = [];
      for (const [fx, fy] of [[0.1, 0.1], [0.5, 0.5], [0.9, 0.9], [0.25, 0.75]] as const) {
        const clientX = rect.left + rect.width * fx;
        const clientY = rect.top + rect.height * fy;
        const before = penEvents.length;
        try {
          const ev = new PointerEvent("pointermove", {
            pointerId: 9100, pointerType: "mouse", isPrimary: true,
            clientX, clientY, bubbles: true, cancelable: true,
          });
          canvas.dispatchEvent(ev);
        } catch (e) {
          mapping.push({ dispatched_client: [clientX, clientY], dispatch_error: e instanceof Error ? `${e.name}: ${e.message}` : String(e) });
          continue;
        }
        const got = penEvents[before];
        const cssX = (clientX - rect.left), cssY = (clientY - rect.top);
        const devX = cssX * (canvas.width / rect.width), devY = cssY * (canvas.height / rect.height);
        mapping.push({
          dispatched_client: [clientX, clientY],
          received_client: got ? [got.clientX, got.clientY] : null,
          client_error_px: got ? Math.hypot(Number(got.clientX) - clientX, Number(got.clientY) - clientY) : null,
          expected_device_px: [devX, devY],
          backing_size: [canvas.width, canvas.height],
          css_size: [rect.width, rect.height],
        });
      }
      (gates.T3 as AnyRec).pointer_accuracy_synthetic = mapping;
      (gates.T3 as AnyRec).pointer_accuracy_max_client_error_px =
        Math.max(...mapping.map((m) => (m.client_error_px as number) ?? 0));
      (gates.T3 as AnyRec).canvas_backing_vs_css = {
        backing: [canvas.width, canvas.height], css: [rect.width, rect.height],
        ratio: [canvas.width / rect.width, canvas.height / rect.height],
        backing_equals_css_times_dpr: Math.abs(canvas.width - rect.width * devicePixelRatio) < 2,
      };
      // synthetic resize handling
      const ro: AnyRec[] = [];
      const observer = new ResizeObserver((entries) => {
        for (const en of entries) ro.push({ at: performance.now(), w: en.contentRect.width, h: en.contentRect.height, dpr: devicePixelRatio });
      });
      observer.observe(wrap);
      wrap.style.width = "60%";
      later(() => { wrap.style.width = "100%"; }, 400);
      later(() => { (gates.T3 as AnyRec).synthetic_resize_observer = ro; observer.disconnect(); }, 900);

      // ---------- T7 synthetic shortcuts ----------
      const fireKey = (init: KeyboardEventInit & { code: string }) => {
        const ev = new KeyboardEvent("keydown", { ...init, bubbles: true, cancelable: true });
        const notPrevented = window.dispatchEvent(ev);
        results7.push({ kind: "keydown", key: ev.key, code: ev.code, ctrlKey: ev.ctrlKey, dispatch_returned_true: notPrevented, defaultPrevented: ev.defaultPrevented });
      };
      const fireWheel = (ctrlKey: boolean) => {
        const ev = new WheelEvent("wheel", { ctrlKey, deltaY: 120, bubbles: true, cancelable: true });
        const notPrevented = window.dispatchEvent(ev);
        results7.push({ kind: "wheel", ctrlKey, dispatch_returned_true: notPrevented, defaultPrevented: ev.defaultPrevented });
      };
      fireKey({ key: " ", code: "Space" });
      fireKey({ key: " ", code: "Space", ctrlKey: true });
      fireKey({ key: "a", code: "KeyA" });
      fireWheel(true);
      fireWheel(false);
      gates.T7 = {
        synthetic: results7,
        listener_seen: keyEvents,
        note: "SYNTHETIC dispatch on Linux/WebKitGTK only; other OSes BLOCKED-platform",
      };

      await flushLog("pre-soak");

      // ---------- T1 soak ----------
      setStatus(`T1 soak ${SOAK_MS}ms`);
      const frameTimes: number[] = [];
      const t1 = { gl: glInfo, virtual_image: { width: 4000, height: 4000, megapixels: 16.0, tile_px: 512, tiles_x: 8, tiles_y: 8, tiles: 64, pyramid_levels: [4000, 2000, 1000, 500] }, context_lost_events: 0 };
      gates.T1 = t1;
      const soakStart = performance.now();
      let lastTs = performance.now();
      let flushAt = soakStart + 5000;
      const sizeCanvas = () => {
        const r = wrap.getBoundingClientRect();
        const dpr = Math.min(devicePixelRatio || 1, 3);
        const w = Math.max(2, Math.round(r.width * dpr));
        const h = Math.max(2, Math.round(r.height * dpr));
        if (canvas.width !== w) canvas.width = w;
        if (canvas.height !== h) canvas.height = h;
        if (mask.width !== w) mask.width = w;
        if (mask.height !== h) mask.height = h;
        if (gl) gl.viewport(0, 0, canvas.width, canvas.height);
      };
      sizeCanvas();
      const t1loop = (ts: number) => {
        if (cancelled) return;
        const dt = ts - lastTs; lastTs = ts;
        if (frameTimes.length || ts > soakStart + 50) frameTimes.push(dt);
        const elapsed = ts - soakStart;
        sizeCanvas();
        if (gl && prog) {
          const uRes = gl.getUniformLocation(prog, "u_res");
          const uC = gl.getUniformLocation(prog, "u_center");
          const uS = gl.getUniformLocation(prog, "u_scale");
          const zoom = 1.1 + 0.7 * Math.sin(elapsed / 4000);
          const centerX = 2000 + 1400 * Math.sin(elapsed / 9000);
          const centerY = 2000 + 1400 * Math.cos(elapsed / 11000);
          gl.uniform2f(uRes, canvas.width, canvas.height);
          gl.uniform2f(uC, centerX, centerY);
          gl.uniform1f(uS, 1.0 / zoom);
          gl.drawArrays(gl.TRIANGLES, 0, 3);
        }
        if (ts >= flushAt) {
          flushAt += 5000;
          (t1 as AnyRec).partial = { elapsed_ms: Math.round(elapsed), frames: frameTimes.length, ...stats(frameTimes.slice(-300)) };
          void flushLog("t1-partial");
        }
        if (elapsed < SOAK_MS) requestAnimationFrame(t1loop);
        else void finishT1();
      };
      requestAnimationFrame(t1loop);

      const finishT1 = async () => {
        if (cancelled) return;
        (t1 as AnyRec).context_lost_events = contextLost;
        (t1 as AnyRec).frame_times = stats(frameTimes);
        (t1 as AnyRec).duration_ms = Math.round(performance.now() - soakStart);
        (t1 as AnyRec).dpr = devicePixelRatio;
        (t1 as AnyRec).canvas_backing = [canvas.width, canvas.height];
        await flushLog("t1-done");

        // ---------- T8 synthetic dab replay ----------
        setStatus("T8 dab replay");
        const ctx2d = mask.getContext("2d");
        const deltas: number[] = [];
        let applied = 0;
        const TOTAL = 10000, PER_FRAME = 250;
        await new Promise<void>((resolve) => {
          let prev = performance.now();
          const step = (ts: number) => {
            deltas.push(ts - prev); prev = ts;
            if (ctx2d) {
              ctx2d.globalAlpha = 0.6; ctx2d.fillStyle = "#ffcc00";
              for (let i = 0; i < PER_FRAME && applied < TOTAL; i++, applied++) {
                const t = applied / TOTAL;
                const x = (0.5 + 0.42 * Math.sin(t * Math.PI * 8)) * mask.width;
                const y = (0.5 + 0.42 * Math.cos(t * Math.PI * 6)) * mask.height;
                const r = 3 + 9 * Math.abs(Math.sin(t * Math.PI * 20));
                ctx2d.beginPath(); ctx2d.arc(x, y, r, 0, Math.PI * 2); ctx2d.fill();
              }
            }
            if (applied < TOTAL) requestAnimationFrame(step); else resolve();
          };
          requestAnimationFrame(step);
        });
        gates.T8 = {
          label: "SYNTHETIC replay",
          dabs_applied: applied,
          per_frame: PER_FRAME,
          raf_frame_deltas: stats(deltas),
          note: "dabs drawn on 2D mask canvas overlay; deltas are rAF spacing during replay",
        };

        // ---------- T6 HeroUI computed styles ----------
        setStatus("T6 style check");
        await new Promise((r) => setTimeout(r, 300));
        const probe = (sel: string, label: string) => {
          const el = document.querySelector(sel);
          if (!el) return { label, found: false };
          const cs = getComputedStyle(el as Element);
          return {
            label, found: true, tag: (el as Element).tagName,
            backgroundColor: cs.backgroundColor, color: cs.color,
            fontFamily: cs.fontFamily, borderRadius: cs.borderRadius,
            display: cs.display, visibility: cs.visibility, opacity: cs.opacity,
          };
        };
        const probeLight = probe("[data-spike='probe-light']", "theme-probe-light");
        const probeDark = probe("[data-spike='probe-dark']", "theme-probe-dark");
        const tabDarkEl = document.querySelector("[data-spike='tab-dark']");
        const lightBtn = probe("[data-spike='btn-light']", "button-light");
        const darkBtn = probe("[data-spike='btn-dark']", "button-dark");
        const lightWrap = probe("[data-spike='wrap-light']", "wrap-light");
        const darkWrap = probe("[data-spike='wrap-dark']", "wrap-dark");
        const tabEl = document.querySelector("[data-spike='tab-light']");
        const sliderEl = document.querySelector("[data-spike='slider-light']");
        gates.T6 = {
          heroui_version_expected: "3.2.9",
          button_light: lightBtn, button_dark: darkBtn,
          wrap_light: lightWrap, wrap_dark: darkWrap,
          theme_probe_light: probeLight, theme_probe_dark: probeDark,
          theme_token_backgrounds_differ:
            (probeLight as AnyRec).backgroundColor !== (probeDark as AnyRec).backgroundColor,
          tab_dark_style: tabDarkEl ? (() => { const cs = getComputedStyle(tabDarkEl); return { backgroundColor: cs.backgroundColor, color: cs.color }; })() : null,
          light_dark_button_backgrounds_differ:
            (lightBtn as AnyRec).backgroundColor !== (darkBtn as AnyRec).backgroundColor,
          tab_present: !!tabEl, slider_present: !!sliderEl,
          tab_style: tabEl ? (() => { const cs = getComputedStyle(tabEl); return { backgroundColor: cs.backgroundColor, color: cs.color }; })() : null,
          dialog_opened_programmatically: modalOpen,
          dialog_probe: (gates as AnyRec).T6_dialog_probe ?? null,
          note: "computed styles read after mount; dark section uses data-theme=dark",
        };

        setStatus("done");
        await flushLog("final");
        // eslint-disable-next-line no-console
        console.log("SPIKE_DONE");
      };

      // open dialog briefly for T6 (after styles settle)
      later(() => setModalOpen(true), 1200);
      later(() => {
        (gates as AnyRec).T6_dialog_probe = {
          at_ms: 2000,
          dialog_dom_present: !!document.querySelector('[role="dialog"], dialog'),
          dialog_text: document.querySelector('[role="dialog"], dialog')?.textContent?.slice(0, 120) ?? null,
        };
      }, 2000);
      later(() => setModalOpen(false), 2500);

      return () => { cancelled = true; };
    };

    const run = async () => {
      try {
        await runInner();
      } catch (e) {
        supplier.gates.fatal_error = {
          at: new Date().toISOString(),
          name: e instanceof Error ? e.name : typeof e,
          message: e instanceof Error ? e.message : String(e),
          stack: e instanceof Error ? (e.stack ?? null) : null,
        };
        setStatus(`fatal: ${e instanceof Error ? e.message : String(e)}`);
        await flushLog("fatal");
      }
    };

    const cleanupPromise = run();
    return () => {
      cancelled = true;
      timers.forEach(clearTimeout);
      void cleanupPromise;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  return (
    <div style={{ fontFamily: "sans-serif", padding: 12 }}>
      <h1 style={{ fontSize: 18 }}>sement desktop spike</h1>
      <p data-testid="status">status: {status}</p>

      <div style={{ display: "flex", gap: 16, alignItems: "flex-start" }}>
        <section data-spike="wrap-light" data-theme="light" style={{ flex: "0 0 340px", border: "1px solid #888", padding: 12 }}>
          <h2 style={{ fontSize: 14 }}>HeroUI light</h2>
          <div data-spike="probe-light" className="bg-background text-foreground" style={{ padding: 4, marginBottom: 8 }}>theme tokens light</div>
          <Button data-spike="btn-light" onPress={() => setStatus("btn-light pressed")}>Light button</Button>
          <div style={{ marginTop: 12 }}>
            <Slider data-spike="slider-light" value={sliderVal} onChange={(v) => setSliderVal(v as number)}>
              <Slider.Output />
              <Slider.Track>
                <Slider.Fill />
                <Slider.Thumb />
              </Slider.Track>
            </Slider>
          </div>
          <div style={{ marginTop: 12 }}>
            <Tabs data-spike="tabs-light" defaultSelectedKey="a">
              <Tabs.ListContainer>
                <Tabs.List>
                  <Tabs.Tab data-spike="tab-light" id="a">Alpha<Tabs.Indicator /></Tabs.Tab>
                  <Tabs.Tab id="b">Beta<Tabs.Indicator /></Tabs.Tab>
                </Tabs.List>
              </Tabs.ListContainer>
              <Tabs.Panel id="a">Panel A</Tabs.Panel>
              <Tabs.Panel id="b">Panel B</Tabs.Panel>
            </Tabs>
          </div>
          <div style={{ marginTop: 12 }}>
            <Modal>
              <Modal.Backdrop isOpen={modalOpen} onOpenChange={setModalOpen}>
                <Modal.Container>
                  <Modal.Dialog>
                    <Modal.Header><Modal.Heading>Spike dialog</Modal.Heading></Modal.Header>
                    <Modal.Body>Dialog body (T6).</Modal.Body>
                    <Modal.Footer>
                      <Modal.CloseTrigger>Close</Modal.CloseTrigger>
                    </Modal.Footer>
                  </Modal.Dialog>
                </Modal.Container>
              </Modal.Backdrop>
            </Modal>
            <Button onPress={() => setModalOpen(true)}>Open dialog</Button>
          </div>
        </section>

        <section data-spike="wrap-dark" data-theme="dark" className="dark" style={{ flex: "0 0 340px", border: "1px solid #888", padding: 12, background: "#111", color: "#eee" }}>
          <h2 style={{ fontSize: 14 }}>HeroUI dark</h2>
          <div data-spike="probe-dark" className="bg-background text-foreground" style={{ padding: 4, marginBottom: 8 }}>theme tokens dark</div>
          <Button data-spike="btn-dark" variant="primary" onPress={() => setStatus("btn-dark pressed")}>Dark button</Button>
          <div style={{ marginTop: 12 }}>
            <Slider value={30} aria-label="dark slider">
              <Slider.Output />
              <Slider.Track>
                <Slider.Fill />
                <Slider.Thumb />
              </Slider.Track>
            </Slider>
          </div>
          <div style={{ marginTop: 12 }}>
            <Tabs defaultSelectedKey="x">
              <Tabs.ListContainer>
                <Tabs.List>
                  <Tabs.Tab data-spike="tab-dark" id="x">Xray<Tabs.Indicator /></Tabs.Tab>
                  <Tabs.Tab id="y">Yankee<Tabs.Indicator /></Tabs.Tab>
                </Tabs.List>
              </Tabs.ListContainer>
              <Tabs.Panel id="x">Panel X</Tabs.Panel>
              <Tabs.Panel id="y">Panel Y</Tabs.Panel>
            </Tabs>
          </div>
        </section>
      </div>

      <div ref={wrapRef} style={{ position: "relative", width: "100%", height: 420, marginTop: 16, border: "1px solid #444" }}>
        <canvas ref={glRef} data-spike="gl" style={{ position: "absolute", inset: 0, width: "100%", height: "100%", touchAction: "none" }} />
        <canvas ref={maskRef} data-spike="mask" style={{ position: "absolute", inset: 0, width: "100%", height: "100%", pointerEvents: "none" }} />
      </div>
      <p style={{ fontSize: 12 }}>WebGL2 tiled canvas above (procedural 4000x4000, 512px tiles). Brush dabs draw on the overlay mask canvas.</p>
    </div>
  );
}
