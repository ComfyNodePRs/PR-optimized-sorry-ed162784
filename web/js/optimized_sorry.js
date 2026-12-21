// Optimized Sorry: when the attention knob is set to "optimized", ask the server whether the
// sm_120 FlashAttention build runs here (GET /optimized_sorry/status, kernels.py) and, if it
// does not, open a guide to the wheel that fits. Nothing is installed from here.
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const NODES = new Set(["DiTModelSorry", "DiTModelSorryLoader"]);
const KNOB = "attention";

function el(tag, style, text) {
  const e = document.createElement(tag);
  if (style) e.style.cssText = style;
  if (text !== undefined) e.textContent = text;
  return e;
}

function button(label, onClick) {
  const b = el(
    "button",
    "padding:6px 14px;border-radius:6px;cursor:pointer;border:1px solid var(--border-color,#555);" +
      "background:var(--comfy-input-bg,#222);color:var(--input-text,#ddd);font-size:13px",
    label
  );
  b.onclick = onClick;
  return b;
}

function commandBox(command) {
  const row = el("div", "display:flex;gap:6px;align-items:stretch;margin:4px 0 10px");
  const code = el(
    "pre",
    "flex:1;margin:0;padding:8px;border-radius:6px;background:var(--comfy-input-bg,#111);" +
      "white-space:pre-wrap;word-break:break-all;font-size:12px;user-select:text",
    command
  );
  const copy = button("Copy", async () => {
    try {
      await navigator.clipboard.writeText(command);
      copy.textContent = "Copied";
    } catch {
      copy.textContent = "Select and copy";
    }
  });
  row.append(code, copy);
  return row;
}

function showGuide(s) {
  const overlay = el(
    "div",
    "position:fixed;inset:0;z-index:10000;background:rgba(0,0,0,.55);display:flex;" +
      "align-items:center;justify-content:center"
  );
  const box = el(
    "div",
    "width:min(680px,92vw);max-height:86vh;overflow:auto;padding:20px 22px;border-radius:10px;" +
      "background:var(--comfy-menu-bg,#1e1e1e);color:var(--fg-color,#ddd);" +
      "border:1px solid var(--border-color,#444);font-size:14px;line-height:1.5"
  );
  const close = () => overlay.remove();
  overlay.onclick = (e) => e.target === overlay && close();

  box.append(el("h3", "margin:0 0 10px;font-size:17px", "Optimized attention: FlashAttention for RTX 50-series"));
  box.append(
    el(
      "p",
      "margin:0 0 12px;opacity:.85",
      "A FlashAttention 2.8.3 build for sm_120 cards with fp16 accumulation, made for Anima and " +
        "MOSS-Image. Until it is installed, this node runs ComfyUI's own attention."
    )
  );
  const env = `GPU: ${s.gpu ?? "none"}${s.capability ? ` (sm ${s.capability})` : ""} · ` +
    `torch ${s.torch} · CUDA ${s.cuda ?? "none"} · Python ${s.python} · ${s.platform}`;
  box.append(el("div", "margin:0 0 12px;font-size:12px;opacity:.7", env));

  const pip = `"${s.python_exe}" -m pip install --no-deps --force-reinstall "${s.wheel}"`;
  const uv = `uv pip install --python "${s.python_exe}" --no-deps --force-reinstall "${s.wheel}"`;
  const steps = () => {
    box.append(el("div", "font-weight:600", "Install into ComfyUI's Python"));
    box.append(commandBox(pip));
    box.append(el("div", "font-size:12px;opacity:.75", "or, in a uv environment:"));
    box.append(commandBox(uv));
    if (s.platform === "win32") {
      box.append(el("div", "font-size:12px;opacity:.75;margin-bottom:8px", "In PowerShell, put & before the command."));
    }
    box.append(el("div", "margin:4px 0 0", "Then restart ComfyUI; the knob defaults to optimized from then on."));
  };

  if (s.state === "restart") {
    box.append(el("p", "", `flash_attn ${s.flash_attn} is installed but was not loaded: restart ComfyUI to use it.`));
  } else if (s.state === "install") {
    steps();
  } else if (s.state === "torch") {
    box.append(
      el(
        "p",
        "",
        `The wheel needs torch 2.12 or newer built for CUDA 13; this ComfyUI runs torch ${s.torch} ` +
          `with CUDA ${s.cuda ?? "none"}. Update torch first, then install it:`
      )
    );
    steps();
  } else if (s.state === "gpu") {
    box.append(
      el(
        "p",
        "",
        `The build runs on RTX 50-series cards (sm_120) only; ${s.gpu ? `this GPU is sm ${s.capability}` : "no CUDA GPU was found"}. ` +
          "ComfyUI's attention stays in use."
      )
    );
  } else if (s.state === "platform") {
    box.append(el("p", "", `There are wheels for Linux x86_64 and Windows x64; this is ${s.platform}.`));
  }

  const actions = el("div", "display:flex;gap:8px;justify-content:flex-end;margin-top:16px");
  actions.append(
    button("Open the repository", () => window.open(s.repo, "_blank", "noopener")),
    button("Close", close)
  );
  box.append(actions);
  overlay.append(box);
  document.body.append(overlay);
}

async function check(widget, node) {
  let s;
  try {
    const r = await api.fetchApi("/optimized_sorry/status");
    s = await r.json();
  } catch (e) {
    console.warn("Optimized Sorry: status check failed", e);
    return;
  }
  if (s.state === "ready") return;
  // The knob shows what runs: back to default unless a restart will load the build.
  if (s.state !== "restart") {
    widget.value = "default";
    node.setDirtyCanvas?.(true, true);
  }
  showGuide(s);
}

app.registerExtension({
  name: "optimized_sorry.attention",
  nodeCreated(node) {
    if (!NODES.has(node.comfyClass)) return;
    const widget = node.widgets?.find((w) => w.name === KNOB);
    if (!widget) return;
    const callback = widget.callback;
    widget.callback = function (value, ...rest) {
      const out = callback?.apply(this, [value, ...rest]);
      if (value === "optimized") check(widget, node);
      return out;
    };
  },
});
