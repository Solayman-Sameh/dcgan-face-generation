"""DCGAN Face Studio: Luxury Warm Editorial Web Application.

High-performance, clutter-free face generation and 60fps client-side morphing.
Designed for local execution and Hugging Face Spaces deployment:
    python app.py
"""

import base64
import io
import json
import os
import random
import tempfile
from pathlib import Path

import gradio as gr
from PIL import Image
import torch

from scripts.generate import load_generator

# -----------------------------------------------------------------------------
# 1. System Paths & Model Setup
# -----------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
VISUALS_DIR = ROOT / "results" / "visuals"
GALLERY_IMG = VISUALS_DIR / "matched_galleries.png"
WEIGHTS_PATH = ROOT / "models" / "generator_best_fid.pt"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_MODEL_CACHE: tuple[torch.nn.Module, dict] | None = None


def get_model() -> tuple[torch.nn.Module, dict]:
    """Lazily loads the 64x64 DCGAN generator via scripts.generate.load_generator."""
    global _MODEL_CACHE
    if _MODEL_CACHE is None:
        if not WEIGHTS_PATH.exists():
            raise FileNotFoundError(f"Model weights not found at: {WEIGHTS_PATH}")
        model, metadata = load_generator(WEIGHTS_PATH)
        _MODEL_CACHE = (model.to(DEVICE).eval(), metadata)
    return _MODEL_CACHE


# Preload the 64x64 generator at startup.
get_model()


# -----------------------------------------------------------------------------
# 2. Mathematical Kernels (Deterministic Sampling, SLERP, GIF Encoding)
# -----------------------------------------------------------------------------
def slerp(val: float, low: torch.Tensor, high: torch.Tensor) -> torch.Tensor:
    """Spherical Linear Interpolation to preserve constant vector norm in 100D."""
    low_norm = low / torch.norm(low, dim=-1, keepdim=True)
    high_norm = high / torch.norm(high, dim=-1, keepdim=True)
    dot = torch.clamp(torch.sum(low_norm * high_norm, dim=-1, keepdim=True), -1.0, 1.0)
    omega = torch.acos(dot)
    so = torch.sin(omega)
    if torch.abs(so).item() < 1e-6:
        return (1.0 - val) * low + val * high
    return (torch.sin((1.0 - val) * omega) / so) * low + (torch.sin(val * omega) / so) * high


def tensor_to_pil(batch_tensor: torch.Tensor) -> list[Image.Image]:
    """Converts a [-1, 1] tensor batch into 256x256 display/export PIL Images."""
    pixels = batch_tensor.detach().cpu().float().clamp(-1, 1).add(1).mul(127.5)
    raw_images = [Image.fromarray(img) for img in pixels.round().byte().permute(0, 2, 3, 1).numpy()]
    return [img.resize((256, 256), Image.Resampling.BICUBIC) for img in raw_images]


def pil_to_base64(image: Image.Image) -> str:
    """Encodes a PIL image to a Base64 data URI string."""
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=92)
    encoded = base64.b64encode(buffer.getvalue()).decode("utf-8")
    return f"data:image/jpeg;base64,{encoded}"


# -----------------------------------------------------------------------------
# 3. Interactive Component Generators
# -----------------------------------------------------------------------------
def generate_single_face(seed: int):
    """Generates a single preview face for a given seed without computing a morph."""
    model, meta = get_model()
    latent_dim = meta["latent_dim"]
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    z = torch.randn(1, latent_dim, 1, 1, generator=g).to(DEVICE)
    with torch.inference_mode():
        output = model(z)
    return tensor_to_pil(output)[0]


def generate_portrait(seed: int):
    """Renders a single centered portrait card for the Create Portraits stage."""
    seed_val = int(seed)
    img = generate_single_face(seed_val)
    img_b64 = pil_to_base64(img)
    return f"""
    <div style="display:flex; justify-content:center; padding:8px 0;">
        <div class="portrait-card" style="width:100%; max-width:360px;">
            <div class="portrait-img-wrap">
                <img src="{img_b64}" alt="Portrait #{seed_val}" />
            </div>
            <div class="portrait-meta">
                <span class="seed-badge">Seed #{seed_val}</span>
                <a href="{img_b64}" download="portrait_seed_{seed_val}.jpg" class="download-link" title="Download Full-Resolution">
                    <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                        <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"></path>
                        <polyline points="7 10 12 15 17 10"></polyline>
                        <line x1="12" y1="15" x2="12" y2="3"></line>
                    </svg>
                    Save
                </a>
            </div>
        </div>
    </div>
    """


def surprise_portrait():
    """Picks a random seed and immediately renders its portrait card."""
    new_seed = random.randint(1000, 999999)
    return new_seed, generate_portrait(new_seed)


def surprise_and_generate():
    """Picks a random seed and immediately renders its single-face preview."""
    new_seed = random.randint(1000, 999999)
    return new_seed, generate_single_face(new_seed)


def _render_morph_frames(seed_a: int, seed_b: int, num_steps: int = 21) -> list[Image.Image]:
    """Synthesizes num_steps SLERP frames between two seeded latent vectors."""
    model, meta = get_model()
    latent_dim = meta["latent_dim"]
    g_a = torch.Generator(device="cpu").manual_seed(int(seed_a))
    g_b = torch.Generator(device="cpu").manual_seed(int(seed_b))
    z_a = torch.randn(latent_dim, generator=g_a)
    z_b = torch.randn(latent_dim, generator=g_b)
    frames_z = [
        slerp(i / (num_steps - 1), z_a, z_b).view(1, latent_dim, 1, 1)
        for i in range(num_steps)
    ]
    batch_z = torch.cat(frames_z, dim=0).to(DEVICE)
    with torch.inference_mode():
        output = model(batch_z)
    return tensor_to_pil(output)


def compute_morph_trajectory(seed_a: int, seed_b: int):
    """Computes a 21-frame SLERP trajectory between two faces and returns client-side viewer."""
    images = _render_morph_frames(seed_a, seed_b)
    face_a_img = images[0]
    face_b_img = images[-1]
    
    b64_frames = [pil_to_base64(img) for img in images]
    frames_json = json.dumps(b64_frames)
    
    viewer_html = f"""
    <div id="morph-frames-store" data-frames='{frames_json}' style="display:none;"></div>
    <div class="morph-studio-container">
        <div class="morph-viewport">
            <div class="morph-toolbar">
                <button class="morph-tb-btn" onclick="window.toggleMorphFullscreen()" title="Fullscreen" type="button">
                    <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                        <path d="M8 3H5a2 2 0 0 0-2 2v3m18 0V5a2 2 0 0 0-2-2h-3m0 18h3a2 2 0 0 0 2-2v-3M3 16v3a2 2 0 0 0 2 2h3"></path>
                    </svg>
                </button>
                <div class="tb-divider"></div>
                <button class="morph-tb-btn" onclick="window.downloadActiveMorphFrame()" title="Download Frame" type="button">
                    <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                        <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"></path>
                        <polyline points="7 10 12 15 17 10"></polyline>
                        <line x1="12" y1="15" x2="12" y2="3"></line>
                    </svg>
                </button>
                <div class="tb-divider"></div>
                <button class="morph-tb-btn" onclick="window.shareActiveMorphFrame()" title="Share / Copy Image" type="button">
                    <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                        <circle cx="18" cy="5" r="3"></circle>
                        <circle cx="6" cy="12" r="3"></circle>
                        <circle cx="18" cy="19" r="3"></circle>
                        <line x1="8.59" y1="13.51" x2="15.42" y2="17.49"></line>
                        <line x1="15.41" y1="6.51" x2="8.59" y2="10.49"></line>
                    </svg>
                </button>
            </div>
            <img id="active-morph-frame" src="{b64_frames[10]}" alt="Interpolation frame" />
            <div class="morph-badge-overlay">
                <span id="morph-step-indicator">Blend Midpoint (50%)</span>
            </div>
        </div>
        
        <div class="morph-scrubber-deck">
            <button id="morph-play-btn" class="scrub-btn" onclick="window.toggleMorphPlayback()" type="button">
                <svg id="play-icon" width="16" height="16" viewBox="0 0 24 24" fill="currentColor">
                    <polygon points="5 3 19 12 5 21 5 3"></polygon>
                </svg>
                <span id="play-label">Play</span>
            </button>
            <input type="range" id="morph-range-slider" min="0" max="20" value="10" 
                   oninput="window.onMorphScrub(this.value)" class="warm-range-slider" />
            <span class="scrub-status">21 Frames</span>
        </div>
    </div>
    """
    return face_a_img, face_b_img, viewer_html


def export_looping_gif(seed_a: int, seed_b: int):
    """Generates and exports an optimized ping-pong looping GIF."""
    images = _render_morph_frames(seed_a, seed_b)
    ping_pong = images + images[-2:0:-1]

    out_dir = Path(tempfile.gettempdir()) / "dcgan_face_studio_exports"
    out_dir.mkdir(parents=True, exist_ok=True)
    gif_path = out_dir / f"face_morph_{int(seed_a)}_to_{int(seed_b)}.gif"

    ping_pong[0].save(
        gif_path,
        format="GIF",
        save_all=True,
        append_images=ping_pong[1:],
        duration=65,  # ~15 fps
        loop=0,
        optimize=True,
    )
    return str(gif_path)


# -----------------------------------------------------------------------------
# 4. Custom CSS & Head JavaScript: "Warm Editorial Studio" Design System
# -----------------------------------------------------------------------------
HEAD_JS = """
<script>
window.onMorphScrub = function(val) {
    var store = document.getElementById("morph-frames-store");
    if (!store) return;
    try {
        var frames = JSON.parse(store.getAttribute("data-frames") || "[]");
        var idx = parseInt(val, 10);
        window.morphIndex = idx;
        var frameEl = document.getElementById("active-morph-frame");
        var badgeEl = document.getElementById("morph-step-indicator");
        if (frameEl && frames[idx]) {
            frameEl.src = frames[idx];
        }
        if (badgeEl) {
            var pct = Math.round((idx / (frames.length > 1 ? frames.length - 1 : 1)) * 100);
            badgeEl.innerText = "Blend Progress (" + pct + "%)";
        }
    } catch(e) {
        console.error("Scrub error:", e);
    }
};

window.toggleMorphPlayback = function() {
    window.morphPlaying = !window.morphPlaying;
    var label = document.getElementById("play-label");
    var icon = document.getElementById("play-icon");
    var store = document.getElementById("morph-frames-store");
    if (!store) return;
    try {
        var frames = JSON.parse(store.getAttribute("data-frames") || "[]");
        var maxIdx = frames.length > 0 ? frames.length - 1 : 20;

        if (window.morphPlaying) {
            if (label) label.innerText = "Pause";
            if (icon) icon.innerHTML = '<rect x="6" y="4" width="4" height="16"></rect><rect x="14" y="4" width="4" height="16"></rect>';
            if (!window.morphDirection) window.morphDirection = 1;
            if (typeof window.morphIndex === 'undefined') window.morphIndex = 10;
            window.morphInterval = setInterval(function() {
                window.morphIndex += window.morphDirection;
                if (window.morphIndex >= maxIdx) {
                    window.morphIndex = maxIdx;
                    window.morphDirection = -1;
                } else if (window.morphIndex <= 0) {
                    window.morphIndex = 0;
                    window.morphDirection = 1;
                }
                var slider = document.getElementById("morph-range-slider");
                if (slider) slider.value = window.morphIndex;
                window.onMorphScrub(window.morphIndex);
            }, 75);
        } else {
            if (label) label.innerText = "Play";
            if (icon) icon.innerHTML = '<polygon points="5 3 19 12 5 21 5 3"></polygon>';
            if (window.morphInterval) clearInterval(window.morphInterval);
        }
    } catch(e) {
        console.error("Playback error:", e);
    }
};

window.downloadActiveMorphFrame = function() {
    var frame = document.getElementById("active-morph-frame");
    if (!frame || !frame.src) return;
    var a = document.createElement("a");
    a.href = frame.src;
    var idx = typeof window.morphIndex !== 'undefined' ? window.morphIndex : 10;
    a.download = "blended_face_frame_" + idx + ".jpg";
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
};

window.toggleMorphFullscreen = function() {
    var el = document.getElementById("active-morph-frame");
    if (!el) return;
    if (!document.fullscreenElement) {
        if (el.requestFullscreen) {
            el.requestFullscreen();
        } else if (el.webkitRequestFullscreen) {
            el.webkitRequestFullscreen();
        }
    } else {
        if (document.exitFullscreen) {
            document.exitFullscreen();
        }
    }
};

window.shareActiveMorphFrame = function() {
    var frame = document.getElementById("active-morph-frame");
    if (!frame || !frame.src) return;
    if (navigator.share) {
        fetch(frame.src)
            .then(function(res) { return res.blob(); })
            .then(function(blob) {
                var file = new File([blob], "blended_face.jpg", { type: "image/jpeg" });
                navigator.share({
                    title: "DCGAN Blended Face",
                    files: [file]
                }).catch(function() {});
            }).catch(function() {});
    } else {
        navigator.clipboard.writeText(frame.src).then(function() {
            var badge = document.getElementById("morph-step-indicator");
            if (badge) {
                var prev = badge.innerText;
                badge.innerText = "✓ Copied to clipboard!";
                setTimeout(function() { badge.innerText = prev; }, 1800);
            }
        }).catch(function() {});
    }
};
</script>
"""

WARM_EDITORIAL_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Instrument+Serif:ital@0;1&family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');

:root {
    --bg-canvas: #FAF9F7;
    --bg-card: #FFFFFF;
    --border-hairline: #E7E5E4;
    --text-primary: #1C1917;
    --text-secondary: #78716C;
    --btn-primary: #18181B;
    --btn-primary-hover: #27272A;
    --accent-terracotta: #C2410C;
    --font-serif: 'Instrument Serif', Georgia, serif;
    --font-sans: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    --font-mono: 'JetBrains Mono', monospace;
}

body, .gradio-container {
    background-color: var(--bg-canvas) !important;
    font-family: var(--font-sans) !important;
    color: var(--text-primary) !important;
    width: 100% !important;
    max-width: 1120px !important;
    margin: 0 auto !important;
    padding: 24px 16px !important;
}

/* Hide noisy default reset/undo icons on sliders and numeric inputs */
button[aria-label="Reset"],
button[title="Reset"],
button[aria-label*="reset" i],
button[title*="reset" i],
button.action-button,
.slider-container button,
.undo-button,
.clear-button,
.icon-button[aria-label="Reset"] {
    display: none !important;
}

footer {
    display: none !important;
}

.studio-masthead {
    text-align: center;
    padding: 32px 0 20px 0;
    margin-bottom: 24px;
    border-bottom: 1px solid var(--border-hairline);
}

.studio-title {
    font-family: var(--font-serif);
    font-size: 3.25rem;
    font-weight: 400;
    line-height: 1.1;
    letter-spacing: -0.02em;
    color: var(--text-primary);
    margin: 0 0 8px 0;
}

.studio-subtitle {
    font-size: 0.95rem;
    font-weight: 400;
    color: var(--text-secondary);
    margin: 0 0 16px 0;
    letter-spacing: 0.01em;
}

.studio-badge {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    font-family: var(--font-mono);
    font-size: 0.75rem;
    font-weight: 500;
    background: #F5F5F4;
    color: #44403C;
    padding: 4px 12px;
    border-radius: 9999px;
    border: 1px solid var(--border-hairline);
}

.status-dot {
    width: 6px;
    height: 6px;
    border-radius: 50%;
    background: var(--accent-terracotta);
}

.tab-nav {
    border-bottom: 1px solid var(--border-hairline) !important;
    margin-bottom: 24px !important;
    gap: 20px !important;
}

.tab-nav button {
    font-family: var(--font-sans) !important;
    font-size: 0.925rem !important;
    font-weight: 500 !important;
    color: var(--text-secondary) !important;
    border: none !important;
    background: transparent !important;
    padding: 10px 4px !important;
    position: relative !important;
    transition: color 0.15s ease !important;
}

.tab-nav button.selected {
    color: var(--text-primary) !important;
    font-weight: 600 !important;
}

.tab-nav button.selected::after {
    content: '';
    position: absolute;
    bottom: -1px;
    left: 0;
    right: 0;
    height: 2px;
    background: var(--accent-terracotta) !important;
}

.studio-controls-card {
    background: var(--bg-card) !important;
    border: 1px solid var(--border-hairline) !important;
    border-radius: 14px !important;
    padding: 22px !important;
    box-shadow: 0 1px 3px rgba(0, 0, 0, 0.02) !important;
}

.section-label {
    font-size: 0.8rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--text-secondary);
    margin-bottom: 14px;
}

input[type="number"]::-webkit-outer-spin-button,
input[type="number"]::-webkit-inner-spin-button {
    -webkit-appearance: none !important;
    margin: 0 !important;
}
input[type="number"] {
    -moz-appearance: textfield !important;
}

.matte-btn {
    background: var(--btn-primary) !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 9px !important;
    padding: 12px 18px !important;
    font-weight: 500 !important;
    font-size: 0.9rem !important;
    letter-spacing: 0.01em !important;
    transition: background 0.15s ease, transform 0.1s ease !important;
    cursor: pointer !important;
}

.matte-btn:hover {
    background: var(--btn-primary-hover) !important;
    transform: translateY(-1px) !important;
}

.icon-sub-btn {
    background: #F5F5F4 !important;
    border: 1px solid var(--border-hairline) !important;
    border-radius: 8px !important;
    padding: 8px 12px !important;
    font-size: 0.85rem !important;
    color: var(--text-primary) !important;
    cursor: pointer !important;
    transition: all 0.15s ease !important;
}

.icon-sub-btn:hover {
    background: #E7E5E4 !important;
}

.portrait-stage-grid {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(210px, 1fr));
    gap: 16px;
    width: 100%;
}

.portrait-card {
    background: var(--bg-card);
    border: 1px solid var(--border-hairline);
    border-radius: 12px;
    overflow: hidden;
    transition: transform 0.2s cubic-bezier(0.16, 1, 0.3, 1), box-shadow 0.2s ease;
}

.portrait-card:hover {
    transform: translateY(-3px);
    box-shadow: 0 8px 20px -6px rgba(0, 0, 0, 0.06);
}

.portrait-img-wrap {
    width: 100%;
    aspect-ratio: 1 / 1;
    background: #F5F5F4;
    overflow: hidden;
}

.portrait-img-wrap img {
    width: 100%;
    height: 100%;
    object-fit: cover;
    display: block;
}

.portrait-meta {
    padding: 10px 12px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    border-top: 1px solid var(--border-hairline);
}

.seed-badge {
    font-family: var(--font-mono);
    font-size: 0.775rem;
    font-weight: 500;
    color: var(--text-secondary);
}

.download-link {
    display: inline-flex;
    align-items: center;
    gap: 4px;
    font-size: 0.775rem;
    font-weight: 500;
    color: var(--text-primary);
    text-decoration: none;
    padding: 3px 8px;
    border-radius: 6px;
    background: #F5F5F4;
    transition: background 0.15s ease;
}

.download-link:hover {
    background: #E7E5E4;
}

.morph-studio-container {
    background: var(--bg-card);
    border: 1px solid var(--border-hairline);
    border-radius: 14px;
    padding: 24px;
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 18px;
    width: 100%;
    box-shadow: 0 1px 3px rgba(0, 0, 0, 0.02);
}

.morph-viewport {
    position: relative;
    width: 320px;
    height: 320px;
    border-radius: 14px;
    overflow: hidden;
    border: 1px solid var(--border-hairline);
    background: #F5F5F4;
    box-shadow: 0 4px 16px rgba(0, 0, 0, 0.05);
}

.morph-viewport img {
    width: 100%;
    height: 100%;
    object-fit: cover;
    display: block;
}

.morph-toolbar {
    position: absolute;
    top: 10px;
    right: 10px;
    display: inline-flex;
    align-items: center;
    background: rgba(255, 255, 255, 0.94) !important;
    backdrop-filter: blur(8px);
    border: 1px solid rgba(0, 0, 0, 0.1) !important;
    border-radius: 8px;
    padding: 3px 6px;
    box-shadow: 0 2px 8px rgba(0, 0, 0, 0.08);
    z-index: 20;
    gap: 3px;
}

.morph-tb-btn {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 28px;
    height: 28px;
    background: transparent !important;
    border: none !important;
    border-radius: 6px;
    color: #4B5563 !important;
    cursor: pointer !important;
    padding: 0 !important;
    transition: background 0.15s ease, color 0.15s ease;
}

.morph-tb-btn:hover {
    background: rgba(0, 0, 0, 0.06) !important;
    color: #111827 !important;
}

.morph-tb-btn svg {
    color: #4B5563 !important;
    stroke: #4B5563 !important;
    fill: none !important;
}

.morph-tb-btn:hover svg {
    color: #111827 !important;
    stroke: #111827 !important;
}

.tb-divider {
    width: 1px;
    height: 16px;
    background: rgba(0, 0, 0, 0.12);
    margin: 0 1px;
}

.morph-badge-overlay {
    position: absolute;
    bottom: 14px;
    left: 50%;
    transform: translateX(-50%);
    background: rgba(255, 255, 255, 0.94) !important;
    backdrop-filter: blur(8px);
    color: #18181B !important;
    font-family: var(--font-mono);
    font-size: 0.78rem;
    font-weight: 600;
    padding: 6px 14px;
    border-radius: 9999px;
    border: 1px solid rgba(0, 0, 0, 0.12) !important;
    box-shadow: 0 4px 12px rgba(0, 0, 0, 0.15) !important;
    white-space: nowrap;
    z-index: 10;
}

.morph-badge-overlay * {
    color: #18181B !important;
    font-weight: 600 !important;
}

.morph-scrubber-deck {
    display: flex;
    align-items: center;
    gap: 14px;
    width: 100%;
    max-width: 480px;
}

.scrub-btn {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    background: #18181B !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 8px !important;
    padding: 9px 18px !important;
    font-size: 0.88rem !important;
    font-weight: 600 !important;
    cursor: pointer !important;
    transition: background 0.15s ease !important;
}

.scrub-btn:hover {
    background: #27272A !important;
}

.scrub-btn *,
.scrub-btn svg,
.scrub-btn span {
    color: #FFFFFF !important;
    fill: #FFFFFF !important;
}

.warm-range-slider {
    flex: 1;
    accent-color: var(--accent-terracotta);
    cursor: pointer;
}

.scrub-status {
    font-family: var(--font-mono);
    font-size: 0.78rem;
    font-weight: 600;
    color: var(--text-primary) !important;
    white-space: nowrap;
}

.keyframe-card {
    background: var(--bg-card);
    border: 1px solid var(--border-hairline);
    border-radius: 12px;
    padding: 12px;
    text-align: center;
}

.keyframe-card h4 {
    margin: 0 0 6px 0;
    font-size: 0.75rem;
    font-weight: 600;
    letter-spacing: 0.04em;
    color: var(--text-secondary);
    text-transform: uppercase;
}

.editorial-callout {
    background: #FFFFFF;
    border: 1px solid var(--border-hairline);
    border-radius: 12px;
    padding: 20px;
    margin-top: 14px;
}

.callout-title {
    font-family: var(--font-serif);
    font-size: 1.5rem;
    font-weight: 400;
    margin: 0 0 8px 0;
    color: var(--text-primary);
}

.callout-body {
    font-size: 0.925rem;
    line-height: 1.6;
    color: #44403C;
    margin: 0 0 16px 0;
}

.comparison-image-wrap {
    border-radius: 8px;
    overflow: hidden;
    border: 1px solid var(--border-hairline);
    margin-top: 12px;
}
"""


# -----------------------------------------------------------------------------
# 5. Gradio App Definition
# -----------------------------------------------------------------------------
with gr.Blocks(title="DCGAN Face Studio") as demo:
    gr.HTML("""
    <header class="studio-masthead">
        <h1 class="studio-title">DCGAN Face Studio</h1>
        <p class="studio-subtitle">Synthesize lifelike AI portraits & blend faces with smooth transition animations</p>
        <div class="studio-badge">
            <span class="status-dot"></span>
            Trained on CelebA &bull; High-Fidelity Generative Adversarial Network
        </div>
    </header>
    """)

    with gr.Tabs() as main_tabs:
        # Tab 1: Create Portraits
        with gr.Tab("Create Portraits", id="tab_gen"):
            with gr.Row():
                with gr.Column(scale=1, min_width=290, elem_classes=["studio-controls-card"]):
                    gr.HTML('<div class="section-label">Generation Parameters</div>')
                    
                    randomize_btn = gr.Button("🔄", render=False, elem_id="seed-sync-btn")
                    seed_input = gr.Number(
                        value=42081, label="Seed (Face ID)", precision=0, buttons=[randomize_btn]
                    )
                        
                    generate_btn = gr.Button("✨ Generate Face", elem_classes=["matte-btn"])

                with gr.Column(scale=3):
                    gallery_output = gr.HTML(label="Portrait Stage")

        # Tab 2: Face Blending
        with gr.Tab("Face Blending", id="tab_morph"):
            with gr.Row():
                with gr.Column(scale=1, min_width=290, elem_classes=["studio-controls-card"]):
                    gr.HTML('<div class="section-label">Face Blend Controls</div>')

                    compute_morph_btn = gr.Button("✨ Blend Faces", elem_classes=["matte-btn"])

                    gr.HTML('<div class="section-label" style="margin-top: 18px;">Export</div>')
                    export_gif_btn = gr.Button("🎬 Download Looping GIF Animation", elem_classes=["icon-sub-btn"])
                    gif_download_output = gr.File(label="Download Animated GIF", visible=False)

                with gr.Column(scale=3):
                    gr.HTML('<div class="section-label">Source Faces for Transition</div>')
                    with gr.Row():
                        with gr.Column(scale=1, min_width=200, elem_classes=["keyframe-card"]):
                            gr.HTML("<h4>Starting Face</h4>")
                            img_face_a = gr.Image(label="Face A", show_label=False, interactive=False, height=180)
                            rand_a_btn = gr.Button("🔄", render=False, elem_id="rand-a-btn")
                            morph_seed_a = gr.Number(value=100, label="Starting Face ID", precision=0, buttons=[rand_a_btn])
                            gen_a_btn = gr.Button("Generate", scale=1, elem_classes=["matte-btn"])

                        with gr.Column(scale=1, min_width=200, elem_classes=["keyframe-card"]):
                            gr.HTML("<h4>Ending Face</h4>")
                            img_face_b = gr.Image(label="Face B", show_label=False, interactive=False, height=180)
                            rand_b_btn = gr.Button("🔄", render=False, elem_id="rand-b-btn")
                            morph_seed_b = gr.Number(value=2026, label="Ending Face ID", precision=0, buttons=[rand_b_btn])
                            gen_b_btn = gr.Button("Generate", scale=1, elem_classes=["matte-btn"])

                    gr.HTML('<div class="section-label" style="margin-top: 18px;">Continuous Morphing Animation</div>')
                    with gr.Row():
                        with gr.Column(scale=1):
                            morph_player_html = gr.HTML(label="Interactive Scrubber")

    # Footer Accordion
    with gr.Accordion("Behind the AI: Architecture & Training", open=False):
        gallery_b64 = ""
        if GALLERY_IMG.exists():
            gallery_b64 = pil_to_base64(Image.open(GALLERY_IMG))

        gr.HTML(f"""
        <div class="editorial-callout">
            <h3 class="callout-title">64×64 DCGAN Architecture &amp; Training</h3>
            <p class="callout-body">
                This application runs a <strong>Deep Convolutional Generative Adversarial Network (DCGAN)</strong>
                that synthesizes original 64×64 human portraits directly from 100-dimensional Gaussian latent vectors.
                The network was trained on <strong>30,720 curated portraits</strong> from the CelebA dataset over
                9 epochs (2,160 global steps) on dual Tesla T4 GPUs with mixed precision.
            </p>
            <p class="callout-body">
                Using balanced Adam learning rates (<code>lr_G = 0.0002</code>, <code>lr_D = 0.0001</code>) and
                BatchNorm-frozen discriminator gradients during generator updates maintained healthy adversarial
                equilibrium, reaching a best measured FID of <strong>159.51</strong> and KID of <strong>0.1724</strong>
                at epoch 8 on 5,000 CelebA validation images. Smooth morphing uses spherical linear interpolation
                (SLERP) in the 100D latent space.
            </p>
            {f'<div class="comparison-image-wrap"><img src="{gallery_b64}" alt="Generated face gallery progression across evaluated epochs" style="width:100%; display:block;" /></div>' if gallery_b64 else ''}
        </div>
        """)

    # Reactive Event Listeners
    randomize_btn.click(
        fn=surprise_portrait,
        inputs=[],
        outputs=[seed_input, gallery_output]
    )

    generate_btn.click(
        fn=generate_portrait,
        inputs=[seed_input],
        outputs=[gallery_output]
    )

    gen_a_btn.click(
        fn=generate_single_face,
        inputs=[morph_seed_a],
        outputs=[img_face_a]
    )
    gen_b_btn.click(
        fn=generate_single_face,
        inputs=[morph_seed_b],
        outputs=[img_face_b]
    )
    rand_a_btn.click(
        fn=surprise_and_generate,
        inputs=[],
        outputs=[morph_seed_a, img_face_a]
    )
    rand_b_btn.click(
        fn=surprise_and_generate,
        inputs=[],
        outputs=[morph_seed_b, img_face_b]
    )

    compute_morph_btn.click(
        fn=compute_morph_trajectory,
        inputs=[morph_seed_a, morph_seed_b],
        outputs=[img_face_a, img_face_b, morph_player_html]
    )

    def handle_gif_export(s_a, s_b):
        path = export_looping_gif(s_a, s_b)
        return gr.update(value=path, visible=True)

    export_gif_btn.click(
        fn=handle_gif_export,
        inputs=[morph_seed_a, morph_seed_b],
        outputs=[gif_download_output]
    )

    def startup():
        gallery_h = generate_portrait(42081)
        f_a, f_b, morph_h = compute_morph_trajectory(100, 2026)
        return gallery_h, f_a, f_b, morph_h

    demo.load(
        fn=startup,
        outputs=[gallery_output, img_face_a, img_face_b, morph_player_html]
    )


if __name__ == "__main__":
    demo.launch(
        server_name="127.0.0.1",
        server_port=int(os.getenv("GRADIO_SERVER_PORT", "7860")),
        css=WARM_EDITORIAL_CSS,
        head=HEAD_JS,
    )
