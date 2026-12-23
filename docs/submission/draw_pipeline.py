"""Draws docs/submission/pipeline.png, Figure 1 of the proposal.

Run from the repository root: uv run --with matplotlib python docs/submission/draw_pipeline.py
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

fig, ax = plt.subplots(figsize=(10, 4.2), dpi=200)
ax.set_xlim(0, 10)
ax.set_ylim(0, 4.2)
ax.axis("off")


def box(x, y, text, color, w=1.6, h=0.75):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04", fc=color, ec="#333",
                                lw=0.8))  # fmt: skip
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8)
    return x + w, y + h / 2


def arrow(x0, y0, x1, y1):
    ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="->", lw=1, color="#333"))


BROWSER, SERVER = "#dbeafe", "#fef3c7"
# Region labels
ax.add_patch(FancyBboxPatch((0.05, 0.2), 3.75, 3.85, boxstyle="round,pad=0.02", fc="none",
                            ec="#2563eb", ls="--"))  # fmt: skip
ax.text(1.9, 3.92, "Browser (video stays here)", ha="center", fontsize=8.5, color="#2563eb")
ax.add_patch(FancyBboxPatch((4.05, 0.2), 5.9, 3.85, boxstyle="round,pad=0.02", fc="none",
                            ec="#b45309", ls="--"))  # fmt: skip
ax.text(7.0, 3.92, "Local server (same laptop, CPU only)", ha="center", fontsize=8.5,
        color="#b45309")  # fmt: skip

# Sign to text/speech (top row)
y = 2.75
ax.text(0.15, 3.6, "Deaf signer  ->  hearing person", fontsize=8.5, weight="bold")
box(0.2, y, "Webcam\n16:9", BROWSER)
box(2.1, y, "MediaPipe\nHolistic\n73 landmarks", BROWSER)
box(4.25, y, "Normalise,\nresample 25 FPS,\nsegment", SERVER)
box(6.15, y, "4-network model\n(int8 ONNX)\nsign = gloss", SERVER)
box(8.05, y, "LLM sentence\n+ faithfulness\ncheck, Piper TTS", SERVER, w=1.75)
for x0, x1 in ((1.8, 2.1), (3.7, 4.25), (5.85, 6.15), (7.75, 8.05)):
    arrow(x0, y + 0.37, x1, y + 0.37)
ax.text(3.97, y + 0.15, "WebSocket", fontsize=6.5, ha="center")

# Speech/text to sign (bottom row)
y = 0.6
ax.text(0.15, 1.6, "Hearing person  ->  deaf signer", fontsize=8.5, weight="bold")
box(8.05, y, "Speech\n(faster-whisper)\nor typing", SERVER, w=1.75)
box(6.15, y, "Text to glosses\n(phrase matcher)", SERVER)
box(4.25, y, "Reference clip\nper gloss, or\nfingerspelling", SERVER)
box(2.1, y, "Animated\nskeleton\non screen", BROWSER)
for x0, x1 in ((8.05, 7.75), (6.15, 5.85), (4.25, 3.7)):
    arrow(x0, y + 0.37, x1, y + 0.37)

fig.savefig("docs/submission/pipeline.png", bbox_inches="tight")
