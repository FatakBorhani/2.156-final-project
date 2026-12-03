"""Poster draft: 36 x 48 in portrait, three columns, editable in PowerPoint."""
import math
import re

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

ROOT = "/Users/leifakerley/Documents/Repo/2.156-final-project/reports/final/"
FIG = ROOT + "figures/"
FONT = "Arial"
NAVY, BLUE, INK, MUTED, PANEL = "184f95", "2a78d6", "0b0b0b", "52514e", "f4f3ef"

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(36), Inches(48)
slide = prs.slides.add_slide(prs.slide_layouts[6])

M, G = 0.8, 0.6                      # outer margin, column gutter
CW = (36 - 2 * M - 2 * G) / 3        # column width
BODY, HEAD = 27, 44


def rgb(h):
    return RGBColor.from_string(h)


def rect(x, y, w, h, fill, line=None):
    s = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    s.fill.solid(); s.fill.fore_color.rgb = rgb(fill)
    if line:
        s.line.color.rgb = rgb(line)
    else:
        s.line.fill.background()
    s.shadow.inherit = False
    return s


def add_runs(p, text, size, color=INK, bold=False):
    for part in re.split(r"(\*\*.+?\*\*)", text):
        if not part:
            continue
        r = p.add_run()
        r.text = part[2:-2] if part.startswith("**") else part
        r.font.size, r.font.name = Pt(size), FONT
        r.font.bold = bold or part.startswith("**")
        r.font.color.rgb = rgb(color)


def textbox(x, y, w, paras, size=BODY, color=INK, align=PP_ALIGN.LEFT, spacing=0.35):
    """paras: list of str ('• ' prefix = bullet). Returns estimated height (in)."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(1))
    tf = tb.text_frame; tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0.05); tf.margin_top = tf.margin_bottom = Inches(0.02)
    chars = w * 72 / (size * 0.50)    # Arial average glyph width ~0.5 em
    h = 0.0
    for i, t in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.space_after = Pt(size * spacing)
        bullet = t.startswith("• ")
        if bullet:
            p.level = 0
            add_runs(p, "•  ", size, BLUE, bold=True)
            t = t[2:]
        add_runs(p, t, size, color)
        n = math.ceil(len(re.sub(r"\*\*", "", t)) / (chars - (3 if bullet else 0)))
        h += n * size * 1.2 / 72 + size * spacing / 72
    tb.height = Inches(h)
    return h


def header(x, y, w, text):
    rect(x, y, w, 0.95, NAVY)
    tb = slide.shapes.add_textbox(Inches(x + 0.3), Inches(y), Inches(w - 0.6), Inches(0.95))
    tf = tb.text_frame; tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_top = tf.margin_bottom = 0
    add_runs(tf.paragraphs[0], text, HEAD - 6, "ffffff", bold=True)
    return 1.25


def picture(x, y, w, path, caption=None, maxw=None):
    im = Image.open(FIG + path); ar = im.height / im.width
    pw = min(w, maxw or w); px = x + (w - pw) / 2
    slide.shapes.add_picture(FIG + path, Inches(px), Inches(y), Inches(pw))
    h = pw * ar + 0.15
    if caption:
        h += textbox(x, y + h, w, [caption], size=19, color=MUTED) + 0.1
    return h + 0.25


# ------------------------------------------------------------------ title banner
rect(0, 0, 36, 6.2, NAVY)
tb = slide.shapes.add_textbox(Inches(M), Inches(0.7), Inches(36 - 2 * M), Inches(5))
tf = tb.text_frame; tf.word_wrap = True
p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
add_runs(p, "Learned Search for Compact, Easier-to-Build Stellarators", 92, "ffffff", bold=True)
p = tf.add_paragraph(); p.alignment = PP_ALIGN.CENTER; p.space_before = Pt(24)
add_runs(p, "Leif Akerley, Joel Pederson, Fatak Borhani  ·  Team Three Body Problem", 44, "ffffff")
p = tf.add_paragraph(); p.alignment = PP_ALIGN.CENTER; p.space_before = Pt(10)
add_runs(p, "2.156 AI and Machine Learning for Engineering Design  ·  MIT  ·  Fall 2026", 34, "cde2fb")

# ------------------------------------------------------------------ key result strip
Y0 = 6.7
rect(M, Y0, 36 - 2 * M, 2.5, PANEL)
stats = [("0 → 1,018", "feasible designs from a dataset with none (Track A)"),
         ("160.1", "Track A hypervolume, vs. 129.8 for Proxima's baseline entry"),
         ("2×", "new feasible designs per simulation with the ML screen (Track B)"),
         ("0–15%", "of VAE and diffusion designs feasible, though the screen predicted 30 to 97%")]
sw = (36 - 2 * M) / 4
for i, (big, small) in enumerate(stats):
    tb = slide.shapes.add_textbox(Inches(M + i * sw + 0.3), Inches(Y0 + 0.2), Inches(sw - 0.6), Inches(2.2))
    tf = tb.text_frame; tf.word_wrap = True
    p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER; add_runs(p, big, 66, BLUE, bold=True)
    p = tf.add_paragraph(); p.alignment = PP_ALIGN.CENTER; add_runs(p, small, 22, INK)

TOP = Y0 + 3.0
cols = [M + k * (CW + G) for k in range(3)]

# ------------------------------------------------------------------ column 1
x, y = cols[0], TOP
y += header(x, y, CW, "Why stellarators, and why ML")
y += textbox(x, y, CW, [
    "A tokamak twists its magnetic field with a large plasma current, which can collapse in a "
    "disruption. A **stellarator** builds the twist into the field with 3-D coils, so it needs no "
    "current and can run steadily, although its plasma shape and coils are hard to design.",
])
y += picture(x, y, CW, "tokamak_stellarator.png", maxw=10.5)
y += textbox(x, y, CW, [
    "Every candidate shape needs an equilibrium solve that takes minutes, so design is a slow "
    "optimization over many coupled parameters, and the benchmark's baseline optimizer spends "
    "**1,400 to 2,300 CPU-hours per run**. We asked where ML can make that search cheaper.",
])
y += 0.3
y += header(x, y, CW, "The problem: Benchmark 3")
y += textbox(x, y, CW, [
    "Proxima Fusion's open benchmark (NeurIPS 2025): 182k plasma boundaries with their physics. "
    "A design is a Fourier boundary with **80 free coefficients** (3 field periods, modes ≤ 4).",
    "• **Feasible** = passes 5 physics requirements: quasi-isodynamic (QI) confinement, edge "
    "rotational transform, mirror ratio, flux compression, vacuum magnetic well.",
    "• **Score** = hypervolume of feasible designs in the trade-off between **compactness** (low "
    "aspect ratio A) and **coil simplicity** (high L∇B, the field-gradient scale length).",
    "• **No dataset design is feasible**, because all 68,191 fail QI.",
])
y += picture(x, y, CW, "dataset_outputs.png", "Dataset requirements (dashed: limit) and objectives.", maxw=10)
y += 0.1
y += header(x, y, CW, "Approach: two tracks, one evaluator")
y += picture(x, y, CW, "pipelines.png")
y += textbox(x, y, CW, [
    "• **Track A** (dataset only): surrogates + VAE design space, physics-in-the-loop search, "
    "retuned constrained optimizer, multi-fidelity finisher, never using a leaderboard design.",
    "• **Track B** (from 8,074 public feasible designs): blending vs. GMM, VAE, conditional VAE "
    "and diffusion generators, with a boosted-tree screen choosing what to simulate.",
    "• Every design is judged by the official high-fidelity simulation (VMEC++, 75 to 130 s per design).",
])
col1_end = y

# ------------------------------------------------------------------ column 2
x, y = cols[1], TOP
y += header(x, y, CW, "Track A: feasibility from zero")
rows = [("Optimize surrogate, check once", "fails: confidently wrong off-data"),
        ("Physics-in-the-loop, VAE steps", "0.203 → 0.096"),
        ("Paper's ALM-NGOpt (default)", "no progress"),
        ("ALM-NGOpt retuned to polish", "0.078 → 0.033"),
        ("Multi-fidelity finisher", "0.033 → 0.0087  ✓ feasible")]
tbl = slide.shapes.add_table(len(rows) + 1, 2, Inches(x), Inches(y), Inches(CW), Inches(0.62 * (len(rows) + 1))).table
tbl.columns[0].width, tbl.columns[1].width = Inches(CW * 0.55), Inches(CW * 0.45)
for i, row in enumerate([("Step", "Worst violation (≤ 0.01 passes)")] + rows):
    for j, val in enumerate(row):
        c = tbl.cell(i, j); c.text = ""
        add_runs(c.text_frame.paragraphs[0], val, 21, "ffffff" if i == 0 else INK, bold=(i == 0))
        c.fill.solid(); c.fill.fore_color.rgb = rgb(BLUE if i == 0 else ("ffffff" if i % 2 else PANEL))
y += 0.62 * (len(rows) + 1) + 0.35
y += textbox(x, y, CW, [
    "First feasible design after **about 27 CPU-hours** of simulation, against 1,400 to 2,300 per "
    "baseline run; at a matched budget the baseline reached only 0.72 from its usual start.",
])
y += 0.2
y += header(x, y, CW, "Track A: growing a front")
y += picture(x, y, CW, "track_a_progress.png",
             "Hypervolume after each test, and Track A's 1,018 feasible designs vs. Proxima's entry.")
y += textbox(x, y, CW, [
    "• **Small steps from feasible designs** did most of the work: raising L∇B step by step took "
    "hypervolume from 87.6 to 125.3.",
    "• **Compactness** needed steps of 0.125 and finer Fourier modes: A down to **9.23**.",
    "• **Conditional-VAE starting points** reached a target in **half the high-fidelity runs** "
    "(21 vs. 42); diffusion starts + finisher reached 3 new targets.",
    "• **Raw generated designs** landed 0.14 to 0.39 from feasible, and the surrogate ranked them no "
    "better than chance (ρ = −0.05).",
    "• 212 designs submitted to the leaderboard, re-scored at **160.12**.",
])
y += 0.2
y += header(x, y, CW, "Against the leaderboard")
y += picture(x, y, CW, "hv_final.png", maxw=10)
y += textbox(x, y, CW, [
    "Track A beats Proxima's own entry with no outside designs, but the leaders' front (285.3, "
    "higher resolution and 4 field periods) is far ahead.",
])
col2_end = y

# ------------------------------------------------------------------ column 3
x, y = cols[2], TOP
y += header(x, y, CW, "Track B: generators vs. blending")
y += textbox(x, y, CW, [
    "• **Random steps fail**, since none of 784 was both feasible and new: feasible designs lie on a thin surface.",
    "• **Blending two public designs** passes about 44% of the time and fills gaps in the front.",
    "• 10,054 simulations gave **3,864 new feasible designs**, raising the public 4×4 front from 205.5 to 208.9.",
])
y += picture(x, y, CW, "trackb_screen.png",
             "The ML screen finds the same number of new feasible designs in about half the "
             "simulations (3 runs each), and on clearly new designs 57% of its picks were feasible against 13%.", maxw=9.6)
y += picture(x, y, CW, "generators_poster.png",
             "The generators misled the screen: VAE, conditional VAE and diffusion designs were predicted "
             "to pass but rarely did; nearly all failures miss QI, because the models spread small "
             "errors over all 80 coefficients. The Gaussian mixture passed only with near-copies.", maxw=10.5)
y += header(x, y, CW, "Do the designs hold up?")
y += textbox(x, y, CW, [
    "We checked 81 Track A front designs beyond the benchmark, allowing zero violation.",
    "• **51** pass at 2% plasma pressure, at higher resolution and in a second code (DESC).",
    "• Simple filament coils (SIMSOPT) fit all 21 designs tried; error falls as L∇B rises.",
    "• Effective ripple (5 to 11%) and ballooning stability at 2% pressure are poor, so passing the benchmark does not guarantee good confinement.",
], size=23)
y += picture(x, y, CW, "coils_vs_ar.png", maxw=8.5)
y += header(x, y, CW, "Conclusions")
y += textbox(x, y, CW, [
    "• **ML helped decide what to simulate and where to start**, doubling the yield with the screen "
    "and halving the cost of reaching a target with conditional-VAE starts.",
    "• **ML did not produce finished designs**, because generators and surrogates miss the last 1% "
    "that QI needs, so the physics has to finish each design.",
    "• Next steps are QI-aware generators, gradient-based finishing (DESC) and a 4-field-period front.",
])
col3_end = y

# ------------------------------------------------------------------ footer
FY = 46.6
rect(0, FY, 36, 48 - FY, PANEL)
textbox(M, FY + 0.25, 36 - 2 * M, [
    "[1] Cadena et al. (Proxima Fusion), ConStellaration, NeurIPS 2025, arXiv:2506.19583.  "
    "[2] Kappel, Landreman & Malhotra, PPCF 66, 025018 (2024).  [3] Dudt & Kolemen, DESC, Phys. "
    "Plasmas 27, 102513 (2020).  [4] Landreman et al., SIMSOPT, JOSS 6, 3525 (2021).  "
    "AI use: Claude (Anthropic) helped write and run scripts and draft text and figures; all "
    "results were run on our hardware with the official evaluator.",
], size=17, color=MUTED)

prs.save(ROOT + "poster_draft.pptx")
print(f"column ends (in): {col1_end:.1f} {col2_end:.1f} {col3_end:.1f}  (footer at {FY})")
