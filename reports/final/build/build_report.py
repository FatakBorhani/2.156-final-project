"""Build the final-report draft (ASME IDETC-style: US Letter, two columns, Times 10 pt)."""
import re
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

ROOT = "/Users/leifakerley/Documents/Repo/2.156-final-project/reports/final/"
FIG = ROOT + "figures/"
FONT = "Times New Roman"

doc = Document()
st = doc.styles["Normal"]
st.font.name = FONT
st.font.size = Pt(10)
st.element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
pf = st.paragraph_format
pf.space_before, pf.space_after, pf.line_spacing = Pt(0), Pt(4), 1.0

sec = doc.sections[0]
sec.page_width, sec.page_height = Inches(8.5), Inches(11)
for side in ("left_margin", "right_margin", "top_margin"):
    setattr(sec, side, Inches(0.75))
sec.bottom_margin = Inches(0.9)


def columns(section, n):
    cols = section._sectPr.find(qn("w:cols"))
    if cols is None:
        cols = OxmlElement("w:cols")
        section._sectPr.append(cols)
    cols.set(qn("w:num"), str(n))
    cols.set(qn("w:space"), str(int(0.3 * 1440)))


def runs(p, text, size=None, color=None):
    """**bold**, *italic*, [[TODO]] (highlighted)."""
    for part in re.split(r"(\*\*.+?\*\*|\*.+?\*|\[\[.+?\]\])", text):
        if not part:
            continue
        if part.startswith("**"):
            r = p.add_run(part[2:-2]); r.bold = True
        elif part.startswith("[["):
            r = p.add_run(part[2:-2]); r.bold = True
            rPr = r._element.get_or_add_rPr(); h = OxmlElement("w:highlight"); h.set(qn("w:val"), "yellow"); rPr.append(h)
        elif part.startswith("*"):
            r = p.add_run(part[1:-1]); r.italic = True
        else:
            r = p.add_run(part)
        if size:
            r.font.size = Pt(size)
        if color:
            r.font.color.rgb = RGBColor.from_string(color)
    return p


def para(text, align=WD_ALIGN_PARAGRAPH.JUSTIFY, size=None, after=4, indent=True):
    p = doc.add_paragraph()
    p.alignment = align
    p.paragraph_format.space_after = Pt(after)
    if indent:
        p.paragraph_format.first_line_indent = Inches(0.2)
    return runs(p, text, size)


def h1(text):
    p = doc.add_paragraph()
    p.paragraph_format.space_before, p.paragraph_format.space_after = Pt(8), Pt(4)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text.upper()); r.bold = True


def h2(text):
    p = doc.add_paragraph()
    p.paragraph_format.space_before, p.paragraph_format.space_after = Pt(5), Pt(3)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text); r.bold = True; r.italic = True


def bullets(items):
    for t in items:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.left_indent = Inches(0.18)
        p.paragraph_format.first_line_indent = Inches(-0.12)
        p.paragraph_format.space_after = Pt(2)
        runs(p, "• " + t)


NFIG = [0]


def figure(path, width, caption):
    NFIG[0] += 1
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next = True
    p.paragraph_format.space_before, p.paragraph_format.space_after = Pt(4), Pt(2)
    p.add_run().add_picture(FIG + path, width=Inches(width))
    c = doc.add_paragraph(); c.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    c.paragraph_format.space_after = Pt(8)
    r = c.add_run(f"FIGURE {NFIG[0]}. "); r.bold = True; r.font.size = Pt(9)
    runs(c, caption, size=9)


def wide(path, caption, width=7.0):
    """Full-width figure between continuous section breaks."""
    s = doc.add_section(WD_SECTION.CONTINUOUS); columns(s, 1)
    figure(path, width, caption)
    s = doc.add_section(WD_SECTION.CONTINUOUS); columns(s, 2)


NTAB = [0]


def table(caption, rows, widths, size=8.5):
    NTAB[0] += 1
    c = doc.add_paragraph(); c.alignment = WD_ALIGN_PARAGRAPH.CENTER
    c.paragraph_format.keep_with_next = True
    c.paragraph_format.space_before = Pt(4)
    r = c.add_run(f"TABLE {NTAB[0]}. "); r.bold = True; r.font.size = Pt(9)
    runs(c, caption, size=9)
    t = doc.add_table(rows=len(rows), cols=len(rows[0]))
    t.style = "Table Grid"; t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, row in enumerate(rows):
        for j, val in enumerate(row):
            cell = t.cell(i, j); cell.width = Inches(widths[j])
            cp = cell.paragraphs[0]; cp.paragraph_format.space_after = Pt(0)
            cp.paragraph_format.keep_with_next = i < len(rows) - 1  # keep the table in one piece
            runs(cp, f"**{val}**" if i == 0 else val, size=size)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


# ---------------------------------------------------------------- title block (one column)
p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.paragraph_format.space_after = Pt(10)
r = p.add_run("LEARNED SEARCH FOR COMPACT, EASIER-TO-BUILD QUASI-ISODYNAMIC STELLARATORS"); r.bold = True; r.font.size = Pt(14)
p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.space_after = Pt(0)
r = p.add_run("Leif Akerley, Joel Pederson, Fatak Borhani"); r.bold = True
p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.space_after = Pt(0)
p.add_run("Massachusetts Institute of Technology, Cambridge, MA").italic = True
p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.space_after = Pt(12)
p.add_run("2.156 AI and Machine Learning for Engineering Design, Fall 2026. Team: Three Body Problem").italic = True

s = doc.add_section(WD_SECTION.CONTINUOUS); columns(s, 2)

# ---------------------------------------------------------------- abstract
p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.paragraph_format.space_after = Pt(4); p.add_run("ABSTRACT").bold = True
para("Stellarators confine a fusion plasma without driving a current through it, but because their "
     "confinement comes from a three-dimensional plasma shape, designing one is a slow optimization "
     "over many coupled shape parameters. We study Benchmark 3 of Proxima Fusion's ConStellaration "
     "benchmark, which asks for plasma boundaries that meet five physics requirements and scores "
     "feasible designs by the hypervolume they cover in the trade-off between compactness (aspect "
     "ratio) and coil simplicity (the normalized field-gradient scale length L∇B). We compare two "
     "ways of using machine learning. Track A starts from Proxima's dataset, which contains no "
     "feasible design, and combines neural-network surrogates, a variational autoencoder (VAE) design "
     "space, physics-in-the-loop search and two constrained finishers; it reached a first feasible "
     "design after about 27 CPU-hours and then grew a front of 1,018 feasible designs with a "
     "hypervolume of 160.1, above Proxima's own baseline entry (129.8), without using any leaderboard "
     "design. Track B starts from 8,074 public feasible designs and produced 3,864 new ones, mostly by "
     "blending pairs of public designs, with a gradient-boosted screen that roughly doubled the number "
     "found per simulation compared with random selection, whereas VAE and diffusion generators "
     "misled the screen and mostly failed the quasi-isodynamic requirement. In both tracks, ML paid off "
     "when it chose what to simulate and where to start rather than when it generated finished "
     "designs. Independent checks show that 51 of 81 front designs stay feasible, with zero violation, "
     "at 2% plasma pressure, at higher resolution and in a second equilibrium code.",
     indent=False)

# ---------------------------------------------------------------- 1 introduction
h1("1. Introduction")
para("A fusion power plant must hold a plasma far hotter than the Sun's core inside a doughnut-shaped "
     "magnetic field whose field lines twist around the doughnut. A tokamak gets that twist from a "
     "large current driven through the plasma, which lets its coils stay simple and planar (Fig. 1, "
     "left), although the current has to be sustained and can collapse suddenly in a disruption. A "
     "stellarator instead builds the twist into the field with fully three-dimensional coils (Fig. 1, "
     "right), so it needs no plasma current and can run steadily, at the price of a plasma shape and "
     "coil set that are hard to design and build. How simple those coils can be made is therefore "
     "central to whether stellarators become practical power plants.")
figure("tokamak_stellarator.png", 3.3, "Tokamak (left) and stellarator (right). The tokamak's coils "
       "are planar rings around a symmetric plasma, whereas the stellarator's coils are twisted so that "
       "the field itself twists the plasma.")
para("Because the twist comes from the shape of the plasma boundary, stellarator design is an "
     "optimization over tens to hundreds of shape coefficients in which every candidate needs a "
     "magnetohydrodynamic (MHD) equilibrium solve, classically with VMEC [2]. Each solve takes "
     "minutes, and many candidate shapes fail to solve at all. Coil complexity is too expensive to "
     "compute inside the loop, so designers estimate it from the plasma alone, and one such proxy is "
     "the magnetic-gradient scale length L∇B, the shortest distance over which the field strength "
     "changes relative to the plasma size. Kappel et al. [3] show that a larger L∇B lets the coils sit "
     "farther from the plasma, which in turn allows them to be simpler.")
para("Proxima Fusion's ConStellaration benchmark (NeurIPS 2025) [1] packages this problem for machine "
     "learning as a dataset of about 182,000 plasma boundaries with their computed physics, an open "
     "evaluator and three optimization benchmarks. We chose the hardest of these, Benchmark 3, in "
     "which a design must pass five requirements, including quasi-isodynamic (QI) confinement and a "
     "vacuum magnetic well for stability, before it is scored jointly on compactness (low aspect "
     "ratio) and coil simplicity (high L∇B) by the hypervolume it dominates. The paper's baseline, an "
     "augmented Lagrangian method wrapped around the gradient-free NGOpt optimizer from Nevergrad [4] "
     "(ALM-NGOpt), spends about 1,400 to 2,300 CPU-hours per run, and teams post their best designs to "
     "a public leaderboard.")
para("We ask how machine learning can make this search cheaper and better, and we approach the "
     "question from two starting points. Track A uses only Proxima's dataset, in which no design is "
     "feasible, together with our own simulations, and asks whether learned models can reach "
     "feasibility and then build a competitive front without seeing any other team's design. Track B "
     "starts from the feasible designs on the public leaderboard and asks how cheaply ML can produce "
     "new feasible designs near that front, comparing generative models, simple blending and an ML "
     "screen under equal simulation budgets. For both tracks we report what each method achieved in "
     "high-fidelity simulation and where ML helped or did not, and we close by checking whether the "
     "resulting designs hold up under physics that the benchmark does not test.")
para("Relative to the benchmark's published baseline, the work contributes three results. Track A "
     "reached a feasible design from a dataset in which no design is feasible, at about 27 CPU-hours "
     "of simulation against 1,400 to 2,300 for each run of ALM-NGOpt, and then built a front that "
     "exceeds Proxima's baseline entry (160.1 against 129.8) without using any design from another "
     "team. Matched-budget comparisons in both tracks then separate where machine learning lowers "
     "the cost of the search from where it does not.")

# ---------------------------------------------------------------- 2 problem and data
h1("2. Problem, Data and Evaluator")
para("Each plasma boundary is a Fourier series in the poloidal angle θ and the toroidal angle φ, "
     "R = Σ R_mn cos(mθ − n N_fp φ) and Z = Σ Z_mn sin(mθ − n N_fp φ), with stellarator symmetry, "
     "poloidal modes m ≤ 4 and toroidal modes |n| ≤ 4. With N_fp = 3 field periods and the major radius "
     "fixed, 80 coefficients remain free. We use the 68,191 valid three-field-period designs in the "
     "dataset, none of which passes all five requirements (Table 1). QI is the binding requirement, "
     "since no dataset design meets it, while the other four are met by 3% (vacuum well) to 53% "
     "(rotational transform) of designs but rarely together (Fig. 2). Any search that starts from this "
     "data therefore has to find a region of shape space that the data never visits.")
figure("dataset_outputs.png", 3.3, "The five requirements over the 68,191 three-field-period dataset "
       "designs (dashed lines mark the limits) and the two objectives. No dataset design passes QI.")
table("Benchmark 3 requirements. A design is feasible if every normalized violation is at most "
      "0.01 (1% of the limit).",
      [["Requirement", "Limit"],
       ["QI residual, log10", "≤ −3.5"],
       ["Edge rotational transform per field period", "≥ 0.25"],
       ["Edge mirror ratio", "≤ 0.25"],
       ["Flux compression in bad curvature", "≤ 0.9"],
       ["Vacuum magnetic well", "≥ 0"]],
      [2.3, 0.9])
para("The two objectives are the aspect ratio A, the major radius over the minor radius, where lower "
     "values mean a more compact plant, and L∇B, where higher values mean simpler coils. A set of "
     "feasible designs is scored by the hypervolume it dominates in the (A, L∇B) plane, measured from "
     "the reference point A = 20, L∇B = −1, so the score rises whenever the front moves toward more "
     "compact designs or simpler coils. The evaluator runs VMEC++, Proxima's reimplementation of VMEC, "
     "for the equilibrium and booz_xform for Boozer coordinates before computing the metrics "
     "(constellaration v0.2.6), and on our laptops it reproduces the dataset's stored scores exactly. "
     "The official high-fidelity setting takes about 75 to 130 s per design. A very-low-fidelity "
     "setting takes about 3 s and ranks designs well, but it is off by about 0.02 near the limits, "
     "which is twice the feasibility tolerance. Every simulation in both tracks passed through one "
     "logging evaluator, so the counts reported below are exact.")
para("The public leaderboard gives the comparison points. Of about 20,000 designs that other teams "
     "submitted for Benchmark 3, 8,267 are feasible in our design space (8,074 distinct shapes), with "
     "a pooled hypervolume of 205.5. Proxima's own ALM-NGOpt entry of three feasible designs scores "
     "129.8, and the full leaderboard front, which also contains higher-resolution and "
     "four-field-period designs, scores 285.3. Track A never uses these designs and only compares "
     "against them, whereas Track B starts from them.")

# ---------------------------------------------------------------- 3 methods
h1("3. Methods")
para("Figure 3 summarizes the two pipelines. Both are judged by the same measure, feasible designs "
     "and hypervolume gained per high-fidelity simulation on the same evaluator, which lets us compare "
     "methods within each track even though the tracks start from different data.")
wide("pipelines.png", "The two pipelines. Track A starts from Proxima's dataset, which has no "
     "feasible designs, and moves from learned models to a physics-in-the-loop search and two "
     "constrained finishers. Track B starts from the public feasible designs, proposes new ones and "
     "screens them with ML before simulating.", width=6.2)

h2("3.1 Track A: from the dataset to feasibility, then a front")
para("Track A began with two learned models. An ensemble of fully connected neural networks, trained "
     "on the dataset, predicts each requirement and objective from the 80 coefficients in milliseconds "
     "with held-out R² of 0.92 to 0.99, whereas gradient-boosted trees fitted most metrics but missed "
     "QI. A variational autoencoder [5] compresses each boundary into a 16-dimensional latent vector "
     "and back. About 80% of the shapes it generates can be solved by VMEC++, against 26 to 52% for "
     "PCA of the same size, so its latent space keeps search steps on solvable shapes. Because the VAE "
     "blurs QI by 0.2 to 0.35 in log10, final refinement always happened in the full coefficients.")
para("The search used these models with the physics in the loop. In each round the surrogates "
     "proposed small trust-region steps in the VAE space from the current best designs, "
     "very-low-fidelity VMEC++ checked them, and the surrogates were fine-tuned on the results, while "
     "a random-step arm with the same simulation budget ran alongside as a control without ML. Near "
     "the limits we switched to the paper's ALM-NGOpt, retuned to polish rather than explore: "
     "requirements were scaled as the benchmark scores them, the search box shrank when progress "
     "stalled, and L∇B only broke ties. A multi-fidelity finisher then ran the cheap search corrected "
     "by the measured gap between high and very-low fidelity at the current design, and it confirmed "
     "the three best candidates at high fidelity in each round.")
para("Once a feasible design existed, we grew a front by continuation, moving a feasible design one "
     "small step toward a new target (a lower aspect-ratio limit or a higher L∇B requirement) and "
     "finishing it again. Two generative models supplied alternative starting points, a conditional "
     "VAE asked for a target (A, L∇B) and diffusion models [6], both trained on the dataset and our "
     "own simulations. Later tests freed Fourier modes up to 5×5 and added two geometric moves, "
     "stretching a feasible design by shrinking its cross-section about a fixed axis and fattening "
     "it, each followed by finishing.")
para("To measure what the conditional VAE contributes at equal cost, we repeated the comparison of "
     "Tests 11 and 12 with three seeds per arm at A ≤ 11.5 and A ≤ 11.0 (Test 23). Both arms used "
     "only information available before Test 11 and the same finisher with about 60 high-fidelity "
     "simulations each, and the ML arm paid for its screen of 320 generated designs and four "
     "high-fidelity checks out of that budget.")

h2("3.2 Track B: new feasible designs near the public front")
para("Track B started from the 8,074 distinct public feasible designs, credited to their submitters "
     "and grouped into families of near-duplicates, which were weighted equally because one team "
     "supplied 95% of the designs. Our scorer reproduces the leaderboard, since Proxima's entry "
     "re-scores to 129.8 and 237 re-scored public designs show no change in pass or fail. A design "
     "counts as Track B's own only if its surface is at least 0.003 major radii (RMS) from every "
     "public design, about 3% of the plasma's thickness, whereas public designs sit a median 0.0005 "
     "from their nearest neighbor. We also report a stricter threshold of 0.01 as a check.")
para("New candidates came from three kinds of proposer. Random steps added noise to front designs as "
     "the control without ML, and blending mixed two front designs from different families in "
     "proportions of 30 to 70%, crediting both parents. The generative models, all trained on the "
     "public designs, were a Gaussian mixture in PCA space, a VAE, a conditional VAE and diffusion "
     "models sampled from noise, as edits of front designs (SDEdit) and conditioned on a target, "
     "with 39 models in 145 settings tuned offline. An ML screen of gradient-boosted trees [7] "
     "predicted crashes, feasibility, the worst violation and L∇B from the 80 coefficients, while the "
     "aspect ratio was computed exactly. In each round the screen ranked candidates by their chance of "
     "feasibility, weighted toward predicted hypervolume gain, picked 60 well-spaced designs for "
     "high-fidelity simulation and was retrained on the results. Each run had 5 rounds of 60 "
     "simulations, each arm had 3 runs with different seeds from the same starting set, and runs never "
     "shared simulations.")

# ---------------------------------------------------------------- 4 results
h1("4. Results and Discussion")
para("Table 2 states the targets against which we judge the project.", indent=False)
table("Project targets and results.",
      [["Target", "Result"],
       ["Track A: a feasible design from the dataset alone", "Met (0.0087, about 27 CPU-h)"],
       ["Track A: beat Proxima's baseline entry (129.8)", "Met (160.1)"],
       ["Track A: ML lowers cost at a matched budget", "[[TODO: Test 23]]"],
       ["Track B: new feasible designs", "Met (3,864)"],
       ["Track B: the screen beats random selection", "Met (57% against 13% feasible)"],
       ["Track B: raise the public 4×4 front", "Met, small (205.5 → 208.9)"],
       ["Reach the full leaderboard (285.3)", "Not met"]],
      [2.2, 1.2])
h2("4.1 Track A: reaching feasibility from data with no feasible design")
para("Table 3 traces the path to the first feasible design. The first idea, optimizing the surrogate "
     "and checking the result once, failed because the optimizer drove designs out of the data, where "
     "the surrogate was confidently wrong (it predicted a mirror ratio of 0.05 for designs whose true "
     "value was 1.4 to 2.4) and disagreement within the ensemble did not flag the error. Keeping the "
     "physics in the loop fixed this. In 1,600 cheap simulations per method the loop halved the best "
     "worst violation in the dataset, from 0.203 to 0.096, with VAE steps doing best. Surrogate-guided "
     "PCA steps, however, did no better than random steps, which was an early sign that each ML "
     "component had to be tested against a simple control rather than assumed to help.")
table("Track A's path to the first feasible design (worst normalized violation; feasible ≤ 0.01).",
      [["Test", "Method", "Worst violation"],
       ["2", "Optimize surrogate, check once", "no feasible; off-data"],
       ["5", "Physics-in-the-loop, VAE steps", "0.203 → 0.096"],
       ["6", "Longer local push", "0.096 → 0.078"],
       ["7", "ALM-NGOpt, default settings", "no progress"],
       ["8", "ALM-NGOpt retuned to polish", "0.078 → 0.033"],
       ["9", "Multi-fidelity finisher", "0.033 → 0.0087"]],
      [0.4, 1.9, 1.1])
para("Local search then stalled at 0.078, and the paper's ALM-NGOpt with default settings made no "
     "further progress. At a matched budget of about 5,000 cheap runs it reached only 0.72 from its "
     "usual starting point and 0.126 from the dataset's best design, while the same optimizer retuned "
     "to polish reached 0.033 from ours. The multi-fidelity finisher crossed the line at 0.0087 "
     "(A 12.05, L∇B 8.59), as confirmed by a fresh official evaluation, after about 27 CPU-hours of "
     "simulation in total against 1,400 to 2,300 CPU-hours for each baseline run. Only one of three "
     "starts got there, so this first step remains fragile even though everything after it built on "
     "a design that the method could reach repeatedly once it existed.")

h2("4.2 Track A: building a competitive front")
para("Spreading out from that first design gave 50 feasible designs but no trade-off, since all of "
     "them sat at A 12.0 to 12.3 with a hypervolume of 76.5. Figure 4 shows how the following twelve "
     "tests grew the front to 1,018 feasible designs and a hypervolume of 160.1, spanning A 9.23 "
     "(L∇B 6.82) to A 19.9 (L∇B 19.8). Small steps from feasible designs did most of this work. "
     "Treating L∇B as a requirement and raising it one step at a time added 195 feasible designs from "
     "A 12.2 to 16.7 and took the hypervolume from 87.6 to 125.3 (Test 13). Compactness was harder, "
     "because steps of 0.25 in aspect ratio failed seven times in a row below 11.3, and progress "
     "resumed only with steps of 0.125 and modes up to 5×5, which reached A 9.53, and then with the "
     "finest modes freed, which reached 9.23 (Tests 14, 18 and 20). At the compact end QI, the mirror "
     "ratio and the vacuum well bind, while the rotational transform and flux compression keep room "
     "to spare.")
wide("track_a_progress.png", "Track A's front. (a) Hypervolume after each test, with Proxima's "
     "ALM-NGOpt entry as a dotted line. (b) All Track A feasible designs (three field periods) and their "
     "front, with the three designs of Proxima's entry. No leaderboard design was used.", width=6.6)
para("The generative models helped as sources of starting points but not as sources of finished "
     "designs. Conditional-VAE starting designs reached a new compactness target in half the "
     "high-fidelity runs of the plain continuation (21 against 42) and with a higher L∇B (9.3 against "
     "8.6) (Test 12), and diffusion starting designs, once finished by the optimizer, reached three new "
     "targets and added 7.8 to the hypervolume (Test 15). Raw diffusion and VAE designs, by contrast, "
     "landed a median 0.14 to 0.39 from feasible, nearly all of them missing QI. A second diffusion "
     "round trained on our own designs added nothing, and the surrogate's ranking of those designs had "
     "a rank correlation of −0.05 with the true worst violation (Test 17), because near the limits the "
     "differences that matter are about the size of its error, roughly 0.003 per requirement.")
para("The last gains came from a cheap geometric move whose value is partly an artifact of the "
     "metric. All 242 stretched copies of front designs were feasible without further optimization, "
     "and with fattening and a second pass the front rose from 147.2 to 160.1 (Tests 21 and 22). "
     "Because L∇B is normalized by the minor radius, stretching raises A and L∇B together, so this gain "
     "says as much about how the benchmark measures coil simplicity as about the shapes themselves. An "
     "attempt to start a second family with four field periods brought the closest dataset designs "
     "from 0.32 to 0.027 from feasible, still improving when it stopped, without producing a feasible "
     "design (Test 19). We submitted the 212 front designs with worst violation at most 0.009 to the "
     "Benchmark 3 leaderboard, and when re-scored locally in the way the leaderboard scores them, all "
     "212 are feasible with a score of 160.12.")
para("For a plant designer the useful question is where on the front to sit. Because L∇B is "
     "normalized by the minor radius, the absolute scale length is (L∇B/A)·R, so at a fixed major "
     "radius R, which sets much of a plant's cost, L∇B/A is roughly proportional to the room "
     "available for the coils. Along our front this ratio rises steeply from 0.74 at A 9.2 to 0.90 at "
     "A 11 and 0.94 at A 12, then flattens, reaching only 0.99 at A 19.9 (Fig. 5). A design more "
     "compact than about A 11 gives up coil room quickly, while one less compact than about A 12 "
     "gains little, which places the knee near A 11 to 12. The location is uncertain by about half a "
     "unit, because the front below A 11 was built in discrete steps. Stretching leaves the ratio "
     "almost unchanged, which fits the earlier point that it improves the benchmark's measure more "
     "than the coils. The leading designs reach, for example, L∇B 18.0 at A 12.8, a ratio of 1.41 "
     "against our 0.95 at the same aspect ratio, which is about 50% more coil room at the same plant "
     "size and the more meaningful sense in which their front is better.")
figure("knee.png", 3.2, "Coil room per unit major radius, L∇B/A, along Track A's front. The shaded "
       "band marks the knee, where further compactness starts to cost coil room quickly.")

h2("4.3 Track B: generators, blending and the ML screen")
para("Track B ran 10,054 high-fidelity simulations, about 244 CPU-hours, and found 3,864 novel "
     "feasible designs. Random steps failed because feasible designs lie on a thin surface in shape "
     "space: steps of 0.05 stayed feasible 7% of the time, steps of 0.2 or more never did, and none of "
     "784 random-step designs was both feasible and novel. Blending worked far better. About 44% of "
     "blends were feasible without any screening, and they filled gaps in the front, the best reaching "
     "A 14.93 with L∇B 18.27 where no public design that compact had exceeded 17.8.")
figure("trackb_screen.png", 3.3, "Novel feasible designs against simulations for blends picked by "
       "the ML screen (orange) or at random (grey), with 3 runs each; the line is the mean and the band "
       "the range.")
para("The ML screen roughly doubled the yield of feasible designs per simulation. Over 300 simulations "
     "from the same blends, screened picks found 176 novel feasible designs and random picks 117 (mean "
     "of 3 runs, with ranges that do not overlap; Fig. 6), and on clearly new designs, at least 0.01 "
     "from any public design, the screen found 514 feasible designs in 900 simulations against 115 for "
     "random picks (57% against 13%). The choice of screening model barely mattered, since six models "
     "ranked held-out blends with an AUC of about 0.93. Both arms nonetheless gained the same "
     "hypervolume (+0.53), because the blends that improve the front run out after a few rounds, so "
     "the screen saved simulations without extending the front.")
para("The generators misled the screen. Offline, the screen predicted that 30 to 97% of the neural "
     "generators' designs would be feasible, while in simulation 0 to 15% were (Fig. 7). Two-thirds of "
     "the failures missed mainly on QI, by a median of 10%, because the generators spread small errors "
     "across all 80 coefficients and QI depends on coordinated structure that those errors break. "
     "Lower sampling noise and smaller diffusion edits did not help, and snapping generated designs "
     "back onto the feasible surface lifted them to 67 to 77% feasible, which is still below the 90% "
     "that random local blends reach. The Gaussian mixture passed 47% of the time, but only by "
     "producing near-copies. Adding generated designs to the screen's training data helped on "
     "near-copies of them (AUC 0.87) while leaving the screen near chance (AUC 0.55) on genuinely new "
     "generated designs.")
wide("generators.png", "Generator architectures in Track B and how each performed, showing the "
     "screen's offline prediction, the real feasible rate (40 to 60 unscreened simulations per model) "
     "and the hypervolume gained in the screened loop (300 simulations). The dashed line marks "
     "blending.", width=6.9)
para("Within our design space, Track B raises the pooled public hypervolume from 205.5 to 208.9, or "
     "to 207.45 when only designs at least 0.01 from any public one are counted. At full resolution, "
     "blends of front designs land 0.4 to 1.5 in L∇B below the leaderboard front. Refining eight "
     "leaderboard designs with ALM-NGOpt over 7,036 simulations raised the full front only from 285.271 "
     "to 285.284, with every improved design within 0.0026 of its start, which shows that the leaders' "
     "front is locally tight and leaves those designs credited to their authors. Applied to Track A's "
     "designs without any public data, Track B's blending added 2.1 to 2.4 to the hypervolume per run "
     "and beat Track A's best L∇B at almost every aspect ratio from 10.5 to 15.6.")

h2("4.4 Comparison with the leaderboard")
figure("hv_final.png", 3.3, "Hypervolume of each design set. Track A uses only Proxima's dataset "
       "and our simulations, and Track B adds its novel designs to the public ones (three field "
       "periods, 4×4 modes). The dotted line marks Proxima's baseline entry.")
para("Figure 8 places the results side by side. Track A, starting from no feasible design, exceeds "
     "Proxima's own baseline entry by about 30 in hypervolume on a laptop budget, but it stays well "
     "below the pooled public designs (205.5) and the full leaderboard (285.3). Track B shows that ML "
     "can add new feasible designs near a known front cheaply, although not that it can produce a "
     "better front. Raising Track A's whole front by 1 in L∇B would add about 10 to the hypervolume, "
     "while each 0.1 gained in aspect ratio at the compact end adds about 0.8, so most of the "
     "remaining gap lies at middle aspect ratios, where the leaders' designs reach much higher L∇B.")

h2("4.5 Where machine learning helped, and where it did not")
para("The two tracks reach the same conclusion from opposite starting points. ML helped when it "
     "decided what to simulate or where to start, since the screen doubled the yield of feasible "
     "designs per simulation (and quadrupled it on clearly new designs), conditional-VAE starting "
     "points halved the high-fidelity cost of reaching a target, and the VAE latent space kept search "
     "steps on solvable shapes. It did not help when it had to produce the final design, because "
     "surrogate optimization exploited errors outside the data, raw generator outputs missed QI, and "
     "surrogate rankings were no better than chance at the precision that feasibility requires.")
para("The common reason is that feasible designs occupy a thin surface in an 80-dimensional space and "
     "that QI depends on fine, coordinated structure across many coefficients. Models trained on "
     "general data capture the coarse shape of this surface but not the last 1% of it, which only the "
     "real physics resolves. The methods that worked in both tracks therefore paired a cheap learned "
     "proposal with a physics-based finisher and judged every design by the official simulation, and "
     "we expect the same division of labor to hold for other design problems with narrow feasible "
     "regions and expensive simulators.")

para("Part of the gap between proposing and finishing is a property of the data. No design among "
     "the dataset's 182,000 is feasible, and the closest misses by 0.20, so every model trained on it "
     "extrapolates into the region that matters. Adding our own 34,000 near-feasible simulations moved "
     "the conditional VAE's starting points closer, but a diffusion model trained on our designs still "
     "ranked them no better than chance (Test 17), because near the limits the differences that "
     "decide feasibility are about 0.003 per requirement, smaller than the error of any model we "
     "trained. Better coverage would therefore help with proposing, but finishing would still need "
     "the simulator. [[TODO: Test 23 result, the matched-budget comparison of cVAE starts against plain "
     "continuation.]]")

h2("4.6 Do the designs hold up beyond the benchmark?")
para("Benchmark feasibility rests on a set of proxies, so after discussing the designs with a "
     "stellarator physicist we checked how the 81 designs on Track A's front that pass with zero "
     "violation hold up, applying a rule stricter than the benchmark's under which every requirement "
     "must hold with no violation at all. When VMEC++ re-solved them at volume-averaged plasma pressure "
     "β from 0 to 5% (pressure proportional to 1 − s, with no current), 58 of 81 still met every "
     "requirement at β = 2%, and none below A 12.9 did, because finite pressure degrades the QI "
     "residual. At higher resolution (199 surfaces, 14×14 modes) 63 of 72 passed, and the nine "
     "failures, all at A ≤ 15.3, mostly missed the mirror limit by 0.0001 to 0.0017, which is the size "
     "of the resolution change itself. An independent DESC equilibrium [8] passed 63 of 68, and in "
     "total 51 designs, from A 12.9 to 19.9, passed all three checks. [[TODO: keep or cut this "
     "subsection.]]")
figure("coils_vs_ar.png", 3.2, "Best SIMSOPT coil set for 21 Track A designs: normal-field error "
       "⟨|B·n|⟩/⟨|B|⟩ against aspect ratio, colored by L∇B, with the number of coils per half period.")
para("We also designed filament coils with SIMSOPT [9] for 21 front designs. They reproduce the "
     "target field with normal-field errors of 0.8 to 2.7×10⁻³, all below 3×10⁻³, and the error falls "
     "as the aspect ratio and L∇B rise (Fig. 9), while field-line tracing in the coils' field showed "
     "nested surfaces filling the target plasma for the five designs checked. Along our front, then, "
     "L∇B tracked how well simple coils reproduce the field, which supports it as a coil proxy, "
     "although A and L∇B rise together on this front and cannot be separated. The same checks also "
     "show the benchmark's limits, since at β = 2% the effective ripple [10] at ρ = 0.75 is 5 to 11%, "
     "against about 1% generally considered acceptable, and every design is ballooning-unstable in "
     "its outer region, with both measures worse at higher aspect ratio. Passing the five benchmark "
     "requirements thus does not guarantee good confinement or stability at reactor pressure.")

h2("4.7 Limitations")
para("All of our designs belong to one family with three field periods and modest resolution, whereas "
     "the leaderboard front relies on four field periods and higher resolution. The tracks used "
     "different budgets and starting data, so we compare methods per simulation within each track "
     "rather than the tracks head to head. Track B's novelty threshold is a choice, which is why we "
     "also report the stricter 0.01; about 2.4% of its designs fall within 0.003 of a public design "
     "stored at higher resolution. The benchmark's metrics are themselves proxies, and Section 4.6 "
     "tests only a few of them, leaving out, for example, energetic-particle confinement and "
     "turbulence.")

# ---------------------------------------------------------------- 5 conclusion
h1("5. Conclusion")
para("Starting from a dataset with no feasible design, a pipeline of learned surrogates, a VAE design "
     "space, physics-in-the-loop search and constrained multi-fidelity finishing reached Benchmark 3 "
     "feasibility in about 27 CPU-hours and built a front of 1,018 feasible designs that exceeds the "
     "benchmark's own baseline entry (160.1 against 129.8). Starting from the public front, an ML "
     "screen doubled the number of new feasible designs found per simulation, while VAE and diffusion "
     "generators failed on the precision that QI requires. The two tracks therefore point to the same "
     "role for ML in this problem, which is to choose what to simulate and where to start while the "
     "official physics decides the final step. The results suggest four directions for further work: "
     "generators that respect QI structure, for example by training only near feasible designs or "
     "following each sample with a few optimizer steps on QI; gradient-based finishing with a "
     "differentiable equilibrium code; a front with four field periods; and objectives that include "
     "ripple, ballooning stability and coil complexity directly.")

# ---------------------------------------------------------------- 6 team / ai / refs
h1("6. Team Contributions")
para("The work was divided by track. Track A, the evaluator setup and timing, the leaderboard "
     "submission and the physics checks of the designs were carried out by one team member, and Track "
     "B, including the public-design pipeline, novelty rule, proposers, generators, screens and the "
     "refinement of leaderboard designs, by another. The report and poster draw on both tracks' "
     "results.", indent=False)
h1("AI Use")
para("Claude (Anthropic) was used to write and run the test scripts for both tracks, analyze "
     "results, and draft and edit the report text and figures, at the team's direction. All results "
     "were run on our own hardware and checked against the official evaluator.", indent=False)

h1("References")
refs = [
    "Cadena, S. A., et al. (Proxima Fusion), 2025, \"ConStellaration: A dataset of QI-like stellarator "
    "plasma boundaries and optimization benchmarks,\" NeurIPS 2025 Datasets and Benchmarks; arXiv:2506.19583.",
    "Hirshman, S. P., and Whitson, J. C., 1983, \"Steepest-descent moment method for three-dimensional "
    "magnetohydrodynamic equilibria,\" Phys. Fluids, 26(12), pp. 3553–3568.",
    "Kappel, J., Landreman, M., and Malhotra, D., 2024, \"The magnetic gradient scale length explains why "
    "certain plasmas require close external magnetic coils,\" Plasma Phys. Control. Fusion, 66, 025018.",
    "Rapin, J., and Teytaud, O., 2018, \"Nevergrad: A gradient-free optimization platform,\" "
    "https://github.com/facebookresearch/nevergrad.",
    "Kingma, D. P., and Welling, M., 2014, \"Auto-encoding variational Bayes,\" ICLR 2014; arXiv:1312.6114.",
    "Ho, J., Jain, A., and Abbeel, P., 2020, \"Denoising diffusion probabilistic models,\" NeurIPS 2020.",
    "Friedman, J. H., 2001, \"Greedy function approximation: A gradient boosting machine,\" Ann. Stat., "
    "29(5), pp. 1189–1232.",
    "Dudt, D. W., and Kolemen, E., 2020, \"DESC: A stellarator equilibrium solver,\" Phys. Plasmas, 27, 102513.",
    "Landreman, M., et al., 2021, \"SIMSOPT: A flexible framework for stellarator optimization,\" "
    "J. Open Source Softw., 6(65), 3525.",
    "Nemov, V. V., Kasilov, S. V., Kernbichler, W., and Heyn, M. F., 1999, \"Evaluation of 1/ν neoclassical "
    "transport in stellarators,\" Phys. Plasmas, 6, pp. 4622–4632.",
]
for i, t in enumerate(refs, 1):
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.left_indent = Inches(0.25); p.paragraph_format.first_line_indent = Inches(-0.25)
    p.paragraph_format.space_after = Pt(2)
    runs(p, f"[{i}] {t}", size=8.5)

doc.save(ROOT + "final_report_draft.docx")
print("saved", NFIG[0], "figures", NTAB[0], "tables")
