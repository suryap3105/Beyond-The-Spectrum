"""Render Surya's one-page G7 decision memo from earlier R1 simulation summaries only."""
import csv
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import NormalDist

PLAN = Path("preregistration/2026-12-20_Step4_memo.json")
assert hashlib.sha256(PLAN.read_bytes()).hexdigest() == "f2212ddfb1a64f2c2d6c5d2223926dc8e27dcb01cf5e88d41f230f804fa2f49e"
spec = json.loads(PLAN.read_text(encoding="utf-8"))


def archived(name):
    p = Path("R1/evidence/power") / name
    assert hashlib.sha256(p.read_bytes()).hexdigest() == spec["simulation_sha256"][name], name
    with p.open(encoding="utf-8") as f:
        return [r for r in csv.DictReader(f) if r["design"] == spec["design"]]


outer = archived("outer.csv")
steps = archived("power_steps.csv")
baseline = next(float(r["unshifted_gain"]) for r in archived("power.csv")
                if r["method"] == "score_displacement")
n = len(outer)
assert n == 1000 and {int(r["outer"]) for r in outer} == set(range(n))
assert all((r["N"], r["Ibc"], r["valid"]) == ("956", "37", "2000") for r in outer)


def hits(gain, method):
    if method == "fixed_shape":
        return sum(float(r["original_lower"]) + gain - baseline > 0 for r in outer)
    assert method == "score_displacement"
    return sum(float(r["first_gain"]) <= gain for r in outer if r["first_gain"])


def wilson(k):
    z = NormalDist().inv_cdf(.975)
    p = k / n
    mid = (p + z*z/(2*n))/(1+z*z/n)
    d = z*math.sqrt(p*(1-p)/n + z*z/(4*n*n))/(1+z*z/n)
    return f"{100*p:.1f}% [{100*(mid-d):.1f}, {100*(mid+d):.1f}]"


for r in archived("references.csv"):
    assert hits(float(r["actual"]), r["method"]) == int(r["successes"]), r

power = []
for g in spec["scenarios"]:
    left = max((r for r in steps if float(r["gain"]) <= g), key=lambda r: float(r["gain"]))
    right = min((r for r in steps if float(r["gain"]) > g), key=lambda r: float(r["gain"]))
    a = hits(g, "score_displacement")
    b = hits(float(right["gain"]), "score_displacement")
    c = hits(g, "fixed_shape")
    assert a == int(left["detected"]) and b == int(right["detected"])
    power.append([g, wilson(a), wilson(b), wilson(c)])
    print(g, left["gain"], a, right["gain"], b, c, power[-1])

from reportlab.lib.pagesizes import A4
from reportlab.lib.colors import HexColor
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph

for family, file in [("Body", "calibri"), ("Strong", "calibrib"),
                     ("Serif", "georgiab"), ("Code", "consola")]:
    pdfmetrics.registerFont(TTFont(family, "C:/Windows/Fonts/" + file + ".ttf"))
pdfmetrics.registerFontFamily("Body", normal="Body", bold="Strong")
path = Path("output/pdf/OANet_08_G7_memo.pdf")
path.parent.mkdir(exist_ok=True, parents=True)
w, h = A4
# Use the memo plan's Git timestamp for reproducible PDF metadata.
os.environ["SOURCE_DATE_EPOCH"] = "1797802257"
c = canvas.Canvas(str(path), pagesize=A4, invariant=True, pageCompression=1)
c.setTitle("OANet 0.8 | G7 decision memo")
c.setCreator("OANet 0.8")
c.setAuthor("Surya")
c.setSubject("Step 4 only. Proposed options for a single retrospective evaluation.")
ink, teal, deep, muted = "#142D42", "#006C64", "#00564F", "#425B69"
pale, line, rust = "#E8F4F1", "#B9CDCF", "#924321"
L = 32
W = w - 2*L
R = w - L


def rect(x, y, width, height, color):
    c.setFillColor(HexColor(color))
    c.rect(x, h-y-height, width, height, fill=1, stroke=0)


def label(x, y, s, font="Strong", pt=10, color=ink, right=False):
    c.setFillColor(HexColor(color))
    c.setFont(font, pt)
    (c.drawRightString if right else c.drawString)(x, h-y, s)


def para(x, y, width, txt, pt=10.6, leading=12.55, color=ink):
    style = ParagraphStyle("p", fontName="Body", fontSize=pt, leading=leading,
                           textColor=HexColor(color), splitLongWords=False)
    p = Paragraph(txt, style)
    _, height = p.wrap(width, 1500)
    p.drawOn(c, x, h-y-height)
    return y+height


def heading(y, text, color=deep):
    label(L, y+12, text, "Serif", 12.3, color)
    return y+18


rect(L, 22, 25, 3, teal)
label(L+33, 27, "OANet 0.8    /    G7 DECISION MEMO", pt=10, color=teal)
label(R, 27, "SURYA     /     20 DEC 2026     /     STEP 4", pt=9.3, color=muted, right=True)
label(L, 59, "Keep G7 sealed", "Serif", 25.5)
label(R, 56, "RECOMMENDATION    /    C", pt=10.3, color=teal, right=True)
y = para(L, 68, W, "<b>At +0.05, I expect an inconclusive result.</b> At +0.0783, detection is more likely, "
         "but only two of five training seeds passed both development checks. Preserve the single test for a clear comparison. Label review is pending, and the sample cannot test every reliability prediction.", 11.4, 13.6)

y = heading(y+7, "How often would the test detect better ranking?")
y = para(L, y, W, "R1 simulated 1,000 cohorts of 956 objects with 37 Ibc each and 2,000 paired draws per cohort. "
         "Detection requires the lower 95% bound on the gain in average precision (AP) to exceed zero.", 10.4, 12.25)
y += 5
rect(L, y, W, 18, ink)
xs = [L+9, L+155, L+282, L+411]
for x, name in zip(xs, ["Assumed AP gain", "Score shift, lower step", "Upper step", "Fixed shape"]):
    label(x, y+12.5, name, pt=9.8, color="#FFFFFF")
y += 18
for i, row in enumerate(power):
    rect(L, y, W, 19, pale if i else "#F0F4F6")
    for j, txt in enumerate([f"+{row[0]:.4f}  " + ["observed", "adjusted"][i], *row[1:]]):
        label(xs[j], y+13, txt, "Strong" if (i or j==0) else "Body", 10.2,
              deep if i else ink)
    y += 19
y = para(L, y+4, W, "Brackets give 95% Monte Carlo limits in percent. The score simulation jumps across each target (+0.0770 to +0.0789 and "
         "+0.0462 to +0.0570). Fixed shape holds uncertainty constant at the requested gain. The simulation counts positive results only. "
         "It cannot distinguish a loss from an inconclusive result among the rest.", 9.55, 11.1, muted)
y = para(L, y+3, W, "<b>These are scenarios.</b> R1 simulated pooled AP for augmented versus plain Villar. B’s +0.0783 "
         "was registry-stratified versus the augmented original (397 objects, 51 Ibc, Holm 95% interval −0.0076 to +0.1690). "
         "Estimated selection bias was +0.0284 (central simulation range −0.0036 to +0.0938), giving the illustrative +0.05 scenario. B’s actual G7 power is unknown.", 10.25, 12.1)

y += 9
rect(L, y, W, .8, line)
top = y+9
cw = (W-24)/2
xx = L+cw+24
label(L, top+11, "A   /   Test the classifier", "Serif", 12.1, deep)
label(xx, top+11, "B   /   Test reliability", "Serif", 12.1, deep)
y1 = para(L, top+18, cw, "<b>Which model ranks Ibc higher?</b> G7 specifies pooled raw AP for the selected model minus "
          "unaugmented Villar. Testing B against the augmented original as primary needs an amendment. "
          "Lock one comparison before access.")
y1 = para(L, y1+5, cw, "<b>One run each.</b> Evaluate B, the original, plain Villar and frozen historical H/B "
          "(on common support). Use 2,000 paired parent draws. Review at most ten per season without splitting ties. "
          "No reruns, threshold changes or subgroup overrides.")
y1 = para(L, y1+5, cw, "<b>Paper claims.</b> A 95% interval entirely above or below zero supports better or worse ranking here. "
          "Touching or crossing zero, undefined AP or fewer than 1,000 valid draws is inconclusive.")
y1 = para(L, y1+5, cw, "<b>Failed-fit calibration is unreliable.</b> In 193 objects (26 Ibc), ten-bin error was 5.06 points [2.46, 10.19]. "
          "Only six had forecasts of 30% or more.", 10.1, 11.9, muted)
y2 = para(xx, top+18, cw, "<b>Proposed preregistration.</b> Predict failed-fit ten-bin calibration error above 5 percentage points, "
          "brightness leading the five additions in mean absolute model contribution, higher Ibc recall with registry exposure "
          "and fewer r observations per object in 2025 than 2024.")
y2 = para(xx, y2+5, cw, "<b>Does matching shrink the gain?</b> The earlier model suggested this. B’s matched pooled gain "
          "was +0.0969 [0.0144, 0.1890] versus +0.0484 [0.0128, 0.0820] in full development (4,285 objects, 206 Ibc). "
          "G7 lacks a full comparison cohort and registry-exposed controls.")
y2 = para(xx, y2+5, cw, "<b>Paper claims.</b> For each prediction, a Holm-adjusted 95% interval wholly on the predicted side supports that pattern. "
          "The opposite side contradicts it. Crossing or touching the boundary or lacking data leaves it unresolved. No causal claim.")
y = max(y1, y2)
rect(L+cw+12, top, .6, y-top, line)
print("Columns", top, y1, y2)
y += 9
rect(L, y, W, .8, line)
y = heading(y+7, "Possible confound   /   Brightness may reflect who received follow-up", rust)
y = para(L, y, W, "Removing brightest magnitude cost 0.0502 AP [0.0058, 0.1061] in the 397 matched objects. "
         "From original to B, Ic hits rose 3→8 of 19 while Ib fell 7→4 of 20. More r observations tracked registry exposure "
         "(ρ +0.253 [0.160, 0.345]) and spectrum links (+0.189 [0.089, 0.281]). Counts fell in later seasons "
         "(−0.227 [−0.325, −0.135]). All 397 classification dates are missing. Observing choices could explain part of the signal.")
y = heading(y+7, "C   /   What waiting would buy and cost")
y = para(L, y, W, "<b>No label-quality claim until a qualified reviewer checks all 66 pending cases.</b> Allow 33–66 specialist hours "
         "at 30–60 minutes per case, plus time to source spectra. The list cannot estimate population error.")
y = para(L, y+4, W, "<b>Forced photometry</b> needs discovery-time coordinates, fluxes with uncertainties and image, reference and "
         "calibration records available by day 90. Screening 193 failed fits at 10–20 minutes each means 32–64 analyst hours before extraction. "
         "Times are planning assumptions. Extra visits on the same objects cannot validate B independently.")
y = para(L, y+4, W, "<b>Independent test.</b> No untouched season is confirmed. Partial 2026 was already counted. "
         "Reserve new objects before inspection, exclude prior identities and obtain independent, dated spectra. "
         "Budget at least one season plus 90 days and telescope time. Require a fresh power check for +0.05. Yield and fees are unknown.")
print("End of body", y, "footer", h-63)
assert y < h-72, "Body overlaps footer"
rect(L, h-63, W, .7, line)
label(L, h-51, "No G7 execution hash exists for B. Freeze it before any GO.", pt=9.25, color=muted)
label(R, h-51, "G7 SEALED    /    H/B FROZEN    /    V11 CLOSED", pt=8.8, color=teal, right=True)
label(L, h-38, "R2 development config  SHA-256   "+spec["development_config_sha256"], "Code", 8.25, muted)
label(L, h-27, "Retained specification SHA-256   "+spec["retained_sha256"], "Code", 8.25, muted)
label(L, h-15, "Sources     R1 power and registry study    /    R2 selection    /    R3 robustness and leakage audits    /    G7 protocol", "Body", 8.7, muted)
label(R, h-15, "1 / 1", pt=9.2, color=muted, right=True)
c.showPage()
c.save()
