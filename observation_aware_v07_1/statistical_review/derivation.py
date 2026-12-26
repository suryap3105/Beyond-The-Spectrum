"""Typeset the archived argument without altering the numerical reference."""
from reportlab.pdfgen import canvas
from reportlab.lib.utils import simpleSplit
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from pathlib import Path
from hashlib import sha256
import sys
root=Path(__file__).resolve().parent/'frozen_spec'
for face,file in [('Body','arial'),('Bold','arialbd')]:
    pdfmetrics.registerFont(TTFont(face,'C:/Windows/Fonts/'+file+'.ttf'))
file=root/'mathematical_derivation.pdf'
c=canvas.Canvas(str(file),pagesize=(612,792),invariant=1)
c.setTitle('OANet 0.7.1 | Conditional block bound')
def label(x,y,s,font='Body',size=11,color='#163849'):
    c.setFillColor(color)
    c.setFont(font,size)
    c.drawString(x,y,s)
def section(title,body):
    global y
    label(48,y,title,'Bold',14,'#086960')
    y-=20
    for line in simpleSplit(body,'Body',11,508):
        label(48,y,line)
        y-=15.5
    y-=15
def begin(i,title):
    global y
    label(48,743,'OANET    /    0.7.1      +      STATISTICAL REVIEW','Bold',10,'#086960')
    label(485,743,'0'+str(i)+'   /   02','Bold',10)
    label(48,703,title,'Bold',23)
    y=662
def end():
    assert y>44,y
    label(48,35,'v1.0.2    |    Unapproved design    |    Conditional calculation only','Body',10,'#526977')
    c.showPage()
begin(1,'An upper bound for unequal block risks')
section('Target and conditioning','Fix the negative population, arm, sample size, survey design and independent blocks before looking at scores. The conditional target CDF F is the event-weighted mixture of the negative marginals or a justified conservative envelope. Use p = 32/1410 for the population ceiling. The point budget is a separate 1%.')
section('Order statistic and ties','Let C be the kth largest negative score. Deployment uses score > C. For a = inf{x : F(x) >= 1 - p}, a violation requires C < a. Thus at most k - 1 calibration scores are at least a. Their count S has expectation at least np, including atoms at a.')
section('Within-block dependence','For block j of size b_j let X_j count the scores at least a and set q_j = E[X_j]/b_j. Then S = sum X_j and sum b_j q_j >= np. For 0 < x < 1, convexity bounds x^X_j by the chord at 0 and b_j. Its expectation is at most 1 - q_j + q_j x^b_j. Applying Markov to x^S and multiplying independent block expectations gives the bound below.')
section('A feasible witness','For any mu >= 0 multiply the bound by exp(mu (sum b_j q_j - np)), which is at least one. Maximizing each factor over 0 <= q <= 1 yields\\nU = x^(1-k) exp(-mu n p) product_j max_q [(1 - q + q x^b_j) exp(mu b_j q)].'.replace('\\n',' '))
section('Maximizer','For r = x^b the derivative of the log factor is mu b - (1 - r)/(1 - q + qr). The second derivative is nonpositive. For mu > 0 clip 1/(1-r) - 1/(mu b) to [0,1]. Use zero when mu = 0. A feasible witness suffices. The argument does not require an optimal dual solution.')
end()
begin(2,'Numerical and population conditions')
section('Guard conditions','Reject invalid partitions. Withhold for unresolved negatives, unverified independence, n outside 1500 to 100000, or no positive acceptable rank. The cap is floor((n+1)/100). Zero means withhold. Never raise the cut after inspecting ties.')
section('Directed reference calculation','The archived search uses a fixed t = -log x grid and 46 bisections for mu. Interpret the selected decimal strings exactly. Relax x^b upward to at least 10^-75, compute the maximizing q as a rational and round positive products upward. Round the total exponential argument upward including negative arguments. Divide by a downward bound on x^(k-1).')
section('Exponential and rank','Scale the absolute exponent by powers of two until it is at most 1/8. At degree 40 use the Taylor sum plus twice the next term for positive arguments or the reciprocal of the sum for negative arguments. Repeatedly square upward. Use 80-digit directed arithmetic. Accept an upper bound at most 0.004999999999. For a fixed witness the bound increases in k. Test the next rank up to the cap.')
section('Family error accounting','Each of H and B consumes 0.005 in calibration. Eight evaluation endpoints consume 0.005 each. They cover both sides of B sensitivity and negative false-positive rate, plus lower gain and upper loss for all positives and the ordinary pool. The total is 0.05. Subtype checks and partial AUC are additional screens.')
section('Scope','Conditional validity requires correctly linked blocks, stable sampling, valid evaluation units and disjoint windows. Shared unobserved references or a changed survey mix can invalidate these conditions. Internal numerical agreement supplies no real-population approval. The original specification, search routines and counterexamples accompany this document.')
end()
c.save()
if '--preview' in sys.argv:
    import pypdfium2 as pdf
    from PIL import Image
    doc=pdf.PdfDocument(file)
    sheet=Image.new('RGB',(936,606),'white')
    for i,page in enumerate(doc):
        sheet.paste(page.render(scale=.76).to_pil(),(468*i,0))
    sheet.save(root.parents[1]/'runs/pdf.png')
