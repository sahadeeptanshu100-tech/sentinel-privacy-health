"""Builds slides/sentinel_slides.pptx from the content below.

Run from the repository root:  python slides/build_slides.py
"""
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.util import Emu, Inches, Pt

ROOT = Path(__file__).resolve().parent.parent
FIG1_SVG = ROOT / "paper" / "figures" / "fig1_architecture.svg"
FIG1 = ROOT / "slides" / "_fig1_architecture.png"   # rendered from the SVG at build time
FIG2 = ROOT / "results" / "figures" / "privacy_utility.png"

INK = RGBColor(0x1B, 0x1F, 0x27)
DIM = RGBColor(0x5A, 0x65, 0x75)
ACCENT = RGBColor(0x1F, 0x77, 0xA8)

SLIDES = [
    {
        "title": "Sentinel: Can AI Spot Illness Without Seeing Your Data?",
        "subtitle": "A privacy-first outbreak detection system, and a test of whether the AI was actually needed",
        "notes": "Open with the question, not the app. The real experiment was asking whether the AI part was doing anything at all.",
    },
    {
        "title": "The Problem",
        "bullets": [
            ("Outbreak warnings arrive late", "Clinical reporting lags community spread by days or weeks."),
            ("Health apps are invasive", "Most upload temperature, heart rate and location to a central server."),
            ("People opt out", "Privacy concerns reduce participation, which makes the data worse for everyone."),
            ("The trade-off seems forced", "Early warning or privacy. This project tests whether that is true."),
        ],
        "notes": "Keep this to 30 seconds. Name the tension between early warning and surveillance.",
    },
    {
        "title": "How Sentinel Works",
        "bullets": [
            ("You log six numbers daily", "Resting heart rate, sleep, temperature, cough count, sore throat, fatigue."),
            ("It learns your normal", "Each user is compared to their own baseline, not to everyone else."),
            ("Unusual days get flagged", "An autoencoder's reconstruction error is the anomaly score."),
            ("Data stays on the phone", "Storage, scoring and comparison all happen in the browser."),
        ],
        "image": FIG1,
        "notes": "Walk through one day: log six numbers, compare to your own normal, flag anything unusual. Everything left of the dashed line stays on the phone.",
    },
    {
        "title": "Two Tricks That Protect Privacy",
        "bullets": [
            ("Send lessons, not data", "Federated learning: each phone sends a ~10 KB summary of what it learned."),
            ("Deliberately lie sometimes", "Each phone flips its daily yes/no at random, so any one report is deniable."),
            ("Math recovers the group total", "The server knows the flip rate, so it can estimate the true zone rate."),
            ("Small zones stay hidden", "Zones with too few reports are shown as suppressed."),
        ],
        "notes": "Classroom analogy: students mail the teacher what they learned, never the notebook. For the coin flip: the server cannot tell if I was sick or my phone lied.",
    },
    {
        "title": "The Experiment: Testing Against Controls",
        "bullets": [
            ("Test group: trained AI", "The full federated system, trained across 120 simulated users."),
            ("Control 1: untrained AI", "Identical network with random weights. If it ties, training did nothing."),
            ("Control 2: no AI at all", "Three lines of arithmetic: are today's numbers high?"),
            ("Measured by F1 score", "0 to 1, combining caught illnesses and false alarms."),
        ],
        "notes": "A control group is what separates an experiment from a demo.",
    },
    {
        "title": "Result 1: The AI Was Doing Nothing",
        "table": [
            ("Detector", "F1 (original data)"),
            ("No AI, just arithmetic", "0.820 ± 0.015"),
            ("Untrained AI", "0.821 ± 0.017"),
            ("Trained AI", "0.811 ± 0.012"),
        ],
        "footer": "The trained model was marginally the worst of the three.",
        "notes": "This is the twist. Say: my first result was wrong, and I only found out because I ran a control.",
    },
    {
        "title": "Diagnosing the Cause",
        "bullets": [
            ("The fake illness was too obvious", "Every measurement rose at once, so any threshold caught it."),
            ("Real life has confusing days", "Workouts raise heart rate with good sleep; allergies cause coughing with no fever."),
            ("Added realistic confusion", "Simulated gym sessions, late nights, allergies, and staggered symptom onset."),
            ("Now the pattern matters", "'Numbers are high' is no longer enough; the system must learn which combination means illness."),
        ],
        "notes": "My fake sick people were too obvious. Real life has days that look like illness but are not.",
    },
    {
        "title": "Result 2: Now the AI Earns Its Keep",
        "table": [
            ("Detector", "F1 (realistic data)", "Precision"),
            ("No AI, just arithmetic", "0.424 ± 0.022", "0.44"),
            ("Untrained AI", "0.428 ± 0.019", "0.45"),
            ("Trained AI", "0.605 ± 0.036", "0.73"),
        ],
        "footer": "Margin +0.177 F1 on matched runs (+0.214 for the best single run). The gain is in precision: fewer false alarms.",
        "notes": "The simple methods fall for gym days. The trained model learned the difference.",
    },
    {
        "title": "The Privacy Cost",
        "image": FIG2,
        "footer": "Per-phone (local) noise never passes F1 0.25. Pooled (distributed) noise reaches 0.602 vs 0.605 with no privacy, but only at ε = 10 and only with secure aggregation, which is not built yet.",
        "notes": "Privacy works by adding noise. Too much noise drowns the signal. The version in the original plan does not work at this scale.",
    },
    {
        "title": "Limitations: What This Does Not Prove",
        "bullets": [
            ("Data is fake", "All 120 users are computer-generated. No real patient data."),
            ("Never on real users", "Not tested with people logging real symptoms."),
            ("One piece incomplete", "The browser's training button sends a placeholder update, not real gradients."),
            ("Needs a missing part", "The working privacy mode needs secure aggregation, not yet built."),
        ],
        "notes": "State these before anyone asks.",
    },
    {
        "title": "Conclusion",
        "bullets": [
            ("Privacy and usefulness can coexist", "But only with secure aggregation under the privacy layer."),
            ("Controls changed the conclusion", "Without them a meaningless result would have been reported as success."),
            ("Realistic data is essential", "An AI proves its worth only when simple methods fail."),
            ("Next steps", "Real volunteers, real in-browser training, and secure aggregation."),
        ],
        "notes": "Close on the method: the most valuable thing built was the control that proved the first result wrong.",
    },
]


def add_title(slide, text, top=Inches(0.4)):
    tb = slide.shapes.add_textbox(Inches(0.6), top, Inches(12.1), Inches(0.9))
    p = tb.text_frame.paragraphs[0]
    p.text = text
    p.font.size, p.font.bold, p.font.color.rgb = Pt(30), True, INK
    return tb


def add_bullets(slide, items, left, width):
    tb = slide.shapes.add_textbox(left, Inches(1.5), width, Inches(5.4))
    tf = tb.text_frame
    tf.word_wrap = True
    for i, (head, body) in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_before = Pt(14)
        r1 = p.add_run()
        r1.text = head
        r1.font.size, r1.font.bold, r1.font.color.rgb = Pt(19), True, INK
        p2 = tf.add_paragraph()
        r2 = p2.add_run()
        r2.text = body
        r2.font.size, r2.font.color.rgb = Pt(15), DIM


def add_table(slide, rows):
    n_rows, n_cols = len(rows), len(rows[0])
    shape = slide.shapes.add_table(n_rows, n_cols, Inches(0.9), Inches(1.7), Inches(11.5), Inches(0.6) * n_rows)
    tbl = shape.table
    for r, row in enumerate(rows):
        for c, val in enumerate(row):
            cell = tbl.cell(r, c)
            cell.text = val
            para = cell.text_frame.paragraphs[0]
            para.font.size = Pt(20)
            para.font.bold = r == 0 or (r == n_rows - 1)


def add_footer(slide, text):
    tb = slide.shapes.add_textbox(Inches(0.9), Inches(5.6), Inches(11.5), Inches(1.4))
    tb.text_frame.word_wrap = True
    p = tb.text_frame.paragraphs[0]
    p.text = text
    p.font.size, p.font.color.rgb = Pt(17), ACCENT


def build(out):
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
    blank = prs.slide_layouts[6]
    for spec in SLIDES:
        s = prs.slides.add_slide(blank)
        if "subtitle" in spec:
            add_title(s, spec["title"], top=Inches(2.6))
            tb = s.shapes.add_textbox(Inches(0.6), Inches(3.7), Inches(12), Inches(1))
            tb.text_frame.word_wrap = True
            p = tb.text_frame.paragraphs[0]
            p.text = spec["subtitle"]
            p.font.size, p.font.color.rgb = Pt(20), DIM
        else:
            add_title(s, spec["title"])
        if "bullets" in spec:
            width = Inches(6.0) if "image" in spec else Inches(12)
            add_bullets(s, spec["bullets"], Inches(0.6), width)
        if "image" in spec and spec["image"].exists():
            if "bullets" in spec:
                s.shapes.add_picture(str(spec["image"]), Inches(6.8), Inches(1.7), width=Inches(6.1))
            else:
                s.shapes.add_picture(str(spec["image"]), Inches(1.9), Inches(1.3), width=Inches(9.5))
        if "table" in spec:
            add_table(s, spec["table"])
        if "footer" in spec:
            if "image" in spec and "bullets" not in spec:
                tb = s.shapes.add_textbox(Inches(0.9), Inches(6.5), Inches(11.5), Inches(0.9))
                tb.text_frame.word_wrap = True
                p = tb.text_frame.paragraphs[0]
                p.text = spec["footer"]
                p.font.size, p.font.color.rgb = Pt(15), ACCENT
            else:
                add_footer(s, spec["footer"])
        s.notes_slide.notes_text_frame.text = spec["notes"]
    prs.save(out)
    return len(prs.slides)


if __name__ == "__main__":
    import cairosvg  # pip install cairosvg

    cairosvg.svg2png(url=str(FIG1_SVG), write_to=str(FIG1), output_width=1344)
    out = ROOT / "slides" / "sentinel_slides.pptx"
    print(build(out), "slides ->", out)
    FIG1.unlink()
