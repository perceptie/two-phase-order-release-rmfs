"""Fig. 2: Native editable PowerPoint (.pptx) Three-Tier Phase-Decoupled RMFS Control Architecture (164 x 100 mm).
Zero shadows, zero text overflow, zero arrow-box crossings, clean subscript/superscript runs.
"""
import subprocess
import tempfile
from pathlib import Path
from pptx import Presentation
from pptx.util import Mm, Pt
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE, MSO_CONNECTOR
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.oxml.xmlchemy import OxmlElement
from pptx.oxml.ns import qn

from style_rmfs import FIG_DIR, render_proofs

C_WHITE = RGBColor(255, 255, 255)
C_INK = RGBColor(37, 50, 61)        # #25323D
C_BODY = RGBColor(51, 65, 85)       # #334155
C_MUTED = RGBColor(100, 116, 139)   # #64748B
C_SLATE_BG = RGBColor(246, 248, 250)
C_SLATE_BD = RGBColor(148, 163, 184)
C_BLUE = RGBColor(0, 114, 178)      # #0072B2 ResMP
C_BLUE_BG = RGBColor(238, 246, 252)
C_TEAL = RGBColor(0, 127, 112)      # #007F70 AdaptiveDwell
C_TEAL_BG = RGBColor(236, 248, 246)
C_NAVY = RGBColor(25, 58, 86)       # #193A56 Tier 2 E2R
C_NAVY_BG = RGBColor(239, 243, 248)
C_VERM = RGBColor(213, 94, 0)       # #D55E00 Causal feedback

FONT = "Times New Roman"


def strip_shadow(shp):
    """Explicitly remove PowerPoint/Impress theme drop shadows (both spPr effectLst and p:style effectRef) for 100% vector PDF."""
    shp.shadow.inherit = False
    spPr = shp._element.spPr
    for el in list(spPr.findall(qn("a:effectLst"))):
        spPr.remove(el)
    spPr.append(OxmlElement("a:effectLst"))
    style = shp._element.find(qn("p:style"))
    if style is not None:
        eref = style.find(qn("a:effectRef"))
        if eref is not None:
            eref.set("idx", "0")


def set_dash(line, dash_val="dash"):
    ln = line._get_or_add_ln()
    prst = OxmlElement("a:prstDash")
    prst.set("val", dash_val)
    ln.append(prst)


def set_arrow(line, tail=True, size="sm"):
    ln = line._get_or_add_ln()
    tag = "a:tailEnd" if tail else "a:headEnd"
    end = OxmlElement(tag)
    end.set("type", "triangle")
    end.set("w", size)
    end.set("len", size)
    ln.append(end)


def add_rich_runs(p, tokens, size, color, bold=False, italic=False):
    """tokens: list of strings or (text, 'sub'|'sup'|'b'|'i'|'sub_i') tuples for clean native math subscripts."""
    if isinstance(tokens, str):
        tokens = [tokens]
    for tok in tokens:
        if isinstance(tok, tuple):
            txt, mode = tok
        else:
            txt, mode = tok, ""
        r = p.add_run()
        r.text = txt
        r.font.name = FONT
        # Compensate LibreOffice's ~58% subscript/superscript shrink so scripts stay >= 5.2 pt
        r.font.size = Pt(size * 1.24 if mode in ("sub", "sup", "sub_i") else size)
        r.font.bold = bold or (mode == "b")
        r.font.italic = (italic and mode not in ("sub", "sup")) or (mode in ("i", "sub_i"))
        r.font.color.rgb = color
        if mode in ("sub", "sup", "sub_i"):
            rPr = r._r.get_or_add_rPr()
            rPr.set("baseline", "-22000" if mode in ("sub", "sub_i") else "28000")


def add_group_box(slide, x, y, w, h, title, border_color, fill_color, title_color=None):
    shp = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Mm(x), Mm(y), Mm(w), Mm(h))
    shp.adjustments[0] = 0.035
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill_color
    shp.line.color.rgb = border_color
    shp.line.width = Pt(0.8)
    set_dash(shp.line, "dash")
    strip_shadow(shp)

    tb = slide.shapes.add_textbox(Mm(x + 1.8), Mm(y + 0.9), Mm(w - 3.6), Mm(4.6))
    tf = tb.text_frame
    tf.word_wrap = False
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.LEFT
    add_rich_runs(p, title, size=7.8, color=title_color or border_color, bold=True)
    return shp


def add_node(slide, x, y, w, h, line_specs, border_color, fill_color=C_WHITE,
             title_size=7.4, body_size=6.4, align=PP_ALIGN.CENTER, radius=0.07):
    shp = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Mm(x), Mm(y), Mm(w), Mm(h))
    shp.adjustments[0] = radius
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill_color
    shp.line.color.rgb = border_color
    shp.line.width = Pt(0.85)
    strip_shadow(shp)

    tf = shp.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = Mm(1.2)
    tf.margin_right = Mm(1.2)
    tf.margin_top = Mm(0.5)
    tf.margin_bottom = Mm(0.5)

    for idx, spec in enumerate(line_specs):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.alignment = align
        p.space_before = Pt(0 if idx == 0 else 0.8)
        p.space_after = Pt(0)
        add_rich_runs(p, spec, size=title_size if idx == 0 else body_size,
                      color=C_INK if idx == 0 else C_BODY, bold=(idx == 0))
    return shp


def add_line(slide, x1, y1, x2, y2, color=C_INK, width=0.9, dashed=False, head=True):
    conn = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Mm(x1), Mm(y1), Mm(x2), Mm(y2))
    conn.line.color.rgb = color
    conn.line.width = Pt(width)
    if dashed:
        set_dash(conn.line, dashed if isinstance(dashed, str) else "dash")
    if head:
        set_arrow(conn.line, tail=True, size="sm")
    strip_shadow(conn)
    return conn


def add_poly(slide, pts, color=C_INK, width=0.9, dashed=False):
    for i in range(len(pts) - 1):
        add_line(slide, pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1],
                 color=color, width=width, dashed=dashed, head=(i == len(pts) - 2))


def add_pill_label(slide, x, y, w, h, tokens, color=C_INK, size=6.3, bold=True, italic=False,
                   fill_white=True, align=PP_ALIGN.CENTER):
    if fill_white:
        bg = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Mm(x), Mm(y), Mm(w), Mm(h))
        bg.fill.solid()
        bg.fill.fore_color.rgb = C_WHITE
        bg.line.fill.background()
        strip_shadow(bg)
    tb = slide.shapes.add_textbox(Mm(x), Mm(y), Mm(w), Mm(h))
    tf = tb.text_frame
    tf.word_wrap = False
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    p = tf.paragraphs[0]
    p.alignment = align
    add_rich_runs(p, tokens, size=size, color=color, bold=bold, italic=italic)
    return tb


def main():
    prs = Presentation()
    prs.slide_width = Mm(164.0)
    prs.slide_height = Mm(100.0)
    slide = prs.slides.add_slide(prs.slide_layouts[6])

    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = C_WHITE

    # =========================================================================
    # COLUMN 1 (x = 4.5..39.5 mm): Shared Warehouse State & Exogenous Arrivals
    # (Leave x = 1.5..4.5 mm cleanly free on the far left for feedback bus!)
    # =========================================================================
    add_group_box(slide, 4.5, 2.0, 35.0, 82.0, "1. Shared State & Arrivals", C_SLATE_BD, C_SLATE_BG, title_color=C_INK)

    add_node(slide, 6.2, 8.2, 31.6, 20.5, [
        ["Warehouse Macrograph"],
        ["Zones, aisles & bank nodes"],
        ["Normalized ", ("X", "i"), ("z", "sub"), "/", ("a", "i"), ("z", "sub"), ", ", ("H", "i"), ("w", "sub"), "/", ("a", "i"), ("w", "sub"), ("eff", "sup")],
        ["Pending primary load ", ("Q", "i"), ("w", "sub")],
    ], C_BLUE)

    add_node(slide, 6.2, 32.5, 31.6, 22.0, [
        ["Causal Dwell Observer"],
        ["Completed EWMA ", ("e", "i"), ("w", "sub"), " (0.75/0.25)"],
        ["Active entry ", ("t", "i"), "−", ("s", "i"), ("i", "sub"), "+", ("r", "i"), ("i", "sub")],
        ["d̂", ("w", "sub"), "(", ("t", "i"), ") = max(", ("e", "i"), ("w", "sub"), ", active)"],
    ], C_TEAL)

    add_node(slide, 6.2, 58.5, 31.6, 23.0, [
        ["Exogenous Order Stream"],
        ["Pending ", ("Q", "i"), ("z", "sub"), " (arrival ", ("t", "i"), ", pick ", ("z", "i"), ","],
        ["primary station bank ", ("w", "i"), ("0", "sub"), ")"],
        ["Customer O2D clock runs"],
        ["continuously from arrival"],
    ], C_SLATE_BD)

    # =========================================================================
    # COLUMN 2 (x = 44.5..112.5 mm): Dual-Timescale Parallel Channels
    # Clean 6.5 mm open corridor between 2A (y=2..35) and 2B (y=41.5..84)
    # =========================================================================
    # TOP: Slow 20-tick Residual Policy Channel
    add_group_box(slide, 44.5, 2.0, 68.0, 33.2,
                  "2A. Slow Policy Channel (ResMP · 20 ticks)",
                  C_BLUE, C_BLUE_BG, title_color=C_BLUE)

    add_node(slide, 46.5, 8.0, 26.5, 25.0, [
        ["3-Layer Edge-GATv2"],
        ["4 heads, width 128"],
        ["456,071 shared params"],
        ["Scale-invariant across"],
        ["warehouse topologies"],
    ], C_BLUE, body_size=6.6)

    add_node(slide, 76.2, 8.0, 34.3, 25.0, [
        ["Bounded Projection"],
        ["Live (", ("g", "i"), ">0, pre-round): ", ("c", "i"), ("z", "sub_i"), "∈[0.4,2.0]", ("a", "i"), ("z", "sub_i")],
        [("b", "i"), ("w", "sub_i"), "∈[0.55,1.25]", ("a", "i"), ("w", "sub_i"), ";  ψ", ("v", "sub_i"), "=8", ("g", "i"), ("u", "i"), ("v", "sub_i"), ("ψ", "sup")],
        ["Neutral (", ("g", "i"), "=0): pass-through,"],
        ["prices ψ", ("v", "sub_i"), " = 0"],
    ], C_BLUE, body_size=6.5)

    # BOTTOM: Fast 1-tick Admission & Binding Channel
    # Keep title strictly left of x=90 so cap c_z arrow at x=98 never touches it!
    add_group_box(slide, 44.5, 42.0, 68.0, 42.0,
                  "2B. Fast Control (1-tick)",
                  C_TEAL, C_TEAL_BG, title_color=C_TEAL)

    add_node(slide, 46.5, 48.0, 27.5, 26.8, [
        ["AdaptiveDwell Cap"],
        ["κ", ("w", "sub_i"), "(", ("t", "i"), ")=min(1, 4/max(4,d̂", ("w", "sub_i"), "))"],
        [("K", "i"), ("w", "sub_i"), "(", ("t", "i"), ")=max(4, lround(", ("b", "i"), ("w", "sub_i"), "κ", ("w", "sub_i"), "))"],
        ["Updates every tick"],
        ["between policy epochs"],
    ], C_TEAL, body_size=6.35)

    add_node(slide, 78.0, 48.5, 32.5, 31.5, [
        ["Two-Phase Guard & Bind"],
        ["Rechecked per candidate:"],
        [("R", "i"), ("tot", "sub"), "<", ("C", "i"), ("tot", "sub"), ",  ", ("X", "i"), ("z", "sub_i"), "<", ("c", "i"), ("z", "sub_i"), ",  ", ("H", "i"), ("w", "sub_i"), "<", ("K", "i"), ("w", "sub_i"), "(", ("t", "i"), ")"],
        [("X", "i"), ("z", "sub_i"), "=", ("P", "i"), ("z", "sub_i"), ",   ", ("H", "i"), ("w", "sub_i"), "=", ("L", "i"), ("w", "sub_i"), "+α", ("P", "i"), ("w", "sub_i")],
        ["Tier 2 (e.g., ", ("k", "i"), "=2): min ", ("H", "i"), ("w", "sub_i"), "/", ("K", "i"), ("w", "sub_i")],
    ], C_TEAL, body_size=6.5)

    add_pill_label(slide, 46.5, 76.4, 30.0, 5.8,
                   ["Blocked stays in ", ("Q", "i"), ("z", "sub_i"), "; healthy bypass"],
                   color=C_TEAL, size=6.2, bold=False, italic=True, fill_white=False, align=PP_ALIGN.LEFT)

    # =========================================================================
    # COLUMN 3 (x = 118.0..162.0 mm): Three-Tier Interface & Execution
    # =========================================================================
    add_group_box(slide, 118.0, 2.0, 44.0, 82.0, "3. Policy Tiers & Execution", C_NAVY, C_NAVY_BG, title_color=C_NAVY)

    add_node(slide, 120.0, 8.0, 40.0, 25.0, [
        ["Selectable Control Tiers"],
        ["Tier 0: Imm / Wave / CONWIP / Zone"],
        ["  (bypass per-tick adaptive modules)"],
        ["Tier 1: Fixed bank (AD, Geo, ResMP)"],
        ["Tier 2: One-time bind (e.g., k=2, All)"],
    ], C_NAVY, align=PP_ALIGN.LEFT, body_size=6.35)

    add_node(slide, 120.0, 36.8, 40.0, 19.5, [
        ["Release Commit & FlowTA"],
        ["Committed bank fixed to delivery"],
        ["Match released orders to AMRs"],
        ["using shared shadow prices ψ", ("v", "sub_i")],
    ], C_BLUE, body_size=6.5)

    add_node(slide, 120.0, 60.0, 40.0, 21.5, [
        ["Collision-Free MAPF & Unload"],
        ["PIBT / TG-PIBT / RHCR-PP"],
        ["Pickup: Δ(", ("X", "i"), ("z", "sub_i"), ", ", ("H", "i"), ("w", "sub_i"), ") = (−1, 1−α)"],
        ["Delivery: Δ(", ("X", "i"), ("z", "sub_i"), ", ", ("H", "i"), ("w", "sub_i"), ") = (0, −1)"],
    ], C_INK, body_size=6.5)

    # =========================================================================
    # ORTHOGONAL CONNECTORS (ZERO box or text intersections!)
    # =========================================================================
    # Macrograph -> GATv2
    add_line(slide, 37.8, 18.5, 46.5, 18.5, color=C_BLUE, width=1.0)
    # GATv2 -> Projection
    add_line(slide, 73.0, 19.8, 76.2, 19.8, color=C_BLUE, width=1.0)
    # Dwell observer -> AdaptiveDwell (clean channel gap x = 42.0)
    add_poly(slide, [(37.8, 43.5), (42.0, 43.5), (42.0, 60.5), (46.5, 60.5)], color=C_TEAL, width=1.0)
    # Exogenous stream -> Two-Phase Guard (clean bottom channel y = 82.6)
    add_poly(slide, [(37.8, 70.0), (42.0, 70.0), (42.0, 82.6), (94.0, 82.6), (94.0, 80.0)], color=C_INK, width=0.95)
    # Nominal b_w: Projection -> vertical aisle x=76.0 (between AD & Guard) -> AD right side! ZERO text crossed!
    add_poly(slide, [(85.0, 33.0), (85.0, 38.6), (76.0, 38.6), (76.0, 54.5), (74.0, 54.5)], color=C_BLUE, width=0.9)
    add_pill_label(slide, 57.5, 36.2, 17.5, 4.0, ["nominal ", ("b", "i"), ("w", "sub_i")], color=C_BLUE, size=6.5, fill_white=False, align=PP_ALIGN.RIGHT)
    # Nominal c_z: Projection -> Guard straight down x=99.0 (completely right of 2B title!)
    add_line(slide, 99.0, 33.0, 99.0, 48.5, color=C_BLUE, width=0.9)
    add_pill_label(slide, 100.0, 36.4, 11.5, 4.0, ["cap ", ("c", "i"), ("z", "sub_i")], color=C_BLUE, size=6.5, align=PP_ALIGN.LEFT)
    # Shadow prices ψ_v: Projection -> FlowTA (clean corridor x = 115.2)
    add_poly(slide, [(110.5, 22.0), (115.2, 22.0), (115.2, 43.5), (120.0, 43.5)], color=C_BLUE, width=0.85, dashed="dash")
    add_pill_label(slide, 111.5, 16.5, 7.5, 3.8, ["ψ", ("v", "sub_i")], color=C_BLUE, size=6.8, fill_white=False)
    # AdaptiveDwell K_w(t) -> Guard
    add_line(slide, 74.0, 63.3, 78.0, 63.3, color=C_TEAL, width=1.0)
    # Guard -> Release Commit & FlowTA
    add_poly(slide, [(110.5, 63.3), (115.2, 63.3), (115.2, 49.5), (120.0, 49.5)], color=C_NAVY, width=1.05)
    add_pill_label(slide, 110.8, 51.2, 8.8, 5.2, ["admit\n(1, α)"], color=C_NAVY, size=6.1, fill_white=True)
    # Tiers -> FlowTA
    add_line(slide, 140.0, 33.0, 140.0, 36.8, color=C_NAVY, width=0.85, dashed="dash")
    # FlowTA -> MAPF
    add_line(slide, 140.0, 56.3, 140.0, 60.0, color=C_INK, width=1.05)

    # =========================================================================
    # CLEAN EXTERIOR FEEDBACK BUS (vermilion dash-dot for grayscale distinction!)
    # =========================================================================
    add_poly(slide, [(140.0, 81.5), (140.0, 87.2), (2.0, 87.2), (2.0, 43.5), (6.2, 43.5)],
             color=C_VERM, width=0.95, dashed="dashDot")
    add_poly(slide, [(2.0, 43.5), (2.0, 18.5), (6.2, 18.5)],
             color=C_SLATE_BD, width=0.85, dashed="dashDot")

    add_pill_label(slide, 10.0, 88.0, 144.0, 4.6,
                   ["Causal 1-tick feedback only: entry countdowns, completed unloads, pickup (−1, 1−α) & delivery (0, −1) events"],
                   color=C_VERM, size=7.0, bold=False, italic=True, fill_white=False, align=PP_ALIGN.CENTER)

    add_pill_label(slide, 2.0, 93.2, 160.0, 4.8,
                   ["Solid arrows: order & capacity control flow   |   Blue dashed: 20-tick shadow prices ψ", ("v", "sub_i"),
                    "   |   Vermilion dash-dot: causal physical feedback"],
                   color=C_INK, size=6.9, bold=False, italic=False, fill_white=False, align=PP_ALIGN.CENTER)

    pptx_path = FIG_DIR / "fig2_architecture.pptx"
    prs.save(pptx_path)
    print(f"[PPTX SAVED] {pptx_path}")

    # Expose system Times New Roman fonts to headless LibreOffice so native Times New Roman is embedded
    with tempfile.TemporaryDirectory(prefix="lo_tnr_") as tmpdir:
        lo_prof = Path(tmpdir) / "profile"
        lo_fonts = lo_prof / "user" / "fonts"
        lo_fonts.mkdir(parents=True, exist_ok=True)
        sys_fonts = Path("/System/Library/Fonts/Supplemental")
        if sys_fonts.exists():
            for ttf in sys_fonts.glob("Times New Roman*.ttf"):
                (lo_fonts / ttf.name).symlink_to(ttf)
        subprocess.run(
            [
                "soffice",
                f"-env:UserInstallation=file://{lo_prof}",
                "--headless",
                "--convert-to", "pdf",
                "--outdir", str(FIG_DIR),
                str(pptx_path),
            ],
            check=True,
        )
    pdf_path = FIG_DIR / "fig2_architecture.pdf"
    c_png, g_png = render_proofs(pdf_path, "fig2_architecture", dpi=300)
    print(f"[PDF + PROOFS] {pdf_path.name} -> {c_png.name}, {g_png.name}")


if __name__ == "__main__":
    main()
