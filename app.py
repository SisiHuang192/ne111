import csv
import html
import io
import math
import os

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw, ImageOps
from streamlit_image_coordinates import streamlit_image_coordinates

st.set_page_config(page_title="Plot Digitizer", page_icon="📈", layout="wide",
                   initial_sidebar_state="expanded")

COLORS = ["#e41a1c", "#377eb8", "#4daf4a", "#984ea3",
          "#ff7f00", "#a65628", "#f781bf", "#00bcd4"]
CAL_NAMES = [("O", "Origin"), ("X", "X-axis point"), ("Y", "Y-axis point")]
CAL_HINTS = [
    "the bottom-left of the plot, or any reference point whose x and y you know",
    "a point on the x-axis line, as FAR from the origin as you can, e.g. the far "
    "right end (type its x value on the right)",
    "a point on the y-axis line, as FAR from the origin as you can, e.g. the top "
    "end (type its y value on the right)",
]


# ----------------------------------------------------------------------
# State helpers
# ----------------------------------------------------------------------
def touch():
    """Bump the table revision so the data editor is rebuilt from fresh data."""
    st.session_state.table_rev = st.session_state.get("table_rev", 0) + 1


def add_dataset(name=None):
    i = st.session_state.next_id
    st.session_state.next_id += 1
    st.session_state.datasets.append({
        "id": i,
        "name": name or f"Dataset {i}",
        "color": COLORS[(i - 1) % len(COLORS)],
        "points": [],  # stored as ORIGINAL image pixel coordinates
    })
    st.session_state.active_id = i


def reset_for_new_image():
    st.session_state.cal_pts = []
    st.session_state.datasets = []
    st.session_state.next_id = 1
    st.session_state.last_click = None
    add_dataset()
    touch()


def get_active():
    return next(d for d in st.session_state.datasets
                if d["id"] == st.session_state.active_id)


# button callbacks (run before the script reruns, so widget state is safe to edit)
def cb_undo_point():
    ds = get_active()
    if ds["points"]:
        ds["points"].pop()
    touch()


def cb_clear_points():
    get_active()["points"] = []
    touch()


def cb_ask_delete():
    st.session_state.confirm_delete_id = st.session_state.active_id


def cb_cancel_delete():
    st.session_state.confirm_delete_id = None


def cb_delete_dataset():
    st.session_state.confirm_delete_id = None
    st.session_state.datasets.remove(get_active())
    if st.session_state.datasets:
        st.session_state.active_id = st.session_state.datasets[0]["id"]
    else:
        add_dataset()
    touch()


def cb_add_dataset():
    add_dataset(st.session_state.new_name.strip() or None)
    st.session_state.new_name = ""
    touch()


def cb_undo_cal():
    if st.session_state.cal_pts:
        st.session_state.cal_pts.pop()


def cb_reset_cal():
    st.session_state.cal_pts = []


def cb_reset_view():
    st.session_state.zoom_s = 1.0
    st.session_state.panx_s = 50
    st.session_state.pany_s = 50


def cb_zoom(delta):
    z = min(10.0, max(1.0, st.session_state.get("zoom_s", 1.0) + delta))
    st.session_state.zoom_s = z
    if z == 1.0:  # nothing to pan at full view
        st.session_state.panx_s = 50
        st.session_state.pany_s = 50


def cb_pan(dx, dy):
    st.session_state.panx_s = int(min(100, max(0, st.session_state.get("panx_s", 50) + dx)))
    st.session_state.pany_s = int(min(100, max(0, st.session_state.get("pany_s", 50) + dy)))


# ----------------------------------------------------------------------
# Image + maths helpers
# ----------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def load_image(data: bytes) -> Image.Image:
    """Open png/jpg/gif/tiff, colour or greyscale, and return an RGB image."""
    img = Image.open(io.BytesIO(data))  # multi-frame gif/tiff -> first frame
    img = ImageOps.exif_transpose(img)
    if img.mode.startswith("I") or img.mode == "F":  # 16-bit / float images
        arr = np.array(img, dtype=float)
        arr = (arr - arr.min()) / max(arr.max() - arr.min(), 1e-12) * 255
        img = Image.fromarray(arr.astype(np.uint8))
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        img = img.convert("RGBA")
        bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
        img = Image.alpha_composite(bg, img)  # transparent areas -> white
    return img.convert("RGB")


def make_converter(cal_pts, x1, x2, y1, y3, xlog, ylog):
    """Return (convert, invert) or (None, None) if the calibration is unusable.

    The three calibration pixels (origin o, x-axis point a, y-axis point b)
    define a coordinate system that may be rotated or slightly skewed:
        p - o = u*(a - o) + v*(b - o)
    u is 0 at the origin and 1 at the x-axis point; v likewise for y.
    u and v are then mapped to real values, linearly or logarithmically.
    convert(pixel) -> (x, y);  invert(x, y) -> pixel (or None if invalid).
    """
    if len(cal_pts) < 3:
        return None, None
    o, a, b = (np.array(p, dtype=float) for p in cal_pts)
    M = np.column_stack([a - o, b - o])
    scale = np.linalg.norm(a - o) * np.linalg.norm(b - o)
    if scale == 0 or abs(np.linalg.det(M)) < 0.05 * scale:  # points nearly in a line
        return None, None
    Minv = np.linalg.inv(M)

    def fwd(t, lo, hi, log):
        if log:
            return 10 ** (math.log10(lo) + t * (math.log10(hi) - math.log10(lo)))
        return lo + t * (hi - lo)

    def rev(val, lo, hi, log):
        if log:
            if val <= 0:
                return None
            return (math.log10(val) - math.log10(lo)) / (math.log10(hi) - math.log10(lo))
        return (val - lo) / (hi - lo)

    def convert(p):
        u, v = Minv @ (np.array(p, dtype=float) - o)
        return float(fwd(u, x1, x2, xlog)), float(fwd(v, y1, y3, ylog))

    def invert(x, y):
        u, v = rev(x, x1, x2, xlog), rev(y, y1, y3, ylog)
        if u is None or v is None:
            return None
        pt = o + u * (a - o) + v * (b - o)
        return (float(pt[0]), float(pt[1]))

    return convert, invert


def points_df(ds, convert):
    rows = [convert(p) for p in ds["points"]]
    return pd.DataFrame(rows, columns=["x", "y"], dtype=float)


def apply_table_edit(ds, orig, edited, invert):
    """Push edits made in the data table back into the dataset's pixel points.

    Returns True if the dataset changed. Waits (returns False) while a newly
    added row is still incomplete.
    """
    if edited[["x", "y"]].isna().any().any():
        return False
    new_pts = []
    for idx, row in edited.iterrows():
        if idx in orig.index and np.allclose(
                [row["x"], row["y"]],
                orig.loc[idx, ["x", "y"]].astype(float), rtol=1e-9, atol=0):
            new_pts.append(ds["points"][orig.index.get_loc(idx)])  # unchanged row
        else:
            p = invert(float(row["x"]), float(row["y"]))
            if p is not None:  # skips invalid values, e.g. log of a number <= 0
                new_pts.append(p)
    if new_pts != ds["points"]:
        ds["points"] = new_pts
        return True
    return False


def build_csv(datasets, convert, xlab, ylab):
    """CSV: row 1 dataset names, row 2 axis labels, then x/y values."""
    cols = [(ds["name"], [convert(p) for p in ds["points"]]) for ds in datasets]
    nrows = max((len(pts) for _, pts in cols), default=0)
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(sum(([name, ""] for name, _ in cols), []))
    w.writerow([xlab, ylab] * len(cols))
    for i in range(nrows):
        row = []
        for _, pts in cols:
            if i < len(pts):
                row += [f"{pts[i][0]:.6g}", f"{pts[i][1]:.6g}"]
            else:
                row += ["", ""]
        w.writerow(row)
    return buf.getvalue()


# ----------------------------------------------------------------------
# Page header + sidebar
# ----------------------------------------------------------------------
st.title("📈 Plot Digitizer")
header = st.container()

with st.sidebar:
    st.header("📁 Image")
    file = st.file_uploader("Upload a graph image",
                            type=["png", "jpg", "jpeg", "gif", "tif", "tiff"])
    dl_slot = st.container()
    wide = st.toggle("Wide image (controls below the image)", value=False,
                     help="Gives the graph the full page width. "
                          "You can also collapse this sidebar with the « arrow.")
    with st.expander("How to use", expanded=file is None):
        st.markdown(
            "1. **Upload** an image of a graph.\n"
            "2. **Calibrate:** click the origin, a point on the x-axis, then a "
            "point on the y-axis, and type in their real values.\n"
            "3. **Digitize:** click along each curve. Add more datasets as needed.\n"
            "4. **Download** the CSV. You can also edit the table directly."
        )

if file is None:
    with header:
        st.markdown("⬜ 1 Upload  →  ⬜ 2 Calibrate  →  ⬜ 3 Digitize  →  ⬜ 4 Download")
    st.info("👈 Upload an image of a graph in the sidebar to get started. "
            "PNG, JPG, GIF and TIFF (colour or greyscale) are supported.")
    st.stop()

file_id = f"{file.name}-{file.size}"
if st.session_state.get("file_id") != file_id:
    st.session_state.file_id = file_id
    reset_for_new_image()

img = load_image(file.getvalue())
W, H = img.size

datasets = st.session_state.datasets
ids = [d["id"] for d in datasets]
if st.session_state.get("active_id") not in ids:
    st.session_state.active_id = ids[0]

# --- Handle the click made on the previous run (before anything is drawn, so
# the page only needs ONE script run per click instead of two). ---
pending_point = None
_click = st.session_state.get(f"img-{file_id}")
_view = st.session_state.get("last_view")
if (_click is not None and _click != st.session_state.last_click
        and _view is not None and _view["file_id"] == file_id):
    st.session_state.last_click = _click
    # convert the clicked (displayed) pixel back to original image pixels
    _px = _view["box"][0] + _click["x"] * _view["bw"] / _click["width"]
    _py = _view["box"][1] + _click["y"] * _view["bh"] / _click["height"]
    if len(st.session_state.cal_pts) < 3:
        st.session_state.cal_pts.append((_px, _py))  # calibration click
    else:
        pending_point = (_px, _py)  # data click, added once calibration is checked

if wide:
    left, right = st.container(), st.container()  # image on top, controls below
else:
    left, right = st.columns([5, 3], gap="large")
tab_cal, tab_ds, tab_tbl = right.tabs(
    ["⚙️ Axes & calibration", "📂 Datasets", "📋 Edit data"])

# ----------------------------------------------------------------------
# Right column, tab 1: axes + calibration
# ----------------------------------------------------------------------
with tab_cal:
    st.markdown("**Axis labels & scales**")
    c1, c2 = st.columns(2)
    xlab = c1.text_input("X-axis label", value="x")
    ylab = c2.text_input("Y-axis label", value="y")
    xlog = c1.radio("X scale", ["Linear", "Log"], horizontal=True) == "Log"
    ylog = c2.radio("Y scale", ["Linear", "Log"], horizontal=True) == "Log"

    st.divider()
    st.markdown("**Calibration**")
    st.caption("Click 3 points on the image, in order, then enter their real "
               "values below. The axes can be tilted: the 3 points are used to "
               "correct for rotation. **Tip:** the further apart the points "
               "are, the more accurate your data will be (especially on log axes).")
    n_cal = len(st.session_state.cal_pts)
    st.markdown("  ".join(
        f"{'✅' if i < n_cal else '⬜'} {name}" for i, (_, name) in enumerate(CAL_NAMES)))
    b1, b2 = st.columns(2)
    b1.button("↩️ Undo calibration point", on_click=cb_undo_cal, disabled=n_cal == 0,
              use_container_width=True, key="undo_cal")
    b2.button("🔄 Reset calibration", on_click=cb_reset_cal, disabled=n_cal == 0,
              use_container_width=True, key="reset_cal")

    v1, v2 = st.columns(2)
    x1 = v1.number_input("x at Origin", value=0.0, format="%g")
    x2 = v2.number_input("x at X-axis point", value=1.0, format="%g")
    y1 = v1.number_input("y at Origin", value=0.0, format="%g")
    y3 = v2.number_input("y at Y-axis point", value=1.0, format="%g")

errors = []
if x1 == x2:
    errors.append("The two x calibration values must be different.")
if y1 == y3:
    errors.append("The two y calibration values must be different.")
if xlog and (x1 <= 0 or x2 <= 0):
    errors.append("A log x-axis needs positive x calibration values.")
if ylog and (y1 <= 0 or y3 <= 0):
    errors.append("A log y-axis needs positive y calibration values.")

convert, invert = (None, None) if errors else make_converter(
    st.session_state.cal_pts, x1, x2, y1, y3, xlog, ylog)

if pending_point is not None and convert is not None:
    get_active()["points"].append(pending_point)
    touch()

# ----------------------------------------------------------------------
# Right column, tab 2: datasets
# ----------------------------------------------------------------------
with tab_ds:
    st.selectbox(
        "Active dataset (new clicks go here)", ids, key="active_id",
        format_func=lambda i: next(d["name"] for d in datasets if d["id"] == i))
    active = get_active()
    active["name"] = st.text_input("Dataset name", value=active["name"],
                                   key=f"name_{active['id']}")
    d1, d2, d3 = st.columns(3)
    d1.button("↩️ Undo point", on_click=cb_undo_point,
              disabled=not active["points"], use_container_width=True)
    d2.button("🧹 Clear points", on_click=cb_clear_points,
              disabled=not active["points"], use_container_width=True)
    d3.button("🗑️ Delete", on_click=cb_ask_delete, use_container_width=True)
    if st.session_state.get("confirm_delete_id") == active["id"]:
        st.warning(f"Delete **{active['name']}** and its "
                   f"{len(active['points'])} point(s)? This can't be undone.")
        y_col, n_col = st.columns(2)
        y_col.button("Yes, delete", on_click=cb_delete_dataset, type="primary",
                     use_container_width=True)
        n_col.button("Cancel", on_click=cb_cancel_delete, use_container_width=True)

    st.divider()
    st.text_input("New dataset name (optional)", key="new_name",
                  placeholder=f"Dataset {st.session_state.next_id}")
    st.button("➕ Add new dataset", on_click=cb_add_dataset, type="primary",
              use_container_width=True)

    st.divider()
    st.markdown("**All datasets**")
    for d in datasets:
        arrow = "▶ " if d["id"] == active["id"] else ""
        st.markdown(
            f"{arrow}<span style='color:{d['color']};font-size:1.3em'>●</span> "
            f"{html.escape(d['name'])} — {len(d['points'])} point(s)",
            unsafe_allow_html=True)

active = get_active()

# ----------------------------------------------------------------------
# Right column, tab 3: editable table
# ----------------------------------------------------------------------
with tab_tbl:
    if convert is None:
        st.info("Finish calibration to see and edit the digitized data.")
    else:
        st.caption(
            f"Editing **{active['name']}**. Change a value, add a row, or delete "
            "rows (tick the row and press Delete). The marks on the image update "
            "automatically. On a log axis, values must be positive.")
        orig = points_df(active, convert)
        edited = st.data_editor(
            orig, key=f"editor-{active['id']}-{st.session_state.table_rev}",
            num_rows="dynamic", use_container_width=True, hide_index=True,
            column_config={
                "x": st.column_config.NumberColumn(xlab or "x", format="%.6g"),
                "y": st.column_config.NumberColumn(ylab or "y", format="%.6g"),
            })
        if apply_table_edit(active, orig, edited, invert):
            touch()
            st.rerun()
        with st.expander("Full CSV preview (all datasets)"):
            preview = build_csv(datasets, convert, xlab, ylab)
            st.dataframe(pd.read_csv(io.StringIO(preview), header=None, dtype=str,
                                     keep_default_na=False),
                         use_container_width=True, hide_index=True)

# ----------------------------------------------------------------------
# Progress header + download button
# ----------------------------------------------------------------------
cal_pts = st.session_state.cal_pts
total_pts = sum(len(d["points"]) for d in datasets)
stage = 1 if convert is None else (2 if total_pts == 0 else 3)
labels = ["1 Upload", "2 Calibrate", "3 Digitize", "4 Download"]
parts = []
for i, lab in enumerate(labels):
    if i < stage:
        parts.append(f"✅ {lab}")
    elif i == stage:
        parts.append(f"▶️ **{lab}**")
    else:
        parts.append(f"⬜ {lab}")
with header:
    st.markdown("  →  ".join(parts))

with dl_slot:
    if convert is not None and total_pts > 0:
        stem = os.path.splitext(file.name)[0]
        st.download_button("⬇️ Download CSV",
                           build_csv(datasets, convert, xlab, ylab),
                           file_name=f"{stem}_digitized.csv", mime="text/csv",
                           type="primary", use_container_width=True)
    else:
        st.button("⬇️ Download CSV", disabled=True, use_container_width=True,
                  help="Digitize at least one point first.")

# ----------------------------------------------------------------------
# Left column: instructions, zoom, image, clicks
# ----------------------------------------------------------------------
with left:
    n_cal = len(cal_pts)
    if n_cal < 3:
        st.info(f"**Step 2 · Calibrate ({n_cal}/3):** click the "
                f"**{CAL_NAMES[n_cal][1]}**: {CAL_HINTS[n_cal]}.")
    elif errors:
        for e in errors:
            st.warning(e + " (see the Axes & calibration tab)")
    elif convert is None:
        st.error("The three calibration points are almost in a straight line. "
                 "Press Reset in the calibration tab and pick an 'L' shape: the "
                 "origin, one point on the x-axis and one on the y-axis.")
    else:
        st.success(f"**Step 3 · Digitize:** click along the curve to add points "
                   f"to **{active['name']}**.")
        _o, _a, _b = (np.array(pt, dtype=float) for pt in cal_pts)
        short = []
        if np.linalg.norm(_a - _o) < 0.4 * W:
            short.append("x")
        if np.linalg.norm(_b - _o) < 0.4 * H:
            short.append("y")
        if short:
            st.warning(
                f"Your {' and '.join(short)} calibration points are close together, "
                "so small click errors get magnified across the rest of the plot "
                "(a lot on a log axis). For better accuracy, press **Reset "
                "calibration** and pick points near opposite ends of the axis. "
                "Zooming in first helps you click precisely.")

    # page order: zoom toolbar, image, display options (widgets are filled in the
    # order they are needed, the containers fix where they appear on the page)
    tools = st.container()
    img_area = st.container()
    opts_box = st.expander("⚙️ Display options & fine zoom/pan")

    with opts_box:
        zoom = st.slider("Zoom", 1.0, 10.0, 1.0, 0.25, key="zoom_s")
        panx = st.slider("Pan left ↔ right (%)", 0, 100, 50, key="panx_s")
        pany = st.slider("Pan up ↕ down (%)", 0, 100, 50, key="pany_s")
        disp_w = st.slider("Image resolution (px wide)", 600, 2000, 1100, 100)
        msize = st.slider("Marker size", 0.5, 3.0, 1.0, 0.25)

    view_is_default = zoom == 1.0 and panx == 50 and pany == 50
    with tools:
        # one undo button right next to the graph (works on whatever you clicked last)
        undo_col, _ = st.columns([3, 2])
        if n_cal < 3:
            undo_col.button("↩️ Undo calibration point", key="undo_cal_img",
                            on_click=cb_undo_cal, disabled=n_cal == 0,
                            use_container_width=True)
        else:
            undo_col.button(f"↩️ Undo last point in {active['name']}",
                            key="undo_pt_img", on_click=cb_undo_point,
                            disabled=not active["points"], use_container_width=True)
        t = st.columns([1, 1, 1, 1, 1, 1, 1.6])
        t[0].button("🔍＋", key="z_in", on_click=cb_zoom, args=(0.5,),
                    disabled=zoom >= 10, use_container_width=True, help="Zoom in")
        t[1].button("🔍－", key="z_out", on_click=cb_zoom, args=(-0.5,),
                    disabled=zoom <= 1, use_container_width=True, help="Zoom out")
        t[2].button("◀", key="p_l", on_click=cb_pan, args=(-15, 0),
                    disabled=zoom <= 1, use_container_width=True, help="Pan left")
        t[3].button("▲", key="p_u", on_click=cb_pan, args=(0, -15),
                    disabled=zoom <= 1, use_container_width=True, help="Pan up")
        t[4].button("▼", key="p_d", on_click=cb_pan, args=(0, 15),
                    disabled=zoom <= 1, use_container_width=True, help="Pan down")
        t[5].button("▶", key="p_r", on_click=cb_pan, args=(15, 0),
                    disabled=zoom <= 1, use_container_width=True, help="Pan right")
        t[6].button("⟲ Full image", key="z_reset", on_click=cb_reset_view,
                    disabled=view_is_default, use_container_width=True)

    with img_area:
        # zoomed view = crop of the original image, scaled to the display width
        cw, ch = W / zoom, H / zoom
        lft = (W - cw) * panx / 100
        top = (H - ch) * pany / 100
        box = (round(lft), round(top), round(lft + cw), round(top + ch))
        bw, bh = max(1, box[2] - box[0]), max(1, box[3] - box[1])
        view = img.crop(box).resize((disp_w, max(1, round(disp_w * bh / bw))))
        sx, sy = view.width / bw, view.height / bh

        # draw calibration marks + data points on the view (constant on-screen size)
        draw = ImageDraw.Draw(view)
        R = 5 * msize
        for (px, py), (letter, _) in zip(cal_pts, CAL_NAMES):
            X, Y = (px - box[0]) * sx, (py - box[1]) * sy
            draw.line([X - 2 * R, Y, X + 2 * R, Y], fill="magenta", width=2)
            draw.line([X, Y - 2 * R, X, Y + 2 * R], fill="magenta", width=2)
            draw.text((X + R, Y + R), letter, fill="magenta")
        for ds in datasets:
            for px, py in ds["points"]:
                X, Y = (px - box[0]) * sx, (py - box[1]) * sy
                draw.ellipse([X - R, Y - R, X + R, Y + R], fill=ds["color"], outline="white")

        # remember how this view maps to the original image, to decode the next click
        st.session_state.last_view = {"file_id": file_id, "box": box, "bw": bw, "bh": bh}

        try:  # stretch the image to fill the whole column
            streamlit_image_coordinates(
                view, key=f"img-{file_id}", use_column_width="always")
        except TypeError:  # older versions of the component
            streamlit_image_coordinates(view, key=f"img-{file_id}")

        st.markdown(
            "  ".join(f"<span style='color:{d['color']};font-size:1.3em'>●</span> "
                      f"{html.escape(d['name'])}" for d in datasets),
            unsafe_allow_html=True)