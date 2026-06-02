from collections import defaultdict
from pathlib import Path
import csv
import html
import math


CSV_PATH = Path(__file__).with_name("computational_costs.csv")
OUTPUT_PATH = Path(__file__).with_name("computational_costs_by_structure.svg")

METHOD_ORDER = ["LU", "Cholesky", "QR", "Jacobi", "Gauss-Seidel", "SOR"]
METHOD_STYLES = {
    "LU": {"color": "#1b5e20", "dash": None, "marker": "circle"},
    "Cholesky": {"color": "#2e7d32", "dash": None, "marker": "square"},
    "QR": {"color": "#558b2f", "dash": None, "marker": "triangle"},
    "Jacobi": {"color": "#1565c0", "dash": "7 5", "marker": "circle"},
    "Gauss-Seidel": {"color": "#ef6c00", "dash": "7 5", "marker": "square"},
    "SOR": {"color": "#6a1b9a", "dash": "7 5", "marker": "triangle"},
}
STRUCTURE_TITLES = {
    "spd_dense": "Dense SPD",
    "tridiagonal_spd": "Tridiagonal SPD",
    "hilbert": "Hilbert",
    "nonsymmetric_diagonally_dominant": "Nonsymmetric Diagonally Dominant",
}


def load_rows():
    if not CSV_PATH.exists():
        raise FileNotFoundError(
            f"Could not find {CSV_PATH.name}. Run compare_computational_costs.py first."
        )

    rows = []
    with CSV_PATH.open("r", encoding="utf-8", newline="") as csv_file:
        reader = csv.DictReader(csv_file)
        for row in reader:
            row["n"] = int(row["n"])
            row["time_ms"] = float(row["time_ms"])
            row["iterations"] = int(row["iterations"])
            rows.append(row)

    return rows


def escape(text):
    return html.escape(str(text))


def finite_time_values(rows):
    values = []
    for row in rows:
        time_ms = row["time_ms"]
        if not math.isnan(time_ms) and time_ms > 0:
            values.append(time_ms)
    return values


def group_rows(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["structure"]].append(row)
    return grouped


def format_time_tick(value):
    if value < 1:
        return f"{value:.2f}"
    if value < 10:
        return f"{value:.1f}"
    return f"{value:.0f}"


def svg_line(x1, y1, x2, y2, stroke="#000", width=1.0, dash=None, opacity=1.0):
    dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
    return (
        f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" '
        f'stroke="{stroke}" stroke-width="{width}" opacity="{opacity}"{dash_attr} />'
    )


def svg_polyline(points, stroke="#000", width=2.0, dash=None):
    if len(points) < 2:
        return ""
    points_attr = " ".join(f"{x:.2f},{y:.2f}" for x, y in points)
    dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
    return (
        f'<polyline points="{points_attr}" fill="none" stroke="{stroke}" '
        f'stroke-width="{width}" stroke-linejoin="round" stroke-linecap="round"{dash_attr} />'
    )


def svg_circle(cx, cy, r, fill, stroke="none", width=1.0):
    return (
        f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="{r:.2f}" fill="{fill}" '
        f'stroke="{stroke}" stroke-width="{width}" />'
    )


def svg_rect(x, y, width, height, fill, stroke="none", stroke_width=1.0, rx=0):
    rx_attr = f' rx="{rx}" ry="{rx}"' if rx else ""
    return (
        f'<rect x="{x:.2f}" y="{y:.2f}" width="{width:.2f}" height="{height:.2f}" '
        f'fill="{fill}" stroke="{stroke}" stroke-width="{stroke_width}"{rx_attr} />'
    )


def svg_text(x, y, text, size=12, fill="#111", anchor="start", weight="normal"):
    return (
        f'<text x="{x:.2f}" y="{y:.2f}" font-size="{size}" fill="{fill}" '
        f'font-family="Segoe UI, Arial, sans-serif" text-anchor="{anchor}" font-weight="{weight}">'
        f"{escape(text)}</text>"
    )


def svg_triangle(cx, cy, size, fill, stroke="none", width=1.0):
    points = [
        (cx, cy - size),
        (cx - 0.9 * size, cy + 0.75 * size),
        (cx + 0.9 * size, cy + 0.75 * size),
    ]
    points_attr = " ".join(f"{x:.2f},{y:.2f}" for x, y in points)
    return (
        f'<polygon points="{points_attr}" fill="{fill}" stroke="{stroke}" stroke-width="{width}" />'
    )


def svg_square(cx, cy, size, fill, stroke="none", width=1.0):
    return svg_rect(cx - size, cy - size, 2 * size, 2 * size, fill, stroke, width)


def svg_x_marker(cx, cy, size, color, width=2.0):
    return (
        svg_line(cx - size, cy - size, cx + size, cy + size, stroke=color, width=width)
        + svg_line(cx - size, cy + size, cx + size, cy - size, stroke=color, width=width)
    )


def draw_marker(cx, cy, marker, color):
    if marker == "circle":
        return svg_circle(cx, cy, 4.2, fill=color, stroke="white", width=1.0)
    if marker == "square":
        return svg_square(cx, cy, 4.2, fill=color, stroke="white", width=1.0)
    return svg_triangle(cx, cy, 4.8, fill=color, stroke="white", width=1.0)


def make_y_mapper(min_time, max_time, y_bottom, y_top):
    log_min = math.log10(min_time)
    log_max = math.log10(max_time)

    def mapper(value):
        position = (math.log10(value) - log_min) / (log_max - log_min)
        return y_bottom - position * (y_bottom - y_top)

    return mapper


def tick_values(min_time, max_time):
    start = math.floor(math.log10(min_time))
    end = math.ceil(math.log10(max_time))
    values = []
    for exponent in range(start, end + 1):
        candidate = 10 ** exponent
        if min_time <= candidate <= max_time:
            values.append(candidate)
    if min_time not in values:
        values.insert(0, 10 ** start)
    if max_time not in values and values[-1] < max_time:
        values.append(10 ** end)
    return values


def render_subplot(structure_name, rows, x, y, width, height, min_time, max_time):
    elements = []

    pad_left = 64
    pad_right = 20
    pad_top = 48
    pad_bottom = 48

    plot_left = x + pad_left
    plot_right = x + width - pad_right
    plot_top = y + pad_top
    plot_bottom = y + height - pad_bottom

    elements.append(svg_rect(x, y, width, height, fill="#ffffff", stroke="#d0d7de", stroke_width=1.0, rx=10))
    elements.append(
        svg_text(
            x + width / 2,
            y + 28,
            STRUCTURE_TITLES.get(structure_name, structure_name.replace("_", " ").title()),
            size=16,
            anchor="middle",
            weight="bold",
        )
    )

    sizes = sorted({row["n"] for row in rows})
    x_positions = {}
    if len(sizes) == 1:
        x_positions[sizes[0]] = (plot_left + plot_right) / 2
    else:
        for index, size in enumerate(sizes):
            ratio = index / (len(sizes) - 1)
            x_positions[size] = plot_left + ratio * (plot_right - plot_left)

    y_map = make_y_mapper(min_time, max_time, plot_bottom, plot_top)
    y_ticks = tick_values(min_time, max_time)

    for tick in y_ticks:
        tick_y = y_map(tick)
        elements.append(svg_line(plot_left, tick_y, plot_right, tick_y, stroke="#e5e7eb", width=1.0))
        elements.append(svg_text(plot_left - 10, tick_y + 4, format_time_tick(tick), size=10, fill="#4b5563", anchor="end"))

    for size in sizes:
        tick_x = x_positions[size]
        elements.append(svg_line(tick_x, plot_top, tick_x, plot_bottom, stroke="#f0f2f5", width=1.0))
        elements.append(svg_text(tick_x, plot_bottom + 20, size, size=10, fill="#4b5563", anchor="middle"))

    elements.append(svg_line(plot_left, plot_bottom, plot_right, plot_bottom, stroke="#374151", width=1.2))
    elements.append(svg_line(plot_left, plot_bottom, plot_left, plot_top, stroke="#374151", width=1.2))
    elements.append(svg_text((plot_left + plot_right) / 2, y + height - 12, "Matrix size n", size=11, fill="#111827", anchor="middle"))
    elements.append(svg_text(x + 18, (plot_top + plot_bottom) / 2, "time (ms, log)", size=11, fill="#111827"))

    method_rows = defaultdict(list)
    for row in rows:
        method_rows[row["method"]].append(row)

    unavailable_notes = []
    has_no_convergence = False

    for method in METHOD_ORDER:
        rows_for_method = sorted(method_rows.get(method, []), key=lambda item: item["n"])
        style = METHOD_STYLES[method]
        ok_points = []

        for row in rows_for_method:
            status = row["status"]
            time_ms = row["time_ms"]

            if math.isnan(time_ms) or time_ms <= 0:
                unavailable_notes.append(f"{method} @ n={row['n']}: {status}")
                continue

            px = x_positions[row["n"]]
            py = y_map(time_ms)
            ok_points.append((px, py))

            if status == "no convergence":
                has_no_convergence = True
                elements.append(svg_x_marker(px, py, 5.5, style["color"], width=2.2))

            elements.append(draw_marker(px, py, style["marker"], style["color"]))

        if len(ok_points) >= 2:
            elements.append(svg_polyline(ok_points, stroke=style["color"], width=2.2, dash=style["dash"]))

    if unavailable_notes:
        note_box_x = x + 12
        note_box_y = y + height - 88
        elements.append(svg_rect(note_box_x, note_box_y, width - 24, 64, fill="#fff8e1", stroke="#e0c97f", stroke_width=1.0, rx=8))
        elements.append(svg_text(note_box_x + 10, note_box_y + 18, "Unavailable cases:", size=10, weight="bold"))
        for index, note in enumerate(unavailable_notes[:2]):
            elements.append(svg_text(note_box_x + 10, note_box_y + 34 + 14 * index, note, size=9, fill="#5f370e"))

    if has_no_convergence:
        elements.append(svg_text(plot_right, plot_top - 10, "X = reached maxiter", size=9, fill="#374151", anchor="end"))

    return "".join(elements)


def render_legend(width):
    elements = []
    start_x = 135
    y = 90
    gap = 150

    elements.append(svg_text(width / 2, 28, "Computational Cost by Matrix Family", size=24, anchor="middle", weight="bold"))
    elements.append(
        svg_text(
            width / 2,
            54,
            "Solid lines are direct methods, dashed lines are iterative methods, and X markers indicate runs that hit maxiter without converging.",
            size=12,
            fill="#374151",
            anchor="middle",
        )
    )

    for index, method in enumerate(METHOD_ORDER):
        style = METHOD_STYLES[method]
        x = start_x + index * gap
        elements.append(svg_line(x, y, x + 36, y, stroke=style["color"], width=2.4, dash=style["dash"]))
        elements.append(draw_marker(x + 18, y, style["marker"], style["color"]))
        elements.append(svg_text(x + 46, y + 4, method, size=11))

    return "".join(elements)


def main():
    rows = load_rows()
    grouped = group_rows(rows)
    structure_names = list(grouped)

    finite_times = finite_time_values(rows)
    min_time = min(finite_times) * 0.8
    max_time = max(finite_times) * 1.25

    width = 1400
    height = 1020
    margin_x = 44
    top_area = 120
    gap_x = 26
    gap_y = 28
    subplot_width = (width - 2 * margin_x - gap_x) / 2
    subplot_height = (height - top_area - 60 - gap_y) / 2

    svg_parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        svg_rect(0, 0, width, height, fill="#f8fafc"),
        render_legend(width),
    ]

    for index, structure_name in enumerate(structure_names):
        row = index // 2
        col = index % 2
        x = margin_x + col * (subplot_width + gap_x)
        y = top_area + row * (subplot_height + gap_y)
        svg_parts.append(
            render_subplot(
                structure_name,
                grouped[structure_name],
                x,
                y,
                subplot_width,
                subplot_height,
                min_time,
                max_time,
            )
        )

    svg_parts.append("</svg>")
    OUTPUT_PATH.write_text("".join(svg_parts), encoding="utf-8")
    print(f"Plot saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
