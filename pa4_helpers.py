"""AI 500, Programming Assignment 4: the supplied code. The notebook imports this file."""
import base64
import gzip
import hashlib
import importlib.util
import math
import os
import re
import sys
import tempfile
import unicodedata
from pathlib import Path

from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
import numpy as np

__all__ = [
    "BLUE", "COLORS", "GRID", "INK", "MUTED", "ORANGE", "OUT", "PINK", "TEAL", "VIOLET", "assigned_pairs", "bean_sack",
    "bean_starts", "canonical_roll", "check_photo", "check_version", "digit_rows", "digit_wall", "direction_sweep", "grid_score",
    "half_steps", "hand_points", "kmeans_starts", "load_kmeans2d", "load_machines", "load_mnist", "load_pca2d", "load_photo",
    "load_shapes", "my_digit", "neighbour_agreement", "noise_cloud", "open_seal", "panel", "photo_pixels", "plot_angle_sweep",
    "plot_centroid_path", "plot_clusters", "plot_half_steps", "plot_map", "plot_pca_directions", "plot_recon_grid",
    "plot_variance", "random_starts", "reveal_faults", "roll_seed", "run_kmeans", "save_figure", "set_roll", "shape_truth",
    "stream", "ten_digits", "test_subset", "train_subset", "tsne_subset",
]

# -------------------------------------------------------------------- settings of the notebook

RELEASE = "v1.0"
FOLDER = Path(__file__).resolve().parent
DATA = FOLDER / "data"

INK = "#172B49"
MUTED = "#51647A"
BLUE = "#2764A5"
TEAL = "#087D75"
ORANGE = "#D17C29"
VIOLET = "#7652A6"
PINK = "#C2477F"
GRID = "#DFE6EE"
COLORS = [BLUE, ORANGE, TEAL, VIOLET, PINK, "#A58B14", "#6B4E3D", "#3FA7D6"]


def _check_packages():
    how = 'run this line in a cell of its own, then restart and run all:  %pip install numpy pandas "matplotlib>=3.7" "scikit-learn>=1.2" pillow'
    missing = [name for name in ["numpy", "pandas", "matplotlib", "sklearn", "PIL"] if importlib.util.find_spec(name) is None]
    if missing:
        raise ImportError(f"These packages are missing: {', '.join(missing)}; {how}")
    import sklearn
    if [int(part) for part in re.findall(r"\d+", sklearn.__version__)[:2]] < [1, 2]:
        raise ImportError(f"scikit-learn {sklearn.__version__} is too old; {how}")


def _settings():
    import pandas as pd
    np.set_printoptions(precision=4, suppress=True)
    pd.set_option("display.width", 160, "display.max_columns", 20, "display.max_colwidth", 60)
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10,
        "axes.titlesize": 11, "axes.titleweight": "bold",
        "axes.labelsize": 9.5, "axes.labelcolor": INK,
        "xtick.labelsize": 8.7, "ytick.labelsize": 8.7,
        "text.color": INK, "axes.edgecolor": "#AEBCCD",
        "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": False, "grid.color": GRID,
        "legend.frameon": False, "legend.fontsize": 8.3,
        "figure.facecolor": "white", "axes.facecolor": "white",
        "figure.dpi": 110, "pdf.fonttype": 42, "svg.fonttype": "none",
    })


def _output_folder():
    """The folder for figures and tables: outputs, or a temporary folder if that cannot be written."""
    out = Path("outputs")
    try:
        out.mkdir(exist_ok=True)
        (out / ".probe").write_text("x")
        (out / ".probe").unlink()
    except OSError:
        out = Path(tempfile.mkdtemp(prefix="pa4_outputs_"))
    return out


def check_version(tag):
    """Stop if the supplied code is of another release than the notebook."""
    if tag != RELEASE:
        raise RuntimeError(f"The supplied code in '{FOLDER}' is of release {RELEASE}, but this notebook needs {tag}: delete or rename the folder "
                           "pa4_files (on Kaggle: also remove an input that holds it) and run this cell again.")
    import sklearn
    print("Supplied code ready.")
    print("Python:", sys.version.split()[0], "\u00b7 numpy", np.__version__, "\u00b7 scikit-learn", sklearn.__version__)
    print("Figures and tables are saved in", OUT.resolve())


def panel(ax, letter, title, grid_axis="both"):
    ax.set_title(f"{letter}   {title}", loc="left", pad=10)
    ax.grid(True, axis=grid_axis, linewidth=.65, alpha=.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", length=0, pad=5)


# -------------------------------------------------------------------- data files

def _data_file(name, read):
    """Return read(file) for the file of this name in the folder data."""
    found = None
    try:
        path = next(p for p in sorted(DATA.rglob(name + "*")) if p.is_file())
        data = path.read_bytes()
        found = read(gzip.decompress(data) if data[:2] == b"\x1f\x8b" else data)
    except Exception:
        pass
    if found is None:
        raise RuntimeError(f"The data file {name} in '{DATA}' is missing or damaged: delete the folder pa4_files (on Kaggle: also remove an input "
                           "that holds it) and run the notebook again from the top.")
    return found


_MNIST_FILES = (
    ("train-images-idx3-ubyte", "6bbc9ace898e44ae57da46a324031adb"),
    ("train-labels-idx1-ubyte", "a25bea736e30d166cdddb491f175f624"),
    ("t10k-images-idx3-ubyte", "2646ac647ad5339dbf082846283269ea"),
    ("t10k-labels-idx1-ubyte", "27ae3e4e09519cfbb04c329615203637"))
_mnist = []


def _md5(data):
    try:
        return hashlib.md5(data, usedforsecurity=False).hexdigest()
    except TypeError:
        return hashlib.md5(data).hexdigest()


def mnist_arrays():
    """Training images, training labels, test images and test labels of MNIST, values 0 to 255."""
    if not _mnist:
        arrays = []
        for name, checksum in _MNIST_FILES:
            raw = _data_file(name, lambda data: data if _md5(data) == checksum else None)
            numbers = np.frombuffer(raw, dtype=np.uint8, offset=16 if "images" in name else 8)
            arrays.append(numbers.reshape(-1, 784) if "images" in name else numbers)
        _mnist.extend(arrays)
    return list(_mnist)


def load_mnist():
    """MNIST as dict(Xtr, ytr, Xte, yte): images (N, 784) with values 0 to 1, whole-number labels."""
    Xtr, ytr, Xte, yte = mnist_arrays()
    return dict(Xtr=Xtr.astype(np.float32) / 255.0, ytr=ytr.astype(np.int64),
                Xte=Xte.astype(np.float32) / 255.0, yte=yte.astype(np.int64))


# -------------------------------------------------------------------- the photo

INPUT_FOLDER = "/kaggle/input"
_MIN_PHOTO_SIDE = 16
_MIN_PHOTO_COLOURS = 32


def _core_eight_bits(im):
    if im.mode[0] not in "IF":
        return im
    from PIL import Image
    a = np.asarray(im, dtype=float)
    top = 65535.0 if im.mode.startswith("I;16") else 1.0 if im.mode == "F" and a.max() <= 1 else 255.0 if a.max() <= 255 else max(65535.0, a.max())
    return Image.fromarray(np.uint8(np.clip(a / top, 0, 1) * 255 + 0.5))


def _find_photo(path):
    """The place of the photo; Colab asks for it."""
    name = os.path.basename(path)
    for place in [path] + ([name, os.path.join("/content", name)] if name else []):
        if os.path.exists(place):
            return place
    for folder, _, names in os.walk(INPUT_FOLDER):
        if name in names:
            return os.path.join(folder, name)
    if "google.colab" in sys.modules and "KAGGLE_KERNEL_RUN_TYPE" not in os.environ:
        from google.colab import files
        print(f"'{name}' is not here yet: choose the photo.")
        for uploaded in files.upload() or {}:
            if uploaded != name:
                print(f"Now write PHOTO = '{uploaded}' above.")
            return uploaded
    raise FileNotFoundError(f"Photo not found: '{path}': upload it next to the notebook (on Colab: folder icon; on Kaggle: Add Input) and check "
                            "the file name.")


def load_photo(path, size=128):
    """A photo as a (size, size, 3) array of values 0 to 1, cropped to a square."""
    from PIL import Image, ImageOps, UnidentifiedImageError
    path = str(path)
    if path.lower().endswith((".heic", ".heif")):
        try:
            from pillow_heif import register_heif_opener
            register_heif_opener()
        except ImportError:
            raise ImportError("This photo is a HEIC file: convert it to JPG or PNG, or install pillow-heif and restart.")
    path = _find_photo(path)
    if os.path.isdir(path):
        raise ValueError(f"'{path}' is a folder, not a photo: write the name of one photo file.")
    try:
        im = Image.open(path)
        im = ImageOps.exif_transpose(im)
        if im.mode in ("RGBA", "LA", "PA") or "transparency" in im.info:
            im = Image.alpha_composite(Image.new("RGBA", im.size, (255, 255, 255, 255)), im.convert("RGBA"))
        im = _core_eight_bits(im).convert("RGB")
    except UnidentifiedImageError:
        raise ValueError(f"'{path}' is not an image file that can be read: use a JPG or PNG photo.")
    except Image.DecompressionBombError:
        raise ValueError(f"'{path}' has too many pixels: use a smaller copy (about 4000 pixels wide).")
    except (OSError, SyntaxError) as e:
        raise ValueError(f"'{path}' is damaged or incomplete ({e}): upload the photo again.") from None
    w, h = im.size
    s = min(w, h)
    if s < _MIN_PHOTO_SIDE:
        raise ValueError(f"'{path}' is too small ({w} x {h} pixels): its shorter side needs at least {_MIN_PHOTO_SIDE} pixels.")
    left, top = (w - s) // 2, (h - s) // 2
    im = im.crop((left, top, left + s, top + s)).resize((size, size), Image.LANCZOS)
    return np.asarray(im, dtype=np.float32) / 255.0


def check_photo(img, name="The photo"):
    """Stop if a photo is almost one flat colour."""
    n = len(np.unique(np.round(np.asarray(img).reshape(-1, 3) * 255), axis=0))
    if n < _MIN_PHOTO_COLOURS:
        raise ValueError(f"{name} has only {n} different colour{'s' if n > 1 else ''}, but the task needs at least {_MIN_PHOTO_COLOURS}.")


def photo_pixels(img):
    """The pixels of an (H, W, 3) image as an (H*W, 3) array."""
    img = np.asarray(img)
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"expected an (H, W, 3) colour image, got shape {img.shape}")
    return img.reshape(-1, 3).astype(np.float64)


# -------------------------------------------------------------------- running and scoring

def run_kmeans(X, C0, assign, update, objective, max_iter=500):
    """Repeat your three functions; returns (C, z, history, path), with the objective per iteration and the centroids per iteration."""
    C = np.asarray(C0, dtype=float).copy()
    z = np.asarray(assign(X, C))
    history = [float(objective(X, z, C))]
    path = [C.copy()]
    for _ in range(max_iter):
        C_new = np.asarray(update(X, z, C), dtype=float)
        history.append(float(objective(X, z, C_new)))
        path.append(C_new.copy())
        z_new = np.asarray(assign(X, C_new))
        C = C_new
        if np.array_equal(z_new, z):
            break
        z = z_new
    else:
        print(f"run_kmeans: stopped at max_iter={max_iter}; these centroids are not final.")
    return C, z, history, path


def half_steps(X, path, assign, objective):
    """The objective after every half step of a finished run."""
    values = []
    for before, after in zip(path[:-1], path[1:]):
        z = np.asarray(assign(X, before))
        values += [float(objective(X, z, before)), float(objective(X, z, after))]
    return values


def direction_sweep(X, mean, V, project, reconstruct, mse, n=180):
    """(angles, errors, pc1): the error of a line at every angle, and the angle of the first row of V."""
    angles = np.arange(n) * 180.0 / n
    errors = []
    for a in np.deg2rad(angles):
        line = np.array([[np.cos(a), np.sin(a)]])
        errors.append(float(mse(X, reconstruct(project(X, mean, line, 1), mean, line))))
    first = np.asarray(V, dtype=float)[0]
    return angles, np.array(errors), float(np.rad2deg(np.arctan2(first[1], first[0])) % 180.0)


def neighbour_agreement(Z, y, k=10):
    """Average share of a point's k nearest neighbours on the map Z with the same label."""
    from sklearn.neighbors import NearestNeighbors
    Z, y = np.asarray(Z, dtype=float), np.asarray(y)
    if Z.ndim != 2 or y.shape != (len(Z),) or not 1 <= k < len(Z):
        raise ValueError(f"neighbour_agreement needs one label per map point and k below {len(Z)}")
    near = NearestNeighbors(n_neighbors=k).fit(Z).kneighbors(return_distance=False)
    return float((y[near] == y[:, None]).mean())


def grid_score(pred, outcome):
    """Print and return how many predictions equal the outcomes."""
    if set(pred) != set(outcome) or any(not isinstance(v, (bool, np.bool_)) for v in pred.values()):
        raise ValueError("every (shape, algorithm) pair needs your prediction: True or False")
    wrong = [key for key in outcome if bool(pred[key]) != bool(outcome[key])]
    print(f"You predicted {len(outcome) - len(wrong)} of {len(outcome)}.")
    for shape, algorithm in wrong:
        print(f"  surprise: {algorithm} on {shape} {'found' if outcome[shape, algorithm] else 'did not find'} the planted groups")
    return len(outcome) - len(wrong)


# -------------------------------------------------------------------- plots; ax= draws into a panel of a figure

_GROUPS = [BLUE, ORANGE, TEAL, VIOLET, "#B33A5B", "#6BA5D7", "#8A6D3B", MUTED]
_DIGITS = plt.get_cmap("tab10")


def _axes(ax, figsize):
    if ax is None:
        _, ax = plt.subplots(figsize=figsize, constrained_layout=True)
    return ax.figure, ax


def _style(ax, title, xlabel=None, ylabel=None):
    ax.set_title(title, loc="left", pad=14)
    ax.set(xlabel=xlabel or "", ylabel=ylabel or "")
    ax.grid(True, color=GRID, linewidth=.65, alpha=.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=5)


def _below(ax, columns, handles=None):
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, -.13), ncol=columns, frameon=False, fontsize=8.3)


def _group_colour(j):
    return MUTED if j < 0 else _GROUPS[int(j) % len(_GROUPS)]


def plot_clusters(X, z, C=None, ax=None, title="Clusters", legend=True):
    """Points coloured by cluster, with the centroids C as stars."""
    fig, ax = _axes(ax, (5.6, 4.8))
    X, z = np.asarray(X), np.asarray(z)
    for j in np.unique(z):
        m = z == j
        ax.scatter(X[m, 0], X[m, 1], s=16, color=_group_colour(j), alpha=.75, linewidths=1 if j < 0 else 0, marker="x" if j < 0 else "o",
                   label=f"noise ({m.sum()})" if j < 0 else f"cluster {j} ({m.sum()})")
    if C is not None:
        for j, c in enumerate(np.asarray(C)):
            ax.scatter(*c, marker="*", s=260, color=_group_colour(j), edgecolor=INK, linewidth=1.2, zorder=5)
    ax.set_aspect("equal", adjustable="datalim")
    _style(ax, title)
    if legend:
        _below(ax, 3)
    return fig


def plot_centroid_path(X, path, z=None, ax=None, title="Centroid paths"):
    """The path of every centroid: squares are starts, stars are ends."""
    fig, ax = _axes(ax, (5.6, 4.8))
    X, P = np.asarray(X), np.asarray(path)
    ax.scatter(X[:, 0], X[:, 1], s=12, linewidths=0, alpha=.35, color=MUTED if z is None else [_group_colour(j) for j in z])
    for j in range(P.shape[1]):
        ax.plot(P[:, j, 0], P[:, j, 1], "-o", color=_group_colour(j), markersize=4.5, linewidth=1.8, markeredgecolor=INK, markeredgewidth=.5)
        ax.scatter(*P[0, j], marker="s", s=70, facecolor="white", edgecolor=_group_colour(j), linewidth=2, zorder=6)
        ax.scatter(*P[-1, j], marker="*", s=260, color=_group_colour(j), edgecolor=INK, linewidth=1.2, zorder=7)
    ax.set_aspect("equal", adjustable="datalim")
    _style(ax, title)
    _below(ax, 2, [Line2D([], [], linestyle="", marker="s", markerfacecolor="white", markeredgecolor=INK, markersize=7, label="start"),
                   Line2D([], [], linestyle="", marker="*", markerfacecolor=MUTED, markeredgecolor=INK, markersize=13,
                          label=f"after {len(P) - 1} iterations")])
    return fig


def plot_half_steps(values, ax=None, title="Objective after every half step"):
    """The numbers from half_steps."""
    fig, ax = _axes(ax, (5.6, 4.2))
    at = (1 + np.arange(len(values))) / 2
    ax.plot(at, values, "-", color="#AEBCCD", linewidth=1.5, zorder=1)
    ax.plot(at[::2], values[::2], "o", color=BLUE, markersize=7, label="after the assignment")
    ax.plot(at[1::2], values[1::2], "s", color=ORANGE, markersize=6, label="after the centroid update")
    _style(ax, title, "iteration", "sum of squared distances")
    ax.legend()
    return fig


def plot_pca_directions(X, mean, V, var=None, Xhat=None, ax=None, title="Two principal directions"):
    """Points, their mean, the two directions in the rows of V, and the reconstructed points Xhat."""
    fig, ax = _axes(ax, (5.6, 4.8))
    X, mean = np.asarray(X), np.asarray(mean)
    lengths = np.full(2, 0.25 * np.ptp(X, axis=0).max()) if var is None else 2 * np.sqrt(np.asarray(var, dtype=float))
    ax.scatter(X[:, 0], X[:, 1], s=14, color=BLUE, alpha=.45, linewidths=0, label="points")
    if Xhat is not None:
        for a, b in zip(X, Xhat):
            ax.plot([a[0], b[0]], [a[1], b[1]], color="#AEBCCD", linewidth=.6, zorder=1)
        ax.scatter(Xhat[:, 0], Xhat[:, 1], s=12, color=ORANGE, linewidths=0, label="reconstructed points", zorder=4)
    for i, colour in enumerate([INK, TEAL]):
        d = np.asarray(V)[i] * lengths[i]
        ax.annotate("", xy=mean + d, xytext=mean, arrowprops=dict(arrowstyle="-|>", color=colour, linewidth=2.2), zorder=6)
        ax.annotate(f"PC{i + 1}", mean + d, xytext=16 * d / np.hypot(*d), textcoords="offset points", ha="center", va="center",
                    color=colour, fontweight="bold", zorder=7, bbox=dict(facecolor="white", edgecolor="none", alpha=.8, pad=1))
    ax.scatter(*mean, marker="X", s=80, color=VIOLET, edgecolor="white", zorder=7, label="mean")
    ax.set_aspect("equal", adjustable="datalim")
    _style(ax, title)
    _below(ax, 3)
    return fig


def plot_angle_sweep(angles, errors, pc1, guess=None, ax=None, title="Error left by every line through the mean"):
    """The errors from direction_sweep, with PC1 and the guess marked."""
    fig, ax = _axes(ax, (5.6, 4.2))
    ax.plot(angles, errors, color=BLUE, linewidth=2.2)
    ax.axvline(pc1, color=ORANGE, linestyle="--", linewidth=1.8, label=f"your PC1: {pc1:.1f} degrees")
    if guess is not None:
        ax.axvline(guess % 180, color=VIOLET, linestyle=":", linewidth=2.2, label=f"your guess: {guess:g} degrees")
    ax.set(xlim=(0, 180), ylim=(0, 1.08 * np.max(errors)), xticks=range(0, 181, 30))
    _style(ax, title, "angle of the line (degrees)", "mean squared error")
    _below(ax, 2)
    ax.get_legend().set_bbox_to_anchor((.5, -.2))
    return fig


def plot_recon_grid(rows, row_labels=None, shape=(28, 28), suptitle=None, size=1.0):
    """One labelled row of images per entry of rows."""
    fig, axes = plt.subplots(len(rows), len(rows[0]), figsize=(size * len(rows[0]) + 1.2, size * len(rows) + .4 * (suptitle is not None)),
                             squeeze=False, constrained_layout=True)
    for i, row in enumerate(rows):
        for ax, im in zip(axes[i], row):
            ax.imshow(np.asarray(im).reshape(shape), cmap="gray_r", vmin=0, vmax=1)
            ax.set(xticks=[], yticks=[])
            for s in ax.spines.values():
                s.set_visible(False)
        if row_labels is not None:
            axes[i, 0].set_ylabel(row_labels[i], rotation=0, ha="right", va="center", labelpad=8)
    if suptitle:
        fig.suptitle(suptitle, fontsize=11, fontweight="semibold", color=INK)
    return fig


def digit_wall(images, title, ax=None, ncols=10):
    """Digit images side by side in one panel."""
    images = np.asarray(images, dtype=float).reshape(-1, 28, 28)
    nrows = -(-len(images) // ncols)
    wall = np.zeros((30 * nrows, 30 * ncols))
    for i, im in enumerate(images):
        r, c = 30 * (i // ncols) + 1, 30 * (i % ncols) + 1
        wall[r:r + 28, c:c + 28] = im
    fig, ax = _axes(ax, (.8 * ncols, .8 * nrows + .5))
    ax.imshow(wall, cmap="gray_r", vmin=0, vmax=1)
    ax.axis("off")
    ax.set_title(title, loc="left", pad=8)
    return fig


def plot_variance(var, thresholds=(0.9,), ax=None, title="Variance explained by the first m components"):
    """Cumulative share of the variance against the number of components."""
    fig, ax = _axes(ax, (5.6, 4.2))
    var = np.asarray(var, dtype=float)
    ax.plot(range(1, len(var) + 1), np.cumsum(var) / var.sum(), color=BLUE, linewidth=2.2)
    for t in thresholds:
        ax.axhline(t, color=ORANGE, linestyle="--", linewidth=1.3)
        ax.annotate(f"{t:.0%}", (len(var), t), xytext=(0, -12), textcoords="offset points", ha="right", color=ORANGE)
    ax.set_ylim(0, 1.02)
    _style(ax, title, "number of components m", "share of the variance")
    return fig


def plot_map(Z, y=None, ax=None, title="Map", xlabel="", ylabel="", legend=True):
    """A two-dimensional map of digits, one colour per digit."""
    fig, ax = _axes(ax, (5.8, 4.8))
    Z = np.asarray(Z)
    ax.scatter(Z[:, 0], Z[:, 1], s=8, alpha=.7, linewidths=0, color=BLUE if y is None else _DIGITS(np.asarray(y)))
    ax.set_aspect("equal", adjustable="datalim")
    _style(ax, title, xlabel, ylabel)
    if y is not None and legend:
        handles = [Line2D([], [], marker="o", linestyle="", markersize=6, color=_DIGITS(d), label=str(d)) for d in range(10)]
        ax.legend(handles=handles, title="digit", loc="center left", bbox_to_anchor=(1.0, .5), frameon=False)
    return fig


# -------------------------------------------------------------------- the roll number selects the data

VERSION = "PA4-2026F"
SALT = 0

_active = _code = None


def plain_dashes(roll):
    """Replace long dashes by ordinary ones."""
    if not isinstance(roll, str):
        return roll
    return re.sub("[\u00ad\u2010-\u2015\u2043\u2212\ufe58\ufe63\uff0d]", "-", roll)


def canonical_roll(roll):
    """The roll number as eight digits YYDDNNNN."""
    expected = "A roll number looks like 20YY-DD-NNNN or YYDDNNNN"
    ask = "if yours is different, ask the instructor."
    if isinstance(roll, (bool, np.bool_)) or not isinstance(roll, (int, np.integer, str)):
        raise TypeError(f"{expected}, as a number or in quotes, not {type(roll).__name__}; {ask}")
    if not isinstance(roll, str) and roll < 0:
        raise ValueError(f"{expected}, not {roll}; {ask}")
    text = ""
    for ch in unicodedata.normalize("NFKC", str(plain_dashes(roll))):
        if ch.isspace() or ch in "-_/." or unicodedata.category(ch) == "Cf":
            continue
        text += str(unicodedata.decimal(ch)) if unicodedata.category(ch) == "Nd" else ch
    if re.fullmatch("202[0-9]{7}", text):
        return text[2:]
    if re.fullmatch("2[1-9][0-9]{6}", text):
        return text
    if text == _active:
        return text
    raise ValueError(f"{expected}, not {roll!r}; {ask}")


def _digest(component, text):
    version = f"{VERSION}.{SALT}" if SALT else VERSION
    return hashlib.sha256(f"{version}|{component}|{text}".encode("ascii")).digest()


def _random_state(digest):
    return np.random.RandomState(np.frombuffer(digest, dtype=">u4").astype(np.uint32))


def set_roll(roll, again):
    """Choose the roll number (typed twice); prints and returns the variant code."""
    global _active, _code
    first, second = canonical_roll(roll), canonical_roll(again)
    if first != second:
        raise ValueError(f"ROLL and ROLL_AGAIN do not match: {first} and {second}.")
    if _active is not None and _active != first:
        print(f"WARNING: the roll number changed from {_active} to {first}: restart the kernel and run every cell again.")
    _active, _code = first, base64.b32encode(_digest("code", first)[:5]).decode()
    print(f"Your roll number is {first}. Check it.   Variant code: {_code}")
    return _code


def _check_active(roll):
    c = canonical_roll(roll)
    if _active is None:
        raise RuntimeError("no roll number chosen yet: run the cell with set_roll(ROLL, ROLL_AGAIN) first")
    if c != _active:
        raise RuntimeError(f"this call uses roll {c}, but set_roll chose {_active}: use ROLL everywhere.")
    return c


def stream(roll, component):
    """The random numbers of this roll for one named part."""
    return _random_state(_digest(component, _check_active(roll)))


def roll_seed(roll):
    """A whole-number seed made from the roll number."""
    return int.from_bytes(_digest("seed", _check_active(roll))[:4], "big") >> 1


def save_figure(fig, name):
    """PNG, PDF and SVG, with your roll number and variant code in the corner."""
    if _active is None:
        raise RuntimeError("no roll number chosen yet: run the cell with set_roll(ROLL, ROLL_AGAIN) first")
    fig.text(.995, -.01, f"{_active}, {_code}", ha="right", va="top", fontsize=6.5, color="#9AA7B5")
    for kind in ["png", "pdf", "svg"]:
        fig.savefig(OUT / f"{name}.{kind}", dpi=200, facecolor="white", bbox_inches="tight")
    plt.show()


# -------------------------------------------------------------------- the data of the roll number

_tables = {}


def _candidate(c):
    """Candidate data set c: 600 points, C0, three sets of starting rows."""
    rs = _random_state(hashlib.sha256(f"{VERSION}|kmeans-base|{c}".encode("ascii")).digest())

    def between(a, b):
        return a + (b - a) * rs.random_sample()

    apart, angle = between(2.4, 3.6), between(0.0, np.pi)
    s1, s2, s3 = between(0.6, 0.9), between(0.6, 0.9), between(1.0, 1.5)
    far, up = between(6.0, 9.0), between(-1.5, 1.5)
    n1, n2 = int(rs.randint(110, 190, dtype=np.int64)), int(rs.randint(110, 190, dtype=np.int64))
    dx, dy = apart / 2 * np.cos(angle), apart / 2 * np.sin(angle)
    groups = [(-dx, -dy, s1, n1), (dx, dy, s2, n2), (far, up, s3, 600 - n1 - n2)]
    X = np.vstack([np.column_stack([x + s * rs.randn(n), y + s * rs.randn(n)]) for x, y, s, n in groups])
    starts = [rs.permutation(600)[:3].astype(np.int64) for _ in range(3)]
    C0 = np.vstack([8.0 * rs.random_sample((2, 2)) - 4.0,
                    [[far, up]] + 6.0 * rs.random_sample((1, 2)) - 3.0])
    return np.round(X, 6), np.round(C0, 6), starts


# One bit per candidate data set: used or not used.
CANDIDATES = 17408
_PASSED_B64 = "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"


def _passed():
    """The numbers of the usable candidates."""
    if "passed" not in _tables:
        bits = np.unpackbits(np.frombuffer(base64.b64decode(_PASSED_B64), dtype=np.uint8), count=CANDIDATES)
        _tables["passed"] = np.flatnonzero(bits).astype(np.int64)
    return _tables["passed"]


def _base_index(canonical):
    """The candidate of this roll; any 4,273 consecutive rolls get different ones."""
    passed = _passed()
    P = len(passed) - SALT
    a, b = 1144, 3467
    while math.gcd(a, P) != 1:
        a += 1
    return int(passed[(a * (int(canonical) - 20000000) + b) % P])


def _kmeans_variant(roll):
    X, C0, starts = _candidate(_base_index(_check_active(roll)))
    rs = stream(roll, "kmeans-transform")
    a = 2 * np.pi * rs.random_sample()
    flip = 1.0 if rs.random_sample() < 0.5 else -1.0
    scale = 0.8 + 0.45 * rs.random_sample()
    sx, sy = 10 * rs.random_sample(2) - 5

    def move(P):
        x, y = P[:, 0], flip * P[:, 1]
        return np.round(np.column_stack([scale * (np.cos(a) * x - np.sin(a) * y) + sx,
                                         scale * (np.sin(a) * x + np.cos(a) * y) + sy]), 6)
    X = move(X)
    return X, move(C0), [X[rows].copy() for rows in starts]


def load_kmeans2d(roll):
    """The 600 points and the centroids C0 of Task 1.1."""
    X, C0, _ = _kmeans_variant(roll)
    return X, C0


def kmeans_starts(roll):
    """The three starts of Task 1.2: three rows of X each."""
    return _kmeans_variant(roll)[2]


def random_starts(X, k, roll):
    """Three sets of k starting centroids: random rows of X."""
    X = np.asarray(X, dtype=float)
    if not 1 <= k <= len(X):
        raise ValueError(f"k must be between 1 and the number of points ({len(X)})")
    rs = stream(roll, f"starts-{int(k)}")
    return [_distinct_rows(X, k, rs) for _ in range(3)]


def _distinct_rows(X, k, rs):
    """k rows of X with different values, in random order."""
    rows, seen, spare = [], set(), []
    for i in rs.permutation(len(X)):
        key = X[i].tobytes()
        (spare if key in seen else rows).append(i)
        seen.add(key)
        if len(rows) == k:
            break
    return X[(rows + spare)[:k]].copy()


def load_pca2d(roll):
    """The 200 points of Task 3.1."""
    rs = stream(roll, "pca2d")

    def between(a, b):
        return a + (b - a) * rs.random_sample()

    width, ratio = between(1.5, 3.5), between(3.3, 4.6)
    angle = np.deg2rad(between(16, 74) + 90 * rs.randint(0, 2, dtype=np.int64))
    aside = np.deg2rad(between(32, 90) * (1 if rs.random_sample() < 0.5 else -1) + 180 * rs.randint(0, 2, dtype=np.int64))
    distance = width * between(2.2, 3.2)
    u, v = rs.randn(200), rs.randn(200)
    u, v = (u - u.mean()) / u.std(), (v - v.mean()) / v.std()
    u, v = width * u, width / ratio * v
    x = np.cos(angle) * u - np.sin(angle) * v + distance * np.cos(angle + aside)
    y = np.sin(angle) * u + np.cos(angle) * v + distance * np.sin(angle + aside)
    return np.round(np.column_stack([x, y]), 6)


DIGIT_POOL = 200


def _digit_table():
    """For each digit, the 200 test images closest to the average training image."""
    if "digits" not in _tables:
        pixels, labels, test_pixels, test_labels = mnist_arrays()
        rows = []
        for digit in range(10):
            S, m = np.zeros(784, dtype=np.int64), 0
            for i in np.flatnonzero(labels == digit):
                S, m = S + pixels[i], m + 1
            own, far = np.flatnonzero(test_labels == digit), []
            for i in own:
                v = m * test_pixels[i].astype(np.int64) - S
                far.append(int(np.dot(v, v)))
            closest = np.argsort(np.array(far, dtype=np.int64), kind="stable")[:DIGIT_POOL]
            rows.append(np.sort(own[closest]))
        _tables["digits"] = np.array(rows, dtype=np.int64)
    return _tables["digits"]


def ten_digits(roll):
    """Ten test images, one per class, from the 200 clearest of each class."""
    pool = _digit_table()
    picks = stream(roll, "ten-digits").randint(0, DIGIT_POOL, size=10, dtype=np.int64)
    return tuple(int(pool[d, picks[d]]) for d in range(10))


def test_subset(roll):
    """The sorted row numbers of 5,000 test images."""
    return np.sort(stream(roll, "test-subset").permutation(10000)[:5000]).astype(np.int64)


_PAIR_LISTS = (((0, 1), (0, 4), (0, 7), (0, 9), (1, 4), (1, 5), (1, 6), (1, 8), (1, 9), (3, 4)),
               ((2, 3), (2, 5), (2, 8), (3, 8), (4, 7), (4, 9), (5, 6), (5, 8), (6, 8), (7, 9)))


def assigned_pairs(roll):
    """The two digit pairs of Question 3b, in no particular order."""
    rs = stream(roll, "pairs")
    first, second = (pairs[rs.randint(0, 10, dtype=np.int64)] for pairs in _PAIR_LISTS)
    return (first, second) if rs.random_sample() < 0.5 else (second, first)


def train_subset(roll):
    """The sorted row numbers of 10,000 training images."""
    return np.sort(stream(roll, "train-subset").permutation(60000)[:10000]).astype(np.int64)


def tsne_subset(roll):
    """The sorted row numbers of 1,500 images of test_subset."""
    return np.sort(stream(roll, "tsne-subset").permutation(test_subset(roll))[:1500]).astype(np.int64)


def noise_cloud(roll):
    """500 points of pure noise with 50 coordinates."""
    return np.round(stream(roll, "noise").randn(500, 50), 6)


def my_digit(roll):
    """The digit of Task 4.2."""
    return int(stream(roll, "my-digit").randint(0, 10, dtype=np.int64))


def digit_rows(roll, ytr):
    """The sorted row numbers of 1,000 training images of my_digit; ytr: all training labels."""
    ytr = np.asarray(ytr)
    if ytr.shape != (60000,):
        raise ValueError(f"digit_rows needs the 60,000 training labels, got shape {ytr.shape}")
    return np.sort(stream(roll, "digit-rows").permutation(np.flatnonzero(ytr == my_digit(roll)))[:1000]).astype(np.int64)


_HAND_OFFSETS = np.array([(1, 0), (0, 1), (1, 1), (1, -1), (2, 1), (1, 2), (2, -1), (1, -2)], dtype=np.int64)


def hand_points(roll):
    """The six points of Task 2.1 and their clusters, (X, z)."""
    rs = stream(roll, "hand")
    while True:
        C = rs.randint(-6, 10, (3, 2), dtype=np.int64)
        o = _HAND_OFFSETS[rs.permutation(8)[:3]]
        between = [math.dist(C[i], C[j]) for i, j in ((0, 1), (0, 2), (1, 2))]
        lengths = {math.hypot(*v) for v in o}
        X = np.stack([C + o, C - o], axis=1).reshape(6, 2).astype(np.int64)
        if all(5 <= d <= 13 for d in between) and len(set(between)) == 3 and len(lengths) == 3:
            return X, np.array([0, 0, 1, 1, 2, 2], dtype=np.int64)


BEAN_VARIETIES = ("BARBUNYA", "BOMBAY", "CALI", "DERMASON", "HOROZ", "SEKER", "SIRA")
BEAN_FEATURES = ("Area", "Perimeter", "MajorAxisLength", "MinorAxisLength", "AspectRatio", "Eccentricity", "ConvexArea", "EquivDiameter",
                 "Extent", "Solidity", "Roundness", "Compactness", "ShapeFactor1", "ShapeFactor2", "ShapeFactor3", "ShapeFactor4")
BEANS_PER_VARIETY = 522
_SACKS = ("BARBUNYA SEKER SIRA", "CALI HOROZ SIRA", "BOMBAY HOROZ SIRA", "BARBUNYA BOMBAY HOROZ", "CALI SEKER SIRA",
          "BARBUNYA HOROZ SEKER SIRA", "CALI HOROZ SEKER SIRA", "BOMBAY HOROZ SEKER SIRA", "BARBUNYA BOMBAY HOROZ SEKER",
          "BOMBAY CALI SEKER SIRA", "BARBUNYA DERMASON HOROZ SEKER",
          "BARBUNYA BOMBAY DERMASON HOROZ SEKER", "BARBUNYA BOMBAY HOROZ SEKER SIRA")
_POOL_SHA256 = "1a76f14d0f27c6d00716866b25e648d33e0c83efdc6af25d76b532494f694626"


def _bean_pool(data):
    """522 beans of every variety as bytes; None if the file is not the Dry Bean data."""
    rows, varieties = [], []
    for line in data.decode("utf-8-sig", "replace").splitlines():
        fields = line.split(",")
        if len(fields) == 17:
            try:
                numbers = [float(x) for x in fields[:16]]
                rows.append([round(x, 10 - len(str(int(x)))) for x in numbers])
                varieties.append(fields[16].strip().upper())
            except (ValueError, OverflowError):
                continue
    if len(rows) != 13611 or set(varieties) != set(BEAN_VARIETIES):
        return None
    X, y, rs = np.array(rows), np.array(varieties), np.random.RandomState(0)
    kept = [np.flatnonzero(y == v)[rs.permutation(varieties.count(v))[:BEANS_PER_VARIETY]] for v in BEAN_VARIETIES]
    labels = [np.full(len(k), i, dtype=np.uint8) for i, k in enumerate(kept)]
    pool = X[np.concatenate(kept)].T.astype("<f4").tobytes() + np.concatenate(labels).tobytes()
    return pool if hashlib.sha256(pool).hexdigest() == _POOL_SHA256 else None


def _beans():
    """The beans as {variety: (522, 16) measurements}."""
    if "beans" not in _tables:
        pool = _data_file("dry_bean_data.csv", _bean_pool)
        n = len(BEAN_VARIETIES) * BEANS_PER_VARIETY
        X = np.frombuffer(pool[:n * 16 * 4], dtype="<f4").reshape(16, n).T.astype(np.float64)
        y = np.frombuffer(pool[n * 16 * 4:], dtype=np.uint8)
        _tables["beans"] = {name: X[y == i] for i, name in enumerate(BEAN_VARIETIES)}
    return _tables["beans"]


def _sack(roll):
    rs = stream(roll, "bean-sack")
    names = _SACKS[rs.randint(0, len(_SACKS), dtype=np.int64)].split()
    each = 480 // len(names)
    X = np.vstack([_beans()[v][rs.permutation(BEANS_PER_VARIETY)[:each]] for v in names])
    order = rs.permutation(480)
    return X[order], np.repeat(names, each)[order]


def bean_sack(roll):
    """The 480 x 16 measurements and the names of the 16 columns."""
    return _sack(roll)[0], list(BEAN_FEATURES)


def open_seal(roll, k_hat):
    """The variety of every bean."""
    if isinstance(k_hat, (bool, np.bool_)) or not isinstance(k_hat, (int, np.integer)) or not 2 <= k_hat <= 8:
        raise ValueError(f"choose your number of varieties first: K_HAT must be a whole number from 2 to 8, got {k_hat!r}")
    return _sack(roll)[1]


def bean_starts(X, k, roll):
    """Twenty sets of k starting centroids: random rows of X."""
    X = np.asarray(X, dtype=float)
    if not 1 <= k <= len(X):
        raise ValueError(f"k must be between 1 and the number of beans ({len(X)})")
    rs = stream(roll, f"bean-starts-{int(k)}")
    return [_distinct_rows(X, k, rs) for _ in range(20)]


def _turn(X, angle):
    """The points of X rotated about the origin."""
    c, s = np.cos(angle), np.sin(angle)
    return np.column_stack([c * X[:, 0] - s * X[:, 1], s * X[:, 0] + c * X[:, 1]])


def _shape(roll, name):
    """(points, planted groups, k) of one shape; -1 marks a planted outlier."""
    rs = stream(roll, f"shape-{name}")

    def between(a, b, size=None):
        return a + (b - a) * rs.random_sample(size)

    def three_groups(radius, each, sd):
        angles = between(0, 2 * np.pi) + 2 * np.pi / 3 * np.arange(3) + between(-.15, .15, 3)
        centres = radius * np.column_stack([np.cos(angles), np.sin(angles)])
        return np.repeat(centres, each, axis=0) + sd * rs.randn(3 * each, 2)

    if name == "moons":
        t, u = np.pi * rs.random_sample(180), np.pi * rs.random_sample(180)
        X = 5 * np.vstack([np.column_stack([np.cos(t), np.sin(t)]), np.column_stack([1 - np.cos(u), .5 - np.sin(u)])])
        X, y = X + between(.22, .30) * rs.randn(360, 2), np.repeat([0, 1], 180).astype(np.int64)
    elif name == "blobs":
        X, y = three_groups(4.5 / np.sqrt(3), 120, 1.0), np.repeat([0, 1, 2], 120).astype(np.int64)
    else:
        X, angle = three_groups(4.2, 116, 0.8), between(0, 2 * np.pi)
        far = between(45, 60, 4)[:, None] * [[np.cos(angle), np.sin(angle)]] + 1.2 * rs.randn(4, 2)
        X, y = np.vstack([X, far]), np.repeat([0, 1, 2, -1], [116, 116, 116, 4]).astype(np.int64)
    X = _turn(X, between(0, 2 * np.pi)) + between(-3, 3, 2)
    return np.round(X, 6), y, 2 if name == "moons" else 3


def load_shapes(roll):
    """The shapes of Task 2.4: {name: (points, number of groups)}."""
    return {name: _shape(roll, name)[::2] for name in ("blobs", "moons", "outliers")}


def shape_truth(roll):
    """The planted group of every point of every shape; -1 marks a planted outlier."""
    return {name: _shape(roll, name)[1] for name in ("blobs", "moons", "outliers")}


def _machines(roll):
    """(300 readings, 'n' / 'l' / 'q' for a normal, loud or quiet one)."""
    rs, long, short = stream(roll, "machines"), 2.2, 0.45
    tilt = np.deg2rad(35 + 20 * rs.random_sample()) * (1 if rs.random_sample() < 0.5 else -1)
    normal = rs.randn(294, 2) * [long, short]
    side = np.where(rs.random_sample(3) < 0.5, -1, 1)
    loud = np.column_stack([side * (4.2 + 0.8 * rs.random_sample(3)) * long, short * rs.randn(3)])
    side = np.array([1, -1, 1 if rs.random_sample() < 0.5 else -1])
    quiet = np.column_stack([(1.6 * rs.random_sample(3) - 0.8) * long, side * (5 + rs.random_sample(3)) * short])
    X = _turn(np.vstack([normal, loud, quiet]), tilt) + 20 * rs.random_sample(2)
    order = rs.permutation(300)
    return np.round(X[order], 6), np.repeat(["n", "l", "q"], [294, 3, 3])[order]


def load_machines(roll):
    """The 300 pump readings: pressure and flow."""
    return _machines(roll)[0]


def reveal_faults(roll):
    """The rows of the planted faults: {'loud': [...], 'quiet': [...]}."""
    kind = _machines(roll)[1]
    return {"loud": np.flatnonzero(kind == "l").tolist(), "quiet": np.flatnonzero(kind == "q").tolist()}


# -------------------------------------------------------------------- when the notebook imports this file

_check_packages()
_settings()
OUT = _output_folder()
