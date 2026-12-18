"""common.py — 論文図表の共通処理（config・出力先・スタイル・保存）。

投稿用（英語版）の図（環境変数 MENINGIOMA_SFT_FIGS=submission、figs.SUBMISSION）では、panel / panel_fig と panel_case がパネル記号を
大文字にし、spell が英国式の綴りを米国式にし、wording が図の中の語を本文の語にし（補正なしの表示名は CONDITION_LABELS などを
utils/display.py の CONDITION_LABELS_SUBMISSION に差し替える）、save が fig_en/ に PNG、submission/fig/ に投稿の形式（TIFF / EPS / PDF）を書く。
既定（未設定）の出力は変わらない。
"""
from __future__ import annotations

import io
import logging
import re
from contextlib import contextmanager
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.text import Text

from figs import SUBMISSION, stem
from utils.display import (CONDITION_COLORS, CONDITION_LABELS, CONDITION_LABELS_JA, CONDITION_LABELS_SHORT,  # noqa: F401
                           CONDITION_LABELS_SUBMISSION, CONDITION_ORDER, CONDITION_TITLES, CONDITIONS_CORE, CONDITIONS_FIG3,
                           CONDITIONS_FULL, CONDITIONS_SUPP, SITE_LABELS, order_conditions)
from utils.loader import load_config, paper_dir, paper_root  # noqa: F401  paper_dir / paper_root の定義は utils/loader.py の 1 か所

if SUBMISSION:   # 投稿用（英語版）: 補正なしの表示名を本文に揃える（utils/display.py の CONDITION_LABELS_SUBMISSION）
    CONDITION_LABELS = CONDITION_LABELS_SHORT = CONDITION_TITLES = CONDITION_LABELS_SUBMISSION

FONT = 8
plt.rcParams.update({
    "font.size": FONT, "axes.titlesize": FONT + 1, "axes.labelsize": FONT,
    "xtick.labelsize": FONT - 1, "ytick.labelsize": FONT - 1, "legend.fontsize": FONT - 1,
    "pdf.fonttype": 42, "svg.fonttype": "none",
})

SITE_DISPLAY = SITE_LABELS  # 表示名は utils/display.py の 1 か所で定義（院内コホートは "In-house"）
VARIANT_DISPLAY = CONDITION_LABELS  # 表示名は utils/display.py の 1 か所で定義
VARIANT_COLOR = CONDITION_COLORS


def config() -> dict:
    return load_config()


def out_root(cfg: dict) -> Path:
    """解析結果の置き場（output_dir）。"""
    return Path(cfg["output_dir"])


def fig_dir(cfg: dict) -> Path:
    """図の置き場。投稿用（英語版）では fig_en/（PNG と図に付随する CSV。fig/ は書かない）。"""
    return paper_dir(cfg) / ("fig_en" if SUBMISSION else "fig")


def submission_dir(cfg: dict) -> Path:
    """投稿用の形式（TIFF / EPS / PDF）の置き場（投稿用（英語版）のときだけ書く）。"""
    return paper_dir(cfg) / "submission" / "fig"


def table_dir(cfg: dict) -> Path:
    if SUBMISSION:   # 投稿用（英語版）は図だけ。表の置き場（日本語の原稿と共有）を書かない
        raise RuntimeError("figs: MENINGIOMA_SFT_FIGS=submission では表を作らない")
    return paper_dir(cfg) / "tables"


# ── 投稿用（英語版）の文字 ───────────────────────────────────────────────────────────────────────────────
# 英国式 → 米国式（部分一致で置き換える）。KEEP_SPELLING は原綴りのまま残す語句（データセット名と EBRAINS の登録名）
US_SPELLING = [("tumour", "tumor"), ("Tumour", "Tumor"), ("colour", "color"), ("Colour", "Color"),
               ("haematoxylin", "hematoxylin"), ("Haematoxylin", "Hematoxylin"), ("normalis", "normaliz"), ("Normalis", "Normaliz"),
               ("harmonis", "harmoniz"), ("Harmonis", "Harmoniz"), ("centre", "center"), ("Centre", "Center")]
KEEP_SPELLING = ("Digital Brain Tumour Atlas", "Haemangiopericytoma", "haemangiopericytoma")
_KEEP = re.compile("(" + "|".join(re.escape(k) for k in KEEP_SPELLING) + ")")


def panel_case(s: str) -> str:
    """パネル記号と、図の中でパネルを指す文字（例 "3a"、"(d–f)"）。投稿用（英語版）では大文字（規定は A, B, C）、既定はそのまま。"""
    return s.upper() if SUBMISSION else s


def _us(s: str) -> str:
    parts = _KEEP.split(s)   # 奇数番目が KEEP_SPELLING の語句
    for i in range(0, len(parts), 2):
        for gb, us in US_SPELLING:
            parts[i] = parts[i].replace(gb, us)
    return "".join(parts)


def spell(s: str) -> str:
    """図の中の文。投稿用（英語版）では英国式の綴りを米国式に（KEEP_SPELLING は残す）、既定はそのまま。"""
    return _us(s) if SUBMISSION else s


def wording(default: str, submission: str) -> str:
    """図の中の語。投稿用（英語版）では submission（本文の語に揃えたもの）、既定は default のまま。"""
    return submission if SUBMISSION else default


def fsize(default: float, submission: float) -> float:
    """文字の大きさ。投稿用（英語版）では submission（仕上がりの幅で MIN_FONT_PT 以上になる大きさ）、既定は default のまま。"""
    return submission if SUBMISSION else default


def tick_labelsize(ax: plt.Axes, axis: str, default: float, submission: float) -> None:
    """目盛りの文字の大きさ。投稿用（英語版）では submission にするが、自動の目盛りは文字の大きさで本数が変わるので、
    位置は既定の大きさ（default）で決まる位置のまま残す（保存の直前、範囲が決まってから位置を固定し、文字だけ大きくする。_save_submission）。"""
    ax.tick_params(axis=axis, labelsize=default)
    if SUBMISSION:
        fig = ax.get_figure(root=True)
        fig._submission_ticks = getattr(fig, "_submission_ticks", []) + [(ax, axis, submission)]


def panel(ax: plt.Axes, letter: str, x: float = -0.08, y: float = 1.04) -> None:
    ax.text(x, y, panel_case(letter), transform=ax.transAxes, fontsize=FONT + 4, fontweight="bold",
            va="bottom", ha="right")


def panel_fig(fig: plt.Figure, x: float, y: float, letter: str) -> None:
    """図座標でパネル記号を置く（等倍軸などで ax 基準だと揃わないとき）。"""
    fig.text(x, y, panel_case(letter), fontsize=FONT + 4, fontweight="bold", va="bottom")


# ── 投稿用（英語版）の保存 ───────────────────────────────────────────────────────────────────────────────
# 組織像（顕微鏡写真）を含む図は 600 dpi の TIFF（規定: ビットマップが要るときは 600 dpi）、ほかはベクター（EPS。規定は .tif / .eps を推奨）。
PHOTO_FIGURES = {"tissue", "sft_side_histology", "misassigned_cases", "excluded_patient_histology"}
TIFF_DPI = 600
# 仕上がりの幅。規定に寸法の数値は無い（写真は版面か 1 段の幅に、とだけ）ので、OUP の誌面でよく使われる 2 段 178 mm・1 段 86 mm を置く。
# TIFF は仕上がりの幅で 600 dpi になる画素数で書く（dpi の記録も 600）。ベクターは作図の大きさのまま（縮小は組版で）。
DOUBLE_COLUMN_MM, SINGLE_COLUMN_MM = 178, 86
FINAL_WIDTH_MM = {"sft_distance": SINGLE_COLUMN_MM}   # 書いていない図は 2 段
MIN_FONT_PT = 6.0   # 仕上がりの大きさでの文字の目安（規定に数値は無い。「縮小に耐える大きさ」）


def _texts(fig: plt.Figure) -> list[str]:
    return [t.get_text() for t in fig.findobj(Text) if t.get_visible() and t.get_text().strip()]


@contextmanager
def _record_text():
    """描かれた文字の (大きさ pt, 文字列) を記録する（Agg で描くあいだだけ）。"""
    from matplotlib.backends.backend_agg import RendererAgg
    sizes: list[tuple[float, str]] = []
    orig = RendererAgg.draw_text

    def rec(self, gc, x, y, s, prop, angle, ismath=False, mtext=None):
        if s.strip():
            sizes.append((prop.get_size_in_points(), s))
        return orig(self, gc, x, y, s, prop, angle, ismath=ismath, mtext=mtext)

    RendererAgg.draw_text = rec
    try:
        yield sizes
    finally:
        RendererAgg.draw_text = orig


class _Catch(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(record.getMessage())


def _apply_submission_ticks(fig: plt.Figure) -> None:
    """tick_labelsize で登録した目盛りを、既定の大きさで決まる位置に固定してから文字を大きくする（範囲が決まった保存の直前に呼ぶ）。"""
    from matplotlib.ticker import FixedLocator
    for ax, axis, size in getattr(fig, "_submission_ticks", []):
        a = ax.xaxis if axis == "x" else ax.yaxis
        a.set_major_locator(FixedLocator(a.get_majorticklocs()))
        ax.tick_params(axis=axis, labelsize=size)
    fig._submission_ticks = []


def _save_submission(fig: plt.Figure, cfg: dict, name: str, dpi: int) -> None:
    from PIL import Image
    base = stem(name)
    _apply_submission_ticks(fig)
    fig.canvas.draw()
    texts = _texts(fig)
    british = sorted({t for t in texts if _us(t) != t})
    if british:
        raise ValueError(f"{base}: 英国式の綴りが残っている（spell() を通す）: {british}")
    numbers = sorted({t for t in texts if re.search(r"\bFig(ure)?\.?\s*S?\d", t)})
    if numbers:
        print(f"  note: 図の面に図の番号がある: {numbers}")
    # fig_en/: 既定の fig/ と同じ解像度の PNG（原稿の PDF に埋める用）。描いた文字の大きさをここで記録する
    en = fig_dir(cfg)
    en.mkdir(parents=True, exist_ok=True)
    with _record_text() as sizes:
        fig.savefig(en / f"{base}.png", dpi=dpi, bbox_inches="tight")
    with Image.open(en / f"{base}.png") as im:
        natural_in = im.size[0] / dpi
    width_mm = FINAL_WIDTH_MM.get(name, DOUBLE_COLUMN_MM)
    width_in = width_mm / 25.4
    scale = width_in / natural_in
    small = sorted({(round(s * scale, 2), t.replace("\n", " / ")) for s, t in sizes if s * scale < MIN_FONT_PT})
    smin = min(s for s, _ in sizes) * scale
    print(f"  final width {width_mm} mm (drawn {natural_in:.2f} in, x{scale:.3f}): smallest text {smin:.2f} pt"
          + (f"; {len(small)} texts below {MIN_FONT_PT:g} pt" if small else ""))
    for s, t in small[:12]:
        print(f"    {s:.2f} pt  {t[:70]}")
    out = submission_dir(cfg)
    out.mkdir(parents=True, exist_ok=True)
    if name in PHOTO_FIGURES:
        # 仕上がりの幅で 600 dpi。RGB（白の上に合成）、LZW 圧縮
        bbox = fig.get_tightbbox(fig.canvas.get_renderer()).padded(plt.rcParams["savefig.pad_inches"])
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=TIFF_DPI * width_in / bbox.width, bbox_inches="tight")
        buf.seek(0)
        with Image.open(buf) as im:
            im = im.convert("RGBA")
            rgb = Image.new("RGB", im.size, "white")
            rgb.paste(im, mask=im.getchannel("A"))
        rgb.save(out / f"{base}.tif", compression="tiff_lzw", dpi=(TIFF_DPI, TIFF_DPI))
        print(f"  saved: {en / base}.png, {out / base}.tif ({rgb.size[0]} x {rgb.size[1]} px, {TIFF_DPI} dpi at {width_mm} mm)")
    else:
        # EPS は透明度を持てない（半透明の点が不透明になる）。そうなる図は PDF も書く
        catch = _Catch()
        ps_log = logging.getLogger("matplotlib.backends.backend_ps")
        ps_log.addHandler(catch)
        try:
            with plt.rc_context({"ps.fonttype": 42}):
                fig.savefig(out / f"{base}.eps", bbox_inches="tight")
        finally:
            ps_log.removeHandler(catch)
        written = [f"{out / base}.eps"]
        if any("transparency" in m for m in catch.messages):
            fig.savefig(out / f"{base}.pdf", bbox_inches="tight", metadata={"CreationDate": None})
            written.append(f"{out / base}.pdf (EPS loses transparency)")
        print(f"  saved: {en / base}.png, " + ", ".join(written))
    plt.close(fig)


def save(fig: plt.Figure, cfg: dict, name: str, dpi: int = 300) -> None:
    """図を fig/{番号付きの幹}.png / .pdf に保存する（name は figs/__init__.py に登録した内容名）。
    投稿用（英語版）では fig_en/{幹}.png と submission/fig/{幹}.tif または .eps（＋ .pdf）。"""
    if SUBMISSION:
        _save_submission(fig, cfg, name, dpi)
        return
    out_dir = fig_dir(cfg)
    out_dir.mkdir(parents=True, exist_ok=True)
    base = stem(name)
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"{base}.{ext}", dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved: {out_dir / base}.png / .pdf")


def fig_path(cfg: dict, name: str, suffix: str) -> Path:
    """図に付随するファイル（CSV 等）のパス。例: fig_path(cfg, "subtype_structure", "_pairs.csv")。"""
    fig_dir(cfg).mkdir(parents=True, exist_ok=True)
    return fig_dir(cfg) / f"{stem(name)}{suffix}"


def table_path(cfg: dict, name: str, ext: str) -> Path:
    table_dir(cfg).mkdir(parents=True, exist_ok=True)
    return table_dir(cfg) / f"{stem(name)}{ext}"


def src_markers(cfg: dict, sources: list[str]) -> dict[str, str]:
    syms = cfg.get("display", {}).get("markers", {}).get("sources", {})
    return {s: syms.get(s, "o") for s in sources}
