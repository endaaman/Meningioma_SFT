"""WHO grade の決め方（院内の髄膜腫）。規則はここ 1 か所（ken 2026-12-05、2026-12-17。経緯は paper1/decisions.md）。

- Atypical meningioma と Anaplastic meningioma（GRADE_SET_BY_DIAGNOSIS）は、報告書の記載によらず診断名の grade（2、3）
  （ken 2026-12-17「そろえて」。報告書で grade 1 の Atypical 2 枚と grade 3 の Atypical 1 枚が grade 2 になった）。
- ほかのサブタイプは、病理報告書の診断の行に grade の記載があれば、その値。
- 記載が無ければ、診断名（サブタイプ）から決まる値（GRADE_BY_DIAGNOSIS）。
- 1 つの報告書に違う grade が複数書かれている標本（2 つの腫瘍の報告など）は、その標本の診断名から決まる grade が
  書かれた grade の中にあれば、その値。
- 診断名から決まらず（NOS meningioma）、記載も無い標本は不明（"not recorded"）。
- SFT は診断名から grade が決まらないので補わない（記載の値のまま）。ただし、経過の中で grade の候補が複数書かれ、
  追加報告で 1 つに定まっている標本は、最後に書かれた grade（last_stated_grade。全角のローマ数字も読む）を用いる。

値は文字列（"1" / "2" / "3" / "4" / "multiple" / "not recorded"）。robustness_checks.py の grade の列と同じ表し方。
"""
from __future__ import annotations

import re

GRADE_RE = re.compile(r"[Gg]rade\s*([0-9]|I{1,3}V?|IV)(?:\s*/\s*([0-9]|I{1,3}V?|IV))?(?![A-Za-z])")
GRADE_MAP = {"I": 1, "II": 2, "III": 3, "IV": 4, "1": 1, "2": 2, "3": 3, "4": 4}

# 診断名（サブタイプの表示名）から決まる grade。WHO 2016 の区分（EBRAINS の注釈と同じ版）。
GRADE_BY_DIAGNOSIS = {
    "Meningothelial meningioma": 1, "Fibrous meningioma": 1, "Transitional meningioma": 1, "Psammomatous meningioma": 1,
    "Angiomatous meningioma": 1, "Microcystic meningioma": 1, "Secretory meningioma": 1, "Metaplastic meningioma": 1,
    "Lymphoplasmacyte-rich meningioma": 1,
    "Atypical meningioma": 2, "Chordoid meningioma": 2, "Clear cell meningioma": 2,
    "Anaplastic meningioma": 3, "Rhabdoid meningioma": 3, "Papillary meningioma": 3,
}
# 報告書の記載によらず、診断名の grade を用いるサブタイプ（ken 2026-12-17）。
GRADE_SET_BY_DIAGNOSIS = frozenset({"Atypical meningioma", "Anaplastic meningioma"})


def stated_grades(text: str) -> list[int]:
    """文に書かれている grade（重複を除いて小さい順）。「grade2/3」のような併記は両方を数える。"""
    return sorted({GRADE_MAP[m] for pair in GRADE_RE.findall(str(text)) for m in pair if m in GRADE_MAP})


def parse_grade(text: str) -> str:
    """記載にある grade（1 つならその値、無ければ "not recorded"、違う値が複数あれば "multiple"）。"""
    v = stated_grades(text)
    if not v:
        return "not recorded"
    return str(v[0]) if len(v) == 1 else "multiple"


def grade_by_diagnosis(subtype: str) -> str:
    """診断名から決まる grade（決まらなければ ""）。"""
    g = GRADE_BY_DIAGNOSIS.get(str(subtype))
    return "" if g is None else str(g)


def fill_grade(text: str, subtype: str) -> str:
    """記載の grade を、上の規則で補った値。"""
    v = stated_grades(text)
    by_dx = GRADE_BY_DIAGNOSIS.get(str(subtype))
    if str(subtype) in GRADE_SET_BY_DIAGNOSIS:
        return str(by_dx)
    if len(v) == 1:
        return str(v[0])
    if not v:
        return "not recorded" if by_dx is None else str(by_dx)
    return str(by_dx) if by_dx in v else "multiple"


_LAST_RE = re.compile(r"[Gg]rade\s*([0-9]|I{1,3}V?|IV|[ⅠⅡⅢⅣ])")
_LAST_MAP = {**GRADE_MAP, "Ⅰ": 1, "Ⅱ": 2, "Ⅲ": 3, "Ⅳ": 4}


def last_stated_grade(text: str) -> str:
    """文の中で最後に書かれた grade（追加報告の結論）。「grade2/3」のような併記が最後なら ""（定まらない）。"""
    last = None
    for m in _LAST_RE.finditer(str(text)):
        last = m
    if last is None or re.match(r"\s*/", str(text)[last.end():]):
        return ""
    return str(_LAST_MAP[last.group(1)])
