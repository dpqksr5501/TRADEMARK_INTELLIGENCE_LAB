"""WIPO Vienna Classification (VCL 10th ed.) core figurative categories for trademark object detection."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ViennaCategory:
    id: int
    vienna_code: str
    slug: str
    ko: str
    en: str
    prompt_terms: tuple[str, ...]


# 16 high-frequency figurative categories aligned with WIPO Vienna Classification sections.
VIENNA_CATEGORIES: tuple[ViennaCategory, ...] = (
    ViennaCategory(1, "01.01", "star", "별", "star", ("star", "five-pointed star", "sparkle")),
    ViennaCategory(2, "01.03", "sun_moon", "해·달", "sun or crescent moon", ("sun", "moon", "crescent")),
    ViennaCategory(3, "01.15", "flame_drop", "불꽃·물방울", "flame or water drop", ("flame", "fire", "droplet")),
    ViennaCategory(4, "02.09", "heart", "하트", "heart", ("heart", "heart shape")),
    ViennaCategory(5, "03.07", "bird_wing", "새·날개", "bird or wing", ("bird", "eagle", "feather", "wing")),
    ViennaCategory(6, "03.09", "fish_animal", "물고기·동물", "fish or animal", ("fish", "cat", "dog", "paw", "bug")),
    ViennaCategory(7, "05.03", "leaf_plant", "잎·식물", "leaf or plant", ("leaf", "tree", "flower", "sprout")),
    ViennaCategory(8, "24.01", "shield", "방패", "shield or crest", ("shield", "badge", "crest")),
    ViennaCategory(9, "24.09", "crown", "왕관", "crown", ("crown", "tiara")),
    ViennaCategory(10, "24.13", "cross", "십자", "cross or plus", ("cross", "plus sign")),
    ViennaCategory(11, "24.15", "arrow", "화살표", "arrow", ("arrow", "chevron", "pointer")),
    ViennaCategory(12, "26.01", "circle_ring", "원·고리", "circle or ring", ("circle", "ring", "donut")),
    ViennaCategory(13, "26.03", "triangle", "삼각형", "triangle", ("triangle", "pyramid")),
    ViennaCategory(14, "26.04", "diamond_square", "마름모·사각형", "diamond or square", ("diamond", "square", "rhombus", "hexagon")),
    ViennaCategory(15, "26.11", "stripes_wave", "줄무늬·물결", "stripes or wave", ("three lines", "stripes", "waves")),
    ViennaCategory(16, "27.05", "text_block", "문자 영역", "stylized text or wordmark", ("text", "wordmark", "letters")),
)

BY_ID = {cat.id: cat for cat in VIENNA_CATEGORIES}
BY_SLUG = {cat.slug: cat for cat in VIENNA_CATEGORIES}
BY_CODE = {cat.vienna_code: cat for cat in VIENNA_CATEGORIES}

# Map Nice Classification (goods/services) top-level domains for multi-jurisdiction filtering.
NICE_CLASS_TITLES: dict[int, str] = {
    9: "소프트웨어·전자·AI (Software, Electronics)",
    25: "의류·신발·모자 (Clothing, Footwear)",
    30: "커피·차·베이커리 (Coffee, Tea, Bakery)",
    35: "광고·경영·유통 (Advertising, Retail)",
    36: "금융·보험·부동산 (Finance, Insurance)",
    42: "IT·클라우드·법률기술 (Tech, Cloud, SaaS)",
    43: "식음료·숙박 (Food & Beverage Services)",
    45: "법률·지식재산 서비스 (Legal & IP Services)",
}
