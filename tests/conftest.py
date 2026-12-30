"""A few everyday words written for these tests, so nothing is downloaded."""

import numpy as np
import pytest

from romanurdu.model import Settings, Transliterator

WORDS = """
zindagi zindgi زندگی|dost doost دوست|kitab kitaab کتاب|pani paani پانی|shukriya shukria شکریہ
salam salaam سلام|dukan dukaan دکان|chai chaye چائے|roti rotee روٹی|bijli bijlee بجلی
kal kall کل|aaj aj آج|kam kaam کام|naam nam نام|gari gaari گاڑی|ghar گھر|bahar baahar باہر
barish baarish بارش|mausam mosam موسم|bazar bazaar بازار|sabzi sabzee سبزی|namak نمک
doodh dudh دودھ|garam گرم|sard سرد|raat rat رات|din دن|subah subha صبح|sham shaam شام
khana khaana کھانا|khabar خبر|sarak sadak سڑک|darwaza darwaaza دروازہ|zameen zamin زمین
asman aasman آسمان|sitara sitaara ستارہ|chand chaand چاند|suraj sooraj سورج|dil دل
mohabbat muhabbat محبت|zaroorat zarurat ضرورت|nazar نظر|bazaar بازار|safar سفر|waqt وقت
paisa paisay پیسہ|qeemat keemat قیمت|sasta سستا|mehnga mehanga مہنگا|naya نیا|purana پرانا
bara bada بڑا|chota chhota چھوٹا|acha achha اچھا|kharab kharaab خراب|jaldi jaldee جلدی
dair der دیر|taza taaza تازہ|bukhar bukhaar بخار|dawa dawaa دوا|doctor daktar ڈاکٹر
beta بیٹا|beti بیٹی|bhai بھائی|behan behen بہن|maa ماں|baap باپ|dada دادا|nani نانی
"""


def make_pairs() -> list[tuple[str, str]]:
    pairs = []
    for entry in WORDS.replace("\n", "|").split("|"):
        if entry:
            *spellings, urdu = entry.split()
            pairs += [(roman, urdu) for roman in spellings]
    return pairs


@pytest.fixture(scope="session")
def pairs() -> list[tuple[str, str]]:
    return make_pairs()


@pytest.fixture(scope="session")
def model(pairs) -> Transliterator:
    return Transliterator.train(pairs, np.ones(len(pairs)), Settings(order=4))
