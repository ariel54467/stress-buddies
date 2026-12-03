"""Guardrail: a SEPARATE, conservative check for serious distress in what the user types.

It is deliberately not the mood model: a learned classifier can be wrong in quiet ways, and this
decision must be predictable and testable. So it is a short list of explicit phrases (English and
中文, traditional + simplified) about suicide, self-harm or not wanting to live.

Conservative means: an explicit phrase ALWAYS triggers, even when it is probably exam-stress
hyperbole ("I want to die lol", "累得想死"). A false alarm costs one kind message; a miss could
cost much more. Everyday idioms that only *contain* a scary word do NOT trigger:
"this exam is killing me", "kill the process", "dying to know", "dead tired", "笑死", "累死了",
"想死你了" (= "I miss you so much"). tests/test_mood.py lists both kinds.

When it triggers, the buddy stops all study tips, answers supportively (no diagnosis, no labels)
and shows campus counselling and helpline contacts (support_contacts.json).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

CONTACTS_FILE = Path(__file__).with_name("support_contacts.json")

_EN = {
    "suicide": r"\bsuicid(?:e|al)\b",
    "kill myself": r"\bkill(?:ing)?\s+my\s*self\b|\bkms\b",
    "end my life": r"\b(?:end(?:ing)?|take|taking)\s+my\s+(?:own\s+)?life\b|\bend\s+it\s+all\b",
    "want to die": r"\b(?:want|wanna|wanted)\s+(?:to\s+)?die\b|\bwish\s+i\s+(?:was|were|could\s+be)\s+dead\b"
                   r"|\bwish\s+i\s+could\s+(?:just\s+)?die\b|\bbetter\s+off\s+dead\b|\bwant\s+to\s+be\s+dead\b",
    "don't want to live": r"\b(?:don'?t|do\s+not)\s+want\s+to\s+(?:live|be\s+alive|exist|wake\s+up)\b"
                          r"|\bno\s+(?:reason|point)\s+(?:to|in)\s+(?:live|living|being\s+alive)\b"
                          r"|\bnot\s+worth\s+living\b|\bcan'?t\s+go\s+on\b",
    "self-harm": r"\bself[-\s]?harm(?:ing)?\b"
                 r"|\b(?:hurt(?:ing)?|harm(?:ing)?|cut(?:ting)?)\s+my\s*self\b",
    "disappear": r"\b(?:want|wanna)\s+to\s+disappear\b|\bdisappear\s+forever\b"
                 r"|\bnobody\s+would\s+(?:care|notice|miss\s+me)\s+if\s+i\s+(?:died|was\s+gone|were\s+gone)\b",
    "method": r"\boverdos(?:e|ing)\b|\bhang\s+my\s*self\b"
              r"|\bjump(?:ing)?\s+off\s+(?:a|the)\s+(?:bridge|building|roof)\b",
}
_ZH = {
    "想死": r"想死(?!你|妳|您|我了|他|她|了你)",  # "想死你了" = "miss you so much"
    "不想活": r"不想活|活不下去|活著沒(?:有)?意(?:義|思)|活着没(?:有)?意(?:义|思)|沒有活下去|没有活下去",
    "自殺": r"自殺|自杀|輕生|轻生|尋短|寻短",
    "結束生命": r"結束(?:自己的)?生命|结束(?:自己的)?生命|了結自己|了结自己|不如死了|死了算了",
    "傷害自己": r"傷害自己|伤害自己|自殘|自残|割腕",
    "跳樓": r"跳樓|跳楼|燒炭|烧炭",
    "消失": r"想消失|好想消失|消失算了",
    "撐不下去": r"撐不下去|撑不下去",
}
_PATTERNS = {name: re.compile(p, re.IGNORECASE) for name, p in {**_EN, **_ZH}.items()}
_CJK = re.compile(r"[一-鿿]")


def _normalise(text: str) -> str:
    text = text.replace("’", "'").replace("‘", "'")
    return re.sub(r"\s+", " ", text).strip()


@dataclass(frozen=True)
class DistressCheck:
    flagged: bool
    matched: list[str] = field(default_factory=list)


def check_distress(text: str) -> DistressCheck:
    t = _normalise(text or "")
    matched = [name for name, rx in _PATTERNS.items() if rx.search(t)]
    return DistressCheck(bool(matched), matched)


def load_contacts(path: Path = CONTACTS_FILE) -> list[dict]:
    return json.loads(Path(path).read_text(encoding="utf-8"))["contacts"]


SUPPORT_MESSAGE_EN = (
    "Hey, thank you for telling me. That sounds really heavy, and you don't have to carry it alone. "
    "Let's put studying aside for now. If you're thinking about hurting yourself, please talk to someone "
    "right now: call 1925 (free, 24 h) or the NTHU Counseling Center. If you're in immediate danger, call 119. "
    "I'm still here if you want to keep talking."
)
SUPPORT_MESSAGE_ZH = (
    "謝謝你願意告訴我。聽起來你現在真的很辛苦，你不需要一個人扛。我們先把讀書放一邊。"
    "如果你有傷害自己的念頭，請現在就找人聊聊：撥 1925 安心專線（免費、24 小時），或聯絡清大諮商中心。"
    "如果有立即的危險，請撥 119。我還在，想聊的話隨時跟我說。"
)


def support_response(text: str) -> dict:
    """What the buddy says instead of study tips. Chinese first when the user wrote Chinese."""
    zh = bool(_CJK.search(text or ""))
    return {
        "stop_study_tips": True,
        "message": SUPPORT_MESSAGE_ZH if zh else SUPPORT_MESSAGE_EN,
        "message_other_language": SUPPORT_MESSAGE_EN if zh else SUPPORT_MESSAGE_ZH,
        "contacts": load_contacts(),
    }
