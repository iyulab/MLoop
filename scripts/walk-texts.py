#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generated text standing in for "the user's own text" in the install walks (the text counterpart of walk-pictures.py).

    walk-texts.py <text directory> <truth directory> [windows]

    en/train.csv · en/test.csv · en/new.csv           English reviews in three classes (praise, complaint, question); new.csv has no label
    ner/train.csv · ner/test.csv · ner/new.csv        English sentences and one tag per word (PER, LOC, ORG, DATE); new.csv has no tags
    qa/train.csv · qa/test.csv · qa/new.csv           passages, questions, answers and where each answer starts; new.csv has no answer
    sim/train.csv · sim/test.csv · sim/new.csv        English sentence pairs scored 0-5 (5 = same meaning); new.csv has no score
    ko/train.csv · ko/test.csv · ko/new.csv           Korean reviews in three classes (칭찬, 불만, 문의)
    ko-sim/train.csv · ko-sim/test.csv · ko-sim/new.csv   Korean sentence pairs scored 0-5
    ko-loop/new.csv · ko-loop/labels.csv              60 Korean reviews in phrasings the training rows never use, to send to a served model, and
                                                      their true classes in the same order
    ko-loop/check.csv                                 30 more such reviews with their classes, to compare a retrained model with production on
    bad/                                              tables that are wrong on purpose

Every sentence is made from templates and word lists written here - no row of any corpus is read or written. The rows to
predict are combinations the training rows never contain. What the generator knows (the class of every new text, the tags of
every new sentence, the answer to every new question, which new pairs say the same thing) goes to <truth directory>/texts.json,
which the reader never sees. The seed is fixed, so every run writes the same files.

With `windows` the Korean tables are written in CP949, as a spreadsheet saved on a Korean Windows machine writes them; otherwise
everything is UTF-8.
"""
import csv
import io
import itertools
import json
import os
import random
import sys

root, truth_root = sys.argv[1], sys.argv[2]
windows = len(sys.argv) > 3 and sys.argv[3] == "windows"
rng = random.Random(20261201)
truth = {}


def write(path, header, rows, korean=False):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\r\n" if windows else "\n")
    w.writerow(header)
    w.writerows(rows)
    with open(path, "wb") as f:
        f.write(buf.getvalue().encode("cp949" if korean and windows else "utf-8"))


def split(items, *sizes):
    """Shuffle once and cut into disjoint parts of the given sizes."""
    items = list(items)
    rng.shuffle(items)
    out, at = [], 0
    for n in sizes:
        out.append(items[at:at + n])
        at += n
    assert at <= len(items), (at, len(items))
    return out


# ---- English classification ----------------------------------------------------------------------------------------

THINGS = ["delivery", "packaging", "battery", "screen", "price", "colour", "size", "support team", "manual", "sound",
          "charger", "strap", "keyboard", "camera", "speaker"]
EN = {
    "praise": ["The {t} is excellent, I love it", "Really happy with the {t}", "The {t} is better than I expected",
               "Great {t}, I would buy it again", "The {t} works perfectly", "Five stars for the {t}"],
    "complaint": ["The {t} is terrible, I want a refund", "Very disappointed with the {t}", "The {t} broke after two days",
                  "Awful {t}, never again", "The {t} does not work at all", "The {t} was damaged and nobody helps"],
    "question": ["When will the {t} be available again?", "Can I change the {t} after ordering?", "Does the {t} come with a warranty?",
                 "How do I reset the {t}?", "Is there another option for the {t}?", "Where can I find details about the {t}?"],
}
OPENERS = ["", "Honestly, ", "Well, ", "So, ", "Hi, "]


def en_rows():
    combos = [(c, tpl, t, o) for c, tpls in EN.items() for tpl in tpls for t in THINGS for o in OPENERS]
    train, test, new = split(combos, 330, 60, 40)
    fmt = lambda c, tpl, t, o: ((o + tpl.format(t=t)) if not o else o + tpl.format(t=t)[0].lower() + tpl.format(t=t)[1:], c)
    return [fmt(*x) for x in train], [fmt(*x) for x in test], [fmt(*x) for x in new]


tr, te, nw = en_rows()
write(f"{root}/en/train.csv", ["Text", "Label"], tr)
write(f"{root}/en/test.csv", ["Text", "Label"], te)
write(f"{root}/en/new.csv", ["Text"], [(t,) for t, _ in nw])
truth["en_new"] = [{"text": t, "label": c} for t, c in nw]

# ---- NER -----------------------------------------------------------------------------------------------------------

PEOPLE = ["Alice", "Bob", "Carol", "David", "Emma", "Frank", "Grace", "Henry", "Irene", "Jack", "Karen", "Leo", "Maria", "Nora"]
CITIES = ["Paris", "London", "Berlin", "Madrid", "Rome", "Vienna", "Oslo", "Lisbon", "Dublin", "Prague", "Warsaw", "Athens"]
ORGS = ["Acme", "Globex", "Initech", "Hooli", "Vandelay", "Wonka", "Tyrell", "Umbra", "Cyberdyne", "Soylent"]
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"]
NER_TPL = [
    ("{p} lives in {c}", "B-PER O O B-LOC"),
    ("{p} works for {o} in {c}", "B-PER O O B-ORG O B-LOC"),
    ("We meet {p} on {d}", "O O B-PER O B-DATE"),
    ("{o} opened an office in {c} on {d}", "B-ORG O O O O B-LOC O B-DATE"),
    ("On {d} {p} flew to {c}", "O B-DATE B-PER O O B-LOC"),
    ("{p} joined {o} last year", "B-PER O B-ORG O O"),
    ("The team from {o} visits {c} every {d}", "O O O B-ORG O B-LOC O B-DATE"),
]


def ner_all():
    out = []
    for s, tags in NER_TPL:
        for p, c, o, d in itertools.product(PEOPLE, CITIES, ORGS, DAYS):
            text = s.format(p=p, c=c, o=o, d=d)
            out.append((text, tags))
    return sorted(set(out))


tr, te, nw = split(ner_all(), 300, 60, 20)
write(f"{root}/ner/train.csv", ["Sentence", "Label"], tr)
write(f"{root}/ner/test.csv", ["Sentence", "Label"], te)
write(f"{root}/ner/new.csv", ["Sentence"], [(s,) for s, _ in nw])
truth["ner_new"] = [{"sentence": s, "tags": t} for s, t in nw]

# ---- question answering --------------------------------------------------------------------------------------------

FILLER = ["The office is busy.", "It opened last year.", "Lunch is served at noon.", "Parking is limited.", "The building has six floors."]


def qa_all():
    out = []
    for p, o, c in itertools.product(PEOPLE, ORGS, CITIES):
        f = FILLER[(len(p) + len(o) + len(c)) % len(FILLER)]
        ctx = f"{p} works at {o} in {c}. {f}"
        out.append((ctx, f"Where does {p} work?", o))
        out.append((ctx, f"Which city is {o} in?", c))
    return out


tr, te, nw = split(qa_all(), 300, 60, 20)
row = lambda c, q, a: (c, q, a, c.index(a))
write(f"{root}/qa/train.csv", ["context", "question", "answer", "answer_start"], [row(*x) for x in tr])
write(f"{root}/qa/test.csv", ["context", "question", "answer", "answer_start"], [row(*x) for x in te])
write(f"{root}/qa/new.csv", ["context", "question"], [(c, q) for c, q, _ in nw])
truth["qa_new"] = [{"context": c, "question": q, "answer": a} for c, q, a in nw]

# ---- sentence similarity (English) ---------------------------------------------------------------------------------
# A family is one event said several ways; two sayings of one family score 5, two families sharing a person 2, two unrelated 0.

SIM_TPL = [
    ("{p} visited {c} last week", "last week {p} went to {c}"),
    ("{p} bought a car in {c}", "in {c} {p} purchased a car"),
    ("{p} is learning to cook in {c}", "in {c} {p} takes cooking lessons"),
    ("{p} lost a wallet in {c}", "a wallet was lost by {p} in {c}"),
    ("{p} moved to {c} for work", "for a new job {p} relocated to {c}"),
    ("{p} runs a bakery in {c}", "in {c} {p} owns a bakery"),
]


def sim_family(i, p, c):
    a, b = SIM_TPL[i]
    return a.format(p=p, c=c), b.format(p=p, c=c)


def sim_rows(families, n, kinds=None):
    rows, kind = [], []
    for k in range(n):
        want = kinds[k] if kinds else rng.choice(["same", "same", "near", "unrelated"])
        i, p, c = families[k % len(families)] if kinds else rng.choice(families)
        a, b = sim_family(i, p, c)
        if want == "same":
            pair, score = ((a, b) if rng.random() < .5 else (b, a)), 5.0
        elif want == "near":
            j = rng.choice([x for x in range(len(SIM_TPL)) if x != i])
            pair, score = (a, sim_family(j, p, c)[rng.randint(0, 1)]), 2.0
        else:
            j, q, d = rng.choice([f for f in families if f[0] != i and f[1] != p and f[2] != c])
            pair, score = (a, sim_family(j, q, d)[rng.randint(0, 1)]), 0.0
        rows.append(pair + (score,))
        kind.append(want)
    return rows, kind


families = list(itertools.product(range(len(SIM_TPL)), PEOPLE, CITIES))
f_train, f_test, f_new = split(families, 600, 150, 200)
tr, _ = sim_rows(f_train, 900)   # a fixed ten epochs learn a pair score slowly: 300 pairs left a paraphrase level with the unrelated ones
te, _ = sim_rows(f_test, 60)
nw, kinds = sim_rows(f_new, 20, ["same"] * 10 + ["unrelated"] * 10)
order = list(range(20)); rng.shuffle(order)
nw, kinds = [nw[k] for k in order], [kinds[k] for k in order]
write(f"{root}/sim/train.csv", ["sentence1", "sentence2", "score"], tr)
write(f"{root}/sim/test.csv", ["sentence1", "sentence2", "score"], te)
write(f"{root}/sim/new.csv", ["sentence1", "sentence2"], [(a, b) for a, b, _ in nw])
truth["sim_new"] = [{"sentence1": a, "sentence2": b, "kind": k} for (a, b, _), k in zip(nw, kinds)]

# ---- Korean --------------------------------------------------------------------------------------------------------


def has_batchim(word):
    ch = word[-1]
    return "가" <= ch <= "힣" and (ord(ch) - 0xAC00) % 28 != 0


def josa(word, pair):  # pair = "이가", "은는", "을를", or "으로" (로 after a vowel or ㄹ)
    if pair == "으로":
        final = (ord(word[-1]) - 0xAC00) % 28 if "가" <= word[-1] <= "힣" else 0
        return word + ("으로" if final not in (0, 8) else "로")
    return word + (pair[0] if has_batchim(word) else pair[1])


KO_THINGS = ["배송", "포장", "배터리", "화면", "가격", "색상", "사이즈", "고객센터", "설명서", "소리", "충전기", "가방끈", "키보드", "카메라", "스피커"]
KO = {
    "칭찬": ["{t:이가} 정말 마음에 들어요", "{t:은는} 기대보다 훨씬 좋네요", "{t:이가} 훌륭해서 또 사고 싶어요", "{t:은는} 완벽하게 작동해요",
           "{t:이가} 최고예요 별 다섯 개 드려요", "{t:이가} 만족스러워서 주변에 추천했어요"],
    "불만": ["{t:이가} 엉망이라 환불받고 싶어요", "{t:은는} 너무 실망스러웠어요", "{t:이가} 이틀 만에 고장 났어요", "{t:은는} 최악이라 다시는 안 사요",
           "{t:이가} 전혀 작동하지 않아요", "{t:이가} 망가져서 왔는데 아무도 도와주지 않네요"],
    "문의": ["{t:은는} 언제 다시 들어오나요?", "주문한 뒤에 {t:을를} 바꿀 수 있나요?", "{t:은는} 보증 기간이 있나요?", "{t:을를} 초기화하려면 어떻게 하나요?",
           "{t:은는} 다른 선택지가 있나요?", "{t:은는} 자세한 내용을 어디서 볼 수 있나요?"],
}
KO_OPENERS = ["", "솔직히 ", "어제 받았는데 ", "안녕하세요 ", "음 "]


def ko_fill(tpl, t):
    for pair in ("이가", "은는", "을를"):
        tpl = tpl.replace("{t:%s}" % pair, josa(t, pair))
    return tpl


# Phrasings the training rows never use — the field's own words after the model went live. Some read like another class
# word by word (돈이 아깝지 않네요 / 돈이 아까워요), which is what feedback and a retraining have to teach.
KO_FIELD = {
    "칭찬": ["{t:은는} 돈이 아깝지 않네요", "{t:이가} 기대 이상이라 강력 추천합니다", "가족들도 {t:을를} 아주 좋아해요",
           "{t:은는} 이 가격에 이 정도면 대만족이에요"],
    "불만": ["{t:은는} 돈이 아까워요", "{t:이가} 설명과 달라서 짜증 나요", "두 번 다시 {t:을를} 주문하지 않을 거예요",
           "{t:은는} 이 가격에 이 정도면 사기예요"],
    "문의": ["{t:은는} 해외로도 보내 주시나요?", "{t:이가} 품절이면 언제 입고되나요?", "{t:을를} 교환하려면 무엇이 필요한가요?",
           "{t:은는} 이 가격에 몇 개까지 살 수 있나요?"],
}


def ko_rows():
    combos = [(c, tpl, t, o) for c, tpls in KO.items() for tpl in tpls for t in KO_THINGS for o in KO_OPENERS]
    train, test, new = split(combos, 330, 60, 40)
    field = [(c, tpl, t, o) for c, tpls in KO_FIELD.items() for tpl in tpls for t in KO_THINGS for o in KO_OPENERS]
    loop, check = split(field, 60, 30)
    fmt = lambda c, tpl, t, o: (o + ko_fill(tpl, t), c)
    return [[fmt(*x) for x in part] for part in (train, test, new, loop, check)]


tr, te, nw, lp, ck = ko_rows()
write(f"{root}/ko/train.csv", ["Text", "Label"], tr, korean=True)
write(f"{root}/ko/test.csv", ["Text", "Label"], te, korean=True)
write(f"{root}/ko/new.csv", ["Text"], [(t,) for t, _ in nw], korean=True)
write(f"{root}/ko-loop/new.csv", ["Text"], [(t,) for t, _ in lp], korean=True)
write(f"{root}/ko-loop/labels.csv", ["Text", "actual"], lp, korean=True)
write(f"{root}/ko-loop/check.csv", ["Text", "Label"], ck, korean=True)
truth["ko_new"] = [{"text": t, "label": c} for t, c in nw]

KO_PEOPLE = ["민수", "지영", "서준", "하은", "도윤", "수빈", "예준", "지민", "현우", "유진", "성민", "다은"]
KO_CITIES = ["부산", "대구", "광주", "인천", "대전", "울산", "수원", "전주", "춘천", "제주", "청주", "포항"]
KO_SIM_TPL = [
    ("{p:이가} 지난주에 {c}에 다녀왔다", "지난주 {p:은는} {c:을를} 방문했다"),
    ("{p:이가} {c}에서 차를 샀다", "{c}에서 {p:은는} 자동차를 구입했다"),
    ("{p:이가} {c}에서 요리를 배우고 있다", "{c}에서 {p:은는} 요리 수업을 듣는다"),
    ("{p:이가} {c}에서 지갑을 잃어버렸다", "{c}에서 {p:은는} 지갑을 분실했다"),
    ("{p:이가} 일 때문에 {c:으로} 이사했다", "새 직장 때문에 {p:은는} {c:으로} 옮겨 갔다"),
    ("{p:이가} {c}에서 빵집을 운영한다", "{c}에서 {p:은는} 빵집을 하고 있다"),
]


def ko_sim_fill(tpl, p, c):
    for name, word in (("p", p), ("c", c)):
        for pair in ("이가", "은는", "을를", "으로"):
            tpl = tpl.replace("{%s:%s}" % (name, pair), josa(word, pair))
        tpl = tpl.replace("{%s}" % name, word)
    return tpl


def ko_sim_family(i, p, c):
    a, b = KO_SIM_TPL[i]
    return ko_sim_fill(a, p, c), ko_sim_fill(b, p, c)


def ko_sim_rows(families, n, kinds=None):
    # Same event or unrelated only: pairs sharing a person and a city with a different event (scored 2) taught the
    # regression that sharing the frame is half-similar, and unrelated pairs of one frame then scored above paraphrases.
    rows, kind = [], []
    for k in range(n):
        want = kinds[k] if kinds else rng.choice(["same", "unrelated"])
        i, p, c = families[k % len(families)] if kinds else rng.choice(families)
        a, b = ko_sim_family(i, p, c)
        if want == "same":
            pair, score = ((a, b) if rng.random() < .5 else (b, a)), 5.0
        elif want == "near":
            j = rng.choice([x for x in range(len(KO_SIM_TPL)) if x != i])
            pair, score = (a, ko_sim_family(j, p, c)[rng.randint(0, 1)]), 2.0
        else:
            j, q, d = rng.choice([f for f in families if f[0] != i and f[1] != p and f[2] != c])
            pair, score = (a, ko_sim_family(j, q, d)[rng.randint(0, 1)]), 0.0
        rows.append(pair + (score,))
        kind.append(want)
    return rows, kind


families = list(itertools.product(range(len(KO_SIM_TPL)), KO_PEOPLE, KO_CITIES))
f_train, f_test, f_new = split(families, 500, 150, 150)
tr, _ = ko_sim_rows(f_train, 900)
te, _ = ko_sim_rows(f_test, 60)
nw, kinds = ko_sim_rows(f_new, 20, ["same"] * 10 + ["unrelated"] * 10)
order = list(range(20)); rng.shuffle(order)
nw, kinds = [nw[k] for k in order], [kinds[k] for k in order]
write(f"{root}/ko-sim/train.csv", ["sentence1", "sentence2", "score"], tr, korean=True)
write(f"{root}/ko-sim/test.csv", ["sentence1", "sentence2", "score"], te, korean=True)
write(f"{root}/ko-sim/new.csv", ["sentence1", "sentence2"], [(a, b) for a, b, _ in nw], korean=True)
truth["ko_sim_new"] = [{"sentence1": a, "sentence2": b, "kind": k} for (a, b, _), k in zip(nw, kinds)]

# ---- wrong on purpose ----------------------------------------------------------------------------------------------

bad = f"{root}/bad"
ner_tr = [tuple(r) for r in csv.reader(open(f"{root}/ner/train.csv", encoding="utf-8"))][1:]
mismatch = ner_tr[:40]
s, t = mismatch[13]
mismatch[13] = (s, " ".join(t.split()[:-1]))  # row 14: one tag short
write(f"{bad}/ner-tag-count.csv", ["Sentence", "Label"], mismatch)
qa_tr = [tuple(r) for r in csv.reader(open(f"{root}/qa/train.csv", encoding="utf-8"))][1:]
write(f"{bad}/qa-no-start.csv", ["context", "question", "answer"], [r[:3] for r in qa_tr[:60]])
en_tr = [tuple(r) for r in csv.reader(open(f"{root}/en/train.csv", encoding="utf-8"))][1:]
write(f"{bad}/one-class.csv", ["Text", "Label"], [(x, "praise") for x, c in en_tr if c == "praise"][:60])
write(f"{bad}/empty-text.csv", ["Text", "Label"], [("", c) for _, c in en_tr[:60]])
ko_ner = [(f"{p} 씨는 {c}에 산다", "B-PER O O B-LOC") for p, c in itertools.product(KO_PEOPLE, KO_CITIES)][:60]
write(f"{bad}/ko-ner.csv", ["Sentence", "Label"], ko_ner, korean=True)
ko_qa = []
for p, c in list(itertools.product(KO_PEOPLE, KO_CITIES))[:60]:
    ctx = f"{josa(p, '은는')} {c}에 있는 회사에 다닌다. 사무실은 늘 바쁘다."
    ko_qa.append((ctx, f"{josa(p, '은는')} 어느 도시에서 일하나요?", c, ctx.index(c)))
write(f"{bad}/ko-qa.csv", ["context", "question", "answer", "answer_start"], ko_qa, korean=True)

os.makedirs(truth_root, exist_ok=True)
with open(os.path.join(truth_root, "texts.json"), "w", encoding="utf-8") as f:
    json.dump(truth, f, ensure_ascii=False, indent=1)
print("texts: en %d/%d/%d · ner · qa · sim · ko · ko-sim · ko-loop 60 · bad 6%s" % (330, 60, 40, " (Korean tables in CP949)" if windows else ""))
