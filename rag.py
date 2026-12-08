import os, re, pickle, faiss, time
from sentence_transformers import SentenceTransformer
from google import genai
from google.genai import types

API_KEY = os.environ.get("GEMINI_API_KEY", "")
client = genai.Client(api_key=API_KEY, http_options=types.HttpOptions(timeout=30000))
model = SentenceTransformer("all-MiniLM-L6-v2")
index = faiss.read_index("index.faiss")
chunks = pickle.load(open("chunks.pkl", "rb"))

MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-flash-lite-latest",
    "gemini-flash-latest",
    "gemini-3.8-flash",
]
CONFIG = types.GenerateContentConfig(temperature=0.2)
STOP = {
    "what",
    "which",
    "does",
    "that",
    "with",
    "from",
    "under",
    "this",
    "have",
    "about",
    "there",
    "their",
    "your",
    "should",
    "can",
    "how",
    "the",
    "and",
    "for",
    "are",
    "not",
    "into",
    "who",
    "why",
    "when",
    "where",
    "else",
    "make",
    "take",
    "need",
    "want",
}

H = {
    "emergency": "Emergency: 112 (if you are in danger right now)",
    "women": "Women Helpline: 181 (24x7). Online: ncw.gov.in",
    "workplace": "Workplace harassment: file a written complaint with the Internal Committee (IC) of your office under the POSH Act, 2013.",
    "consumer": "National Consumer Helpline: 1915 (toll-free). File online: e-jagriti.gov.in",
    "cyber": "Cyber crime complaint: cybercrime.gov.in",
}

ACT_NAMES = {
    "Consumer Protection Act 2019": "Consumer Protection Act, 2019",
    "Information Technology Act 2000": "Information Technology Act, 2000",
    "Constitution of India": "Constitution of India",
}
ACT_KEYS = {
    "constitution": "Constitution of India",
    "consumer protection act": "Consumer Protection Act, 2019",
    "information technology act": "Information Technology Act, 2000",
}

INTRO = (
    "Hello, I am a legal information assistant. I can help with questions on Indian law, "
    "your legal rights and your safety. For example, you can ask about a consumer complaint, "
    "cybercrime, or the right to equality."
)
OFFTOPIC = (
    "I am a legal information assistant, so I can help only with questions on Indian law, "
    "your legal rights and your safety. For example, you can ask about a fake product, "
    "online fraud, or the right to equality."
)
OFFICE = (
    "I can't identify current office holders, as that is not a legal question. "
    "I can explain how such posts are created under the Constitution, for example how the "
    "Prime Minister is appointed under Article 75."
)

GENERAL_STEPS = (
    "*Practical steps are general guidance. Confirm on the official websites.*"
)

NOTES = {
    "workplace": (
        "- Sexual Harassment of Women at Workplace Act, 2013 (POSH Act): employers with 10 or more employees must have an Internal Committee. A written complaint can be made to it, normally within 3 months of the incident.\n"
        "- Bharatiya Nyaya Sanhita, 2023: threats, intimidation and assault are criminal offences. An FIR can be filed at the nearest police station.",
        "Sexual Harassment of Women at Workplace Act, 2013; Bharatiya Nyaya Sanhita, 2023",
    ),
    "stalk": (
        "- Bharatiya Nyaya Sanhita, 2023, Section 78: stalking (repeatedly following or contacting a person despite clear disinterest) is a criminal offence. The section is mainly written to protect women, so do not assume the gender of the person asking.\n"
        "- An FIR can be filed at the nearest police station, and the person can ask for a free copy.",
        "Bharatiya Nyaya Sanhita, 2023, Section 78",
    ),
}

CONCEPT_PINS = [
    (r"equality", [("Constitution of India", "Article 14")]),
    (
        r"fundamental rights",
        [
            ("Constitution of India", "Article 14"),
            ("Constitution of India", "Article 19"),
            ("Constitution of India", "Article 21"),
        ],
    ),
    (r"prime minister", [("Constitution of India", "Article 75")]),
]

PLATFORM_WORDS = [
    "instagram",
    "facebook",
    "whatsapp",
    "email",
    "gmail",
    "bank",
    "upi",
    "account",
    "card",
    "youtube",
    "twitter",
    "snapchat",
]

LAW_WORDS = [
    "constitu",
    "act",
    "law",
    "right",
    "rights",
    "punish",
    "penal",
    "complaint",
    "consumer",
    "cyber",
    "hack",
    "fraud",
    "police",
    "court",
    "fir",
    "article",
    "section",
    "refund",
    "privacy",
    "photo",
    "stalk",
    "follow",
    "identity",
    "personation",
    "offence",
    "offense",
    "legal",
    "seller",
]

FIGURE_RE = re.compile(
    r"\b\d+\s*(years?|lakh|rupees|days|months)\b|\bSection \d|\bArticle \d", re.I
)


def fallback_from_context(pool):
    # Used only when Gemini refuses a law question twice: show the top legal text directly.
    if not pool:
        return None
    top = pool[0]
    return (
        f"{top['text'][:500].rstrip()}...\n\n"
        "(Answer built directly from the indexed text, because the AI answer was unavailable.)"
    )


def is_law_question(ql):
    return any(w in ql for w in LAW_WORDS)


def generate(prompt):
    for m in MODELS:
        for attempt in range(2):
            try:
                r = client.models.generate_content(
                    model=m, contents=prompt, config=CONFIG
                )
                if r.text and r.text.strip():
                    return r.text
                print(f"GEMINI: {m} returned an empty reply")
            except Exception as e:
                print(f"GEMINI ERROR ({m}):", str(e)[:200])
            time.sleep(2)
    return None


def tokens(s):
    return set(w for w in re.findall(r"[a-z]{4,}", s.lower()) if w not in STOP)


def search(question, k=10):
    q = model.encode([question], normalize_embeddings=True)
    scores, ids = index.search(q, 40)
    qt = tokens(question)
    scored = []
    for sc, i in zip(scores[0], ids[0]):
        c = chunks[i]
        overlap = len(qt & tokens(c["text"][:400]))
        scored.append((float(sc) + 0.04 * overlap, c))
    scored.sort(key=lambda x: -x[0])
    return [c for _, c in scored[:k]]


# ---------- Detectors ----------
def canned_reply(ql):
    if re.search(
        r"^\s*(hi|hello|hey)\b|my name is|who are you|what can you do|how are you", ql
    ):
        return INTRO
    if re.search(r"\d\s*[\+\-\*x/]\s*\d", ql):
        return OFFTOPIC
    if re.search(
        r"prime minister|president|chief minister|governor", ql
    ) and not re.search(r"appoint|elect|article|how", ql):
        return OFFICE
    return None


def is_workplace(q):
    return any(
        w in q for w in ["office", "workplace", "boss", "colleague", "manager", "hr "]
    )


def is_stalking(q):
    return any(
        w in q for w in ["follow", "stalk", "chasing", "watching me", "contacting me"]
    )


def is_danger(q):
    return any(
        w in q
        for w in [
            "following",
            "follow me",
            "chasing",
            "knife",
            "gun",
            "attack",
            "threat",
            "hit me",
            "beat",
            "molest",
            "rape",
            "kidnap",
            "stalk",
            "blackmail",
            "unsafe",
            "scared",
            "danger",
            "behind me",
            "help me",
            "private photos",
        ]
    )


def is_product(q):
    # Used for consumer steps and helpline
    return any(
        w in q
        for w in [
            "fake",
            "product",
            "refund",
            "delivery",
            "seller",
            "defect",
            "counterfeit",
            "wrong item",
            "service provider",
            "extra",
        ]
    )


def is_fake(q):
    # Used only for the fake vs defective distinction
    return any(
        w in q for w in ["fake", "counterfeit", "defective", "substandard", "spurious"]
    )


def is_hack(q):
    return any(w in q for w in ["hack", "unauthorized access", "unauthorised access"])


def is_money(q):
    # "money" removed on purpose: refund questions are not cyber crimes
    return any(
        w in q
        for w in [
            "upi",
            "bank",
            "otp",
            "scam",
            "cheated",
            "fraud",
            "transaction",
            "card",
            "phishing",
            "debited",
        ]
    )


def is_cyber(q):
    return (
        is_hack(q)
        or is_money(q)
        or any(
            w in q for w in ["cyber", "identity", "password", "account", "instagram"]
        )
    )


def is_robbery(q):
    return any(w in q for w in ["robb", "theft", "steal", "snatch"])


def is_vague(q):
    return (
        len(q.split()) <= 6
        and any(w in q for w in ["hack", "cheat", "fraud", "scam"])
        and not any(p in q for p in PLATFORM_WORDS)
    )


def mode_of(ql):
    if is_danger(ql):
        return "danger"
    if re.search(
        r"punish|penalt|imprison|\bfine\b|time limit|how long|deadline|sentence", ql
    ):
        return "law"
    if re.match(
        r"^(what is|what are|what's|why|who appoints|who elects|define|meaning of|is |are )",
        ql,
    ):
        return "concept"
    return "victim"


def forced_chunks(ql):
    refs = []
    if is_hack(ql) or "instagram" in ql:
        refs += [
            ("Information Technology Act 2000", "Section 43"),
            ("Information Technology Act 2000", "Section 66"),
        ]
    if is_product(ql) or ("consumer" in ql and "complaint" in ql):
        refs += [("Consumer Protection Act 2019", "Section 69")]
    if "identity theft" in ql:
        refs += [("Information Technology Act 2000", "Section 66C")]
    if "personation" in ql:
        refs += [("Information Technology Act 2000", "Section 66D")]
    if "private" in ql and ("photo" in ql or "image" in ql):
        refs += [("Information Technology Act 2000", "Section 66E")]
    for pattern, pins in CONCEPT_PINS:
        if re.search(pattern, ql):
            refs += pins
    return [c for c in chunks if (c["act"], c["ref"]) in refs]


def helplines(q):
    lines = []
    if is_danger(q) or any(
        w in q
        for w in [
            "harass",
            "women",
            "woman",
            "girl",
            "abuse",
            "dowry",
            "domestic",
            "assault",
        ]
    ):
        lines.append(H["emergency"])
    if any(w in q for w in ["woman", "women", "girl", "harass", "dowry", "domestic"]):
        lines.append(H["women"])
    if is_workplace(q):
        lines.append(H["workplace"])
    if is_product(q) or "consumer" in q or "complaint" in q:
        lines.append(H["consumer"])
    if is_cyber(q) and not is_danger(q):
        lines.append(H["cyber"])
    return lines


def legal_basis(answer, pool):
    out, seen = [], set()
    for c in pool:
        if (
            re.search(r"\b" + re.escape(c["ref"]) + r"\b", answer)
            and (c["act"], c["ref"]) not in seen
        ):
            seen.add((c["act"], c["ref"]))
            out.append(f"{ACT_NAMES.get(c['act'], c['act'])}, {c['ref']}")
    return out[:3]


# ---------- Formats per mode ----------
FORMAT_LAW = (
    "Answer format (follow exactly, no labels):\n"
    "- Direct answer in 2-3 sentences, naming the section it comes from.\n"
    "- If it is a penalty, two lines: 'Imprisonment: ...' and 'Fine: ...', using only figures from the context. Write 'or both' only if the section says so.\n"
    "- Do not list related offences unless the user asked about them.\n"
    "- No steps, no helpline.\n"
)

FORMAT_VICTIM = (
    "Answer format (follow exactly, no labels other than the ones named):\n"
    "- Two plain sentences: what the law says and what the person is entitled to.\n"
    "- A line 'Immediate steps:' then 4-5 numbered, concrete actions, most urgent first, each on its own line.\n"
    "- Mention 1930 and the bank only if the person lost money or made a payment.\n"
    "- Mention 112 only if the person describes a physical threat.\n"
    "- If the platform is named (for example Instagram, Facebook, email), give platform-specific steps: use the app's hacked-account recovery option, check login activity and log out other devices, turn on two-factor authentication, secure the linked email and phone number, and report to the platform.\n"
    "- For a product or service problem, include: complain in writing to the seller or platform, and file a complaint with the appropriate Consumer Commission (District, State or National, depending on the claim value).\n"
    "- A line 'What may happen next:' with one sentence. Use 'may' or 'can', never promise a result.\n"
)

FORMAT_DANGER = (
    "The person may be in danger right now. Answer format (follow exactly, each heading on its own line):\n"
    "- Line 1: a calm instruction to move to a safe, crowded or well-lit place now and call 112 (181 if the person is a woman).\n"
    "- Line 2: one short sentence: they did the right thing by asking, and the law protects them.\n"
    "- Then 1-2 sentences on what the law says and what may happen to the other person.\n"
    "- A line 'Immediate steps:' with 4 numbered steps, each a real instruction: note the time, place and description of the person; do not confront them; share your live location with a trusted person; keep messages and call logs, and file an FIR at the nearest police station and ask for a free copy.\n"
    "- If the threat is online (repeated messages, tracking or private images), add one sentence that cybercrime.gov.in applies.\n"
    "- A line 'What may happen next:' with one sentence.\n"
)

FORMAT_CONCEPT = (
    "Answer format (follow exactly, no labels):\n"
    "- First sentence: the core definition, using the main Article or Section for this concept if it is in the context.\n"
    "- Then 2-3 short lines explaining it, with one real Indian example.\n"
    "- End with one line on why it matters to an ordinary citizen.\n"
    "- No steps, no helpline.\n"
)

RULES = (
    "Rules:\n"
    "- Questions about Indian law are in scope: general legal concepts, the Constitution, fundamental rights, courts, legal rights, safety, crimes, complaints, consumer problems and cyber or data issues. Answer these fully.\n"
    "- Only if the question is clearly unrelated to law, rights or safety, reply only with: "
    + OFFTOPIC
    + "\n"
    "- Never mention a dataset or documents in the reply. The source lines are added separately.\n"
    "- State a punishment, fine, time limit or amount only if it appears in the context or notes, and attach it to the section it comes from. Never mix figures from different sections.\n"
    "- Do not mention a section number unless it is in the context or notes.\n"
    "- Never use the term 'product liability'. Do not cite Section 83.\n"
    "- Write 'Consumer Protection Act, 2019', 'Information Technology Act, 2000' and 'Constitution of India'.\n"
    "- If the answer relies on Section 66A of the IT Act, say the Supreme Court struck it down in 2015 (Shreya Singhal case) and do not present it as currently in force.\n"
    "- Use careful words: 'may' or 'can', not 'will'.\n"
    "- Do not write helpline numbers. Only 112 (danger) and 1930 (money lost) may appear inside steps.\n"
    "- Do not write any general guidance disclaimer; it is added separately.\n"
    "- Keep the answer under 170 words. Answer in English.\n"
)


def extra_rules_for(ql):
    rules = ""
    if is_fake(ql):
        rules += (
            "- This question is about fake, counterfeit or defective goods. In the first sentence, distinguish "
            "fake or counterfeit goods (copies passed off as genuine) from defective goods (genuine goods with faults).\n"
        )
    if is_robbery(ql):
        rules += (
            "- Robbery or theft of physical property is not covered in the documents I have. Say: This offence is not covered "
            "in the documents I have. Please refer to the Bharatiya Nyaya Sanhita, 2023 or consult a lawyer. Do not give a section number or a punishment.\n"
        )
    if "directive" in ql or "article 37" in ql:
        rules += "- Directive Principles (Articles 36 to 51) are not enforceable in court. Say so.\n"
    return rules


def clean(ans, mode, ql):
    ans = re.sub(r"USED:.*$", "", ans, flags=re.S)
    ans = re.sub(r"\(General guidance[^)]*\)\.?", "", ans)
    ans = re.sub(r"Practical steps are general guidance[^\n]*", "", ans)
    if mode != "danger":
        ans = re.sub(r"[^.\n]*You did the right thing[^.\n]*\.?\s*", "", ans)
    ans = re.sub(r"[^.\n]*product liability[^.\n]*\.?\s*", "", ans, flags=re.I)
    ans = re.sub(r"[^.\n]*Section 83[^.\n]*\.?\s*", "", ans)
    ans = re.sub(
        r"[ \t]*(Immediate steps:|What may happen next:|Helpline:|Time limit:)",
        r"\n\n\1",
        ans,
    )
    ans = re.sub(r"\n{3,}", "\n\n", ans)
    return ans.strip()


def ask(question, k=10):
    ql = question.lower().strip()

    canned = canned_reply(ql)
    if canned:
        return canned, []

    mode = mode_of(ql)
    fmt = {"law": FORMAT_LAW, "concept": FORMAT_CONCEPT, "danger": FORMAT_DANGER}.get(
        mode, FORMAT_VICTIM
    )

    note_keys = []
    if is_workplace(ql):
        note_keys.append("workplace")
    if is_stalking(ql):
        note_keys.append("stalk")

    sources, pool = [], []
    if "workplace" not in note_keys:
        found = search(question, k)
        exact = []
        for kind, num in re.findall(
            r"\b(article|section)\s+(\d{1,3}[A-Za-z]?)\b", question, re.I
        ):
            ref = f"{kind.capitalize()} {num.upper()}"
            exact += [c for c in chunks if c["ref"] == ref]
        pinned = exact + [c for c in forced_chunks(ql) if c not in exact]
        if "constitution" in ql and "article 1" not in ql:
            pinned += [
                c
                for c in chunks
                if c["act"] == "Constitution of India"
                and c["ref"] == "Article 1"
                and c not in pinned
            ]
        sources = (pinned + [c for c in found if c not in pinned])[:7]

        pool = list(sources)
        for s in sources[:3]:
            extra = [c for c in chunks if c["ref"] == s["ref"] and c["act"] == s["act"]]
            for kind, num in re.findall(
                r"\b(section|article)s?\s+(\d{1,3}[A-Z]?)", s["text"], re.I
            ):
                ref = f"{kind.capitalize()} {num.upper()}"
                extra += [c for c in chunks if c["ref"] == ref and c["act"] == s["act"]]
            for c in extra:
                if c not in pool:
                    pool.append(c)
        pool = pool[:12]

    notes_text = ""
    if note_keys:
        notes_text = (
            "Reference notes (NOT in the documents, use for this answer):\n"
            + "\n".join(NOTES[n][0] for n in note_keys)
            + "\n\n"
        )
    context_text = "\n\n".join(f"[{s['act']}, {s['ref']}] {s['text']}" for s in pool)

    law_hint = ""
    if is_law_question(ql):
        law_hint = "This question IS about Indian law. Never refuse it. Answer it from the context using the format above.\n\n"

    prompt = (
        "You are a legal information assistant for ordinary people in India.\n\n"
        + law_hint
        + RULES
        + extra_rules_for(ql)
        + "\n"
        + fmt
        + "\n"
        + "Context:\n"
        + notes_text
        + context_text
        + "\n\n"
        + "Question: "
        + question
    )

    raw = generate(prompt)
    if not raw:
        return "The AI is busy right now. Please try again in a minute.", []

    refused = raw.strip().startswith(
        ("I am a legal information assistant", "I can't identify")
    )
    if refused and is_law_question(ql):
        retry = generate(
            prompt + "\n\nIMPORTANT: Answer the question above. Do not refuse."
        )
        if retry and not retry.strip().startswith(
            ("I am a legal information assistant", "I can't identify")
        ):
            raw = retry
        else:
            fb = fallback_from_context(pool)
            if fb:
                return (
                    fb
                    + "\n\n**Source (from indexed documents):** "
                    + (
                        f"{ACT_NAMES.get(pool[0]['act'], pool[0]['act'])}, {pool[0]['ref']}"
                    ),
                    pool[:3],
                )
            return (
                "I could not find this in the indexed documents. Please rephrase the question or consult a lawyer.",
                [],
            )

    if raw.strip().startswith("I am a legal information assistant"):
        return OFFTOPIC, []
    if raw.strip().startswith("I can't identify"):
        return OFFICE, []

    ans = clean(raw, mode, ql)
    if not ans:
        return "The AI is busy right now. Please try again in a minute.", []

    if (
        mode == "victim"
        and is_product(ql)
        and "Section 69" not in ans
        and "two years" not in ans.lower()
    ):
        ans += "\n\nTime limit: a complaint should be filed within two years of the cause of action (Consumer Protection Act, 2019, Section 69)."

    basis = legal_basis(ans, pool)
    if not basis and FIGURE_RE.search(ans) and sources:
        basis = [
            f"{ACT_NAMES.get(sources[0]['act'], sources[0]['act'])}, {sources[0]['ref']} (closest provision)"
        ]
    if not basis and not note_keys:
        for key, name in ACT_KEYS.items():
            if key in ql:
                basis = [f"{name} (named in question)"]
                break

    out = ans
    if basis:
        out += "\n\n**Source (from indexed documents):** " + "; ".join(basis)
    if note_keys:
        out += "\n\n**Reference (outside indexed documents, verify):** " + "; ".join(
            NOTES[n][1] for n in note_keys
        )
    if mode in ("victim", "danger"):
        out += "\n\n" + GENERAL_STEPS
    elif not basis and not note_keys:
        out += (
            "\n\n*Not found in the indexed documents. General guidance, please verify.*"
        )

    if mode in ("victim", "danger"):
        hl = helplines(ql)
        if hl:
            out += "\n\n**Helpline:**\n" + "\n".join(f"- {h}" for h in hl)

    if mode == "victim" and is_vague(ql):
        out += (
            "\n\n**To guide you better:** Was it a social media or email account, money from your bank or UPI, "
            "or personal data? Tell me and I will give you specific steps."
        )

    return out, sources[:3]


if __name__ == "__main__":
    while True:
        print(ask(input("Ask a legal question: "))[0])
