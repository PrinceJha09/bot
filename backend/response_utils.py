import re
from random import choice


def _has_word(text, phrase):
    escaped = re.escape(phrase.lower())
    pattern = r"(?<![a-z0-9])" + escaped + r"(?![a-z0-9])"
    return re.search(pattern, text.lower()) is not None


def detect_response_language(question):
    q = (question or "").strip()
    if not q:
        return "english"

    if re.search(r"[\u0900-\u097F]", q):
        return "hindi"

    q_lower = q.lower()
    hinglish_markers = [
        "kya",
        "ka",
        "ke",
        "ki",
        "hai",
        "hain",
        "mujhe",
        "batao",
        "bataye",
        "kaunsa",
        "kaunse",
        "sem",
        "mein",
        "wala",
        "wali",
        "karun",
        "chahiye",
        "poochho",
    ]
    if sum(1 for marker in hinglish_markers if _has_word(q_lower, marker)) >= 2:
        return "hinglish"

    return "english"


def localized_text(question, english, hindi, hinglish=None):
    lang = detect_response_language(question)
    if lang == "hindi":
        return hindi
    if lang == "hinglish":
        return hinglish or hindi
    return english


FOLLOW_UP_QUESTIONS = {
    "faculty": {
        "english": [
            "Do you want their email, research interests, or publication details next?",
            "Should I show more profile details for this faculty member?",
            "Would you like to see their recent papers or teaching engagements?",
        ],
        "hindi": [
            "क्या आप इनके email, research interests, या publications देखना चाहेंगे?",
            "क्या मैं इस faculty member की और profile details दिखाऊं?",
            "क्या आप इनके recent papers या teaching engagements देखना चाहेंगे?",
        ],
        "hinglish": [
            "Kya aap inka email, research interests, ya publications dekhna chahenge?",
            "Kya main is faculty member ki aur profile details dikhaun?",
            "Inke recent papers ya teaching engagements dekhne hain?",
        ],
    },
    "subject": {
        "english": [
            "Do you want details for any one of these faculty members?",
            "Should I narrow this by department, course code, or year?",
            "Would you like research-interest matches only, or actual teaching records only?",
        ],
        "hindi": [
            "क्या आप इनमें से किसी एक faculty member की details चाहते हैं?",
            "क्या मैं इसे department, course code, या year से narrow करूं?",
            "क्या आपको सिर्फ research-interest matches चाहिए या actual teaching records?",
        ],
        "hinglish": [
            "Inme se kisi ek faculty member ki details chahiye?",
            "Isko department, course code, ya year se narrow karun?",
            "Sirf research-interest matches chahiye ya actual teaching records?",
        ],
    },
    "syllabus": {
        "english": [
            "Do you want credits, electives, or another semester from this program?",
            "Should I show the next semester too?",
            "Would you like me to filter this to core courses or electives?",
        ],
        "hindi": [
            "क्या आप इसी program के credits, electives, या कोई और semester देखना चाहेंगे?",
            "क्या मैं next semester भी दिखाऊं?",
            "क्या इसे core courses या electives तक filter करूं?",
        ],
        "hinglish": [
            "Isi program ke credits, electives, ya koi aur semester dekhna hai?",
            "Next semester bhi dikhaun?",
            "Isko core courses ya electives tak filter karun?",
        ],
    },
    "academic_program": {
        "english": [
            "Do you want the syllabus or admission route for one of these programs?",
            "Should I open up details for any specific program?",
            "Would you like semester-wise course structure for one of these?",
        ],
        "hindi": [
            "क्या आप इनमें से किसी program का syllabus या admission route चाहते हैं?",
            "क्या मैं किसी specific program की details खोलूं?",
            "क्या आप इनमें से किसी का semester-wise course structure देखना चाहेंगे?",
        ],
        "hinglish": [
            "Inme se kisi program ka syllabus ya admission route chahiye?",
            "Kisi specific program ki details kholun?",
            "Inme se kisi ka semester-wise course structure dekhna hai?",
        ],
    },
    "department": {
        "english": [
            "Do you want labs, faculty, programs, or syllabus details for this department?",
            "Should I show related faculty or academic programs next?",
            "Would you like more details from this department page?",
        ],
        "hindi": [
            "क्या आप इस department के labs, faculty, programs, या syllabus details चाहते हैं?",
            "क्या मैं related faculty या academic programs दिखाऊं?",
            "क्या आप इस department page से और details देखना चाहेंगे?",
        ],
        "hinglish": [
            "Is department ke labs, faculty, programs, ya syllabus details chahiye?",
            "Related faculty ya academic programs dikhaun?",
            "Is department page se aur details dekhna hai?",
        ],
    },
    "general": {
        "english": [
            "Do you want me to look up a related faculty member, program, or syllabus next?",
            "Should I search for a more specific detail from this result?",
            "Would you like a shorter summary or more detailed records?",
        ],
        "hindi": [
            "क्या मैं related faculty, program, या syllabus next खोजूं?",
            "क्या मैं इस result से कोई और specific detail search करूं?",
            "क्या आपको shorter summary चाहिए या detailed records?",
        ],
        "hinglish": [
            "Related faculty, program, ya syllabus next search karun?",
            "Is result se koi aur specific detail search karun?",
            "Shorter summary chahiye ya detailed records?",
        ],
    },
}

LAST_FOLLOW_UP_BY_TYPE = {}


def get_follow_up_question(question=None, follow_up_type=None):
    lang = detect_response_language(question)
    key = follow_up_type if follow_up_type in FOLLOW_UP_QUESTIONS else "general"
    pool_key = (key, lang)
    options = FOLLOW_UP_QUESTIONS[key][lang]
    last_follow_up = LAST_FOLLOW_UP_BY_TYPE.get(pool_key)
    selectable = [item for item in options if item != last_follow_up] or options
    follow_up = choice(selectable)
    LAST_FOLLOW_UP_BY_TYPE[pool_key] = follow_up
    return follow_up


def append_follow_up_question(answer, question=None, follow_up_type=None):
    answer = (answer or "").rstrip()
    if not answer:
        return answer

    negative_markers = [
        "mujhe",
        "i couldn't find",
        "i could not find",
        "not available",
        "not found",
        "didn't find",
        "do you mean",
    ]
    answer_lower = answer.lower()
    if any(marker in answer_lower for marker in negative_markers):
        return answer

    last_line = next((line.strip() for line in reversed(answer.splitlines()) if line.strip()), "")
    if last_line.endswith("?"):
        return answer

    follow_up = get_follow_up_question(question, follow_up_type)
    if follow_up in answer:
        return answer
    return answer + "\n\n" + follow_up
