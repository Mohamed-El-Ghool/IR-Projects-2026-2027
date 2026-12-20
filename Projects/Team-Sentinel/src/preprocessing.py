import os
import re

from .config import STEMS_DIR, TOKENS_DIR

TOKEN_RE = re.compile(r"[a-z0-9]+")

_FALLBACK_STOPWORDS = set("""
i me my myself we our ours ourselves you your yours yourself yourselves he him his himself she her hers herself
it its itself they them their theirs themselves what which who whom this that these those am is are was were be
been being have has had having do does did doing a an the and but if or because as until while of at by for with
about against between into through during before after above below to from up down in out on off over under again
further then once here there when where why how all any both each few more most other some such no nor not only
own same so than too very s t can will just don should now d ll m o re ve y ain aren couldn didn doesn hadn hasn
haven isn ma mightn mustn needn shan shouldn wasn weren won wouldn
""".split())


def _load_stopwords():
    try:
        from nltk.corpus import stopwords
        return set(stopwords.words("english"))
    except Exception:
        try:
            import nltk
            nltk.download("stopwords", quiet=True)
            from nltk.corpus import stopwords
            return set(stopwords.words("english"))
        except Exception:
            return set(_FALLBACK_STOPWORDS)


STOPWORDS = _load_stopwords()


class _SimpleStemmer:
    SUFFIXES = [
        "ational", "ization", "fulness", "ousness", "iveness", "ations", "ation", "ingly",
        "ments", "ment", "ness", "ing", "edly", "ies", "ied", "ers", "est", "ed", "es", "er", "ly", "s"
    ]

    def stem(self, w):
        for suf in self.SUFFIXES:
            if w.endswith(suf) and len(w) - len(suf) >= 3:
                return w[:-len(suf)] + ("y" if suf in ("ies", "ied") else "")
        return w


def _make_stemmer():
    try:
        from nltk.stem.snowball import SnowballStemmer
        return SnowballStemmer("english")
    except Exception:
        return _SimpleStemmer()


class Preprocessor:
    def __init__(self, use_stop=True, use_stem=True):
        self.use_stop = use_stop
        self.use_stem = use_stem
        self.stop = STOPWORDS if use_stop else set()
        self.stemmer = _make_stemmer() if use_stem else None
        self._cache = {}

    def stem(self, w):
        if not self.stemmer:
            return w
        if w not in self._cache:
            self._cache[w] = self.stemmer.stem(w)
        return self._cache[w]

    def tokenize(self, text):
        return TOKEN_RE.findall(text.lower())

    def process(self, text):
        out = []
        for w in self.tokenize(text):
            if w in self.stop:
                continue
            out.append(self.stem(w))
        return out


def save_preprocessing_files(docs):
    os.makedirs(TOKENS_DIR, exist_ok=True)
    os.makedirs(STEMS_DIR, exist_ok=True)
    tok_pre = Preprocessor(True, False)
    stem_pre = Preprocessor(True, True)
    for d in docs:
        with open(os.path.join(TOKENS_DIR, d["file"]), "w", encoding="utf-8") as fh:
            fh.write(" ".join(tok_pre.process(d["text"])))
        with open(os.path.join(STEMS_DIR, d["file"]), "w", encoding="utf-8") as fh:
            fh.write(" ".join(stem_pre.process(d["text"])))