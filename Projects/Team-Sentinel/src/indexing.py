import re
from collections import Counter

_BOOL_TOKEN = re.compile(r"\(|\)|[A-Za-z0-9]+")


class BooleanQueryError(ValueError):
    pass


def build_inverted_index(doc_tokens):
    index = {}
    for doc_id, tokens in enumerate(doc_tokens):
        for term, tf in Counter(tokens).items():
            index.setdefault(term, {})[doc_id] = tf
    return index


def build_term_document_matrix(inverted, n_docs):
    return {t: [1 if d in postings else 0 for d in range(n_docs)] for t, postings in inverted.items()}


def boolean_search(query, inverted, n_docs, pre):
    tokens = _BOOL_TOKEN.findall(query)
    if not tokens:
        raise BooleanQueryError("Empty Boolean query.")
    universe = set(range(n_docs))
    pos = 0

    def peek():
        return tokens[pos] if pos < len(tokens) else None

    def is_op(tok, name):
        return tok is not None and tok.upper() == name

    def parse_or():
        nonlocal pos
        result = parse_and()
        while is_op(peek(), "OR"):
            pos += 1
            result = result | parse_and()
        return result

    def parse_and():
        nonlocal pos
        result = parse_not()
        while True:
            tok = peek()
            if is_op(tok, "AND"):
                pos += 1
                result = result & parse_not()
            elif tok is not None and tok != ")" and not is_op(tok, "OR"):
                result = result & parse_not()
            else:
                break
        return result

    def parse_not():
        nonlocal pos
        if is_op(peek(), "NOT"):
            pos += 1
            return universe - parse_not()
        return parse_atom()

    def parse_atom():
        nonlocal pos
        tok = peek()
        if tok is None:
            raise BooleanQueryError("Query ended unexpectedly.")
        pos += 1
        if tok == "(":
            result = parse_or()
            if peek() != ")":
                raise BooleanQueryError("Missing closing parenthesis.")
            pos += 1
            return result
        if tok == ")" or tok.upper() in ("AND", "OR"):
            raise BooleanQueryError(f"Unexpected '{tok}'.")
        stems = pre.process(tok)
        if not stems:
            return set()
        return set(inverted.get(stems[0], {}).keys())

    result = parse_or()
    if pos != len(tokens):
        raise BooleanQueryError(f"Unexpected '{tokens[pos]}'.")
    return sorted(result)