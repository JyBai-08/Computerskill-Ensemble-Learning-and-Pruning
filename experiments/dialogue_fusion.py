"""Select source utterances under a word budget using evidence from drafts."""

from collections import Counter
from math import log1p
import re


WORD = re.compile(r"[A-Za-z]+(?:['’\-][A-Za-z]+)*|\d+(?::\d+)?")
STOP = frozenset("a an and are as at be been but by can did do does for from had has have he her him his i if in is it its me my of on or our she so that the their them then there they this to up us was we were what when where which who will with would you your yes no ok okay hi hey".split())


def words(text):
    return [word.casefold() for word in WORD.findall(text)]


def content_words(text):
    return set(words(text)) - STOP


def turns(dialogue):
    return [line.strip() for line in dialogue.splitlines() if ':' in line and line.partition(':')[2].strip()]


def fusion_problem(dialogue, drafts, limit):
    lines = turns(dialogue)
    terms = [content_words(line.partition(':')[2]) for line in lines]
    frequency = Counter(term for turn in terms for term in turn)
    votes = Counter(term for draft in drafts for term in content_words(draft))
    weights = {term: log1p(len(lines) / count) * (1 + 2 * votes[term]) for term, count in frequency.items()}
    # Stable term ordering makes floating-point sums reproducible across processes.
    terms = [frozenset(tokens) for tokens in terms]
    candidates = [(i, len(words(line)), tokens) for i, (line, tokens) in enumerate(zip(lines, terms, strict=True))
                  if tokens and 0 < len(words(line)) <= limit]
    return lines, candidates, weights


def marginal(tokens, weights):
    return sum(weights[token] for token in sorted(tokens))


def exact_cover(candidates, weights, limit):
    best = (0., 0, ())

    def visit(start, covered, cost, value, chosen):
        nonlocal best
        if value > best[0] + 1e-10 or (abs(value - best[0]) <= 1e-10 and cost < best[1]):
            best = (value, cost, chosen)
        for position in range(start, len(candidates)):
            index, length, tokens = candidates[position]
            added = tokens - covered
            if cost + length <= limit and added:
                visit(position + 1, covered | tokens, cost + length,
                      value + marginal(added, weights), (*chosen, index))

    visit(0, frozenset(), 0, 0., ())
    return best[2], best[0]


def greedy_cover(candidates, weights, limit):
    chosen, covered, value = [], frozenset(), 0.
    while True:
        feasible = [(marginal(tokens - covered, weights) / length, -index, length, tokens)
                    for index, length, tokens in candidates if length <= limit and tokens - covered]
        if not feasible:
            return tuple(sorted(chosen)), value
        ratio, neg_index, length, tokens = max(feasible)
        chosen.append(-neg_index)
        covered |= tokens
        limit -= length
        value += ratio * length


def render(lines, chosen):
    return ' '.join(line if line[-1] in '.!?' else f'{line}.' for line in (lines[index] for index in chosen))
