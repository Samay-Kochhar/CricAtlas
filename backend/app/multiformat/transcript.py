"""Review speech-to-text drafts against the local cricket catalog."""

import re
from collections import defaultdict
from dataclasses import dataclass
from difflib import SequenceMatcher

from backend.app.cricket_analytics.ontology import DIMENSIONS
from backend.app.multiformat.understanding import COMPETITIONS, STOP
from backend.app.services.metric_catalog import CATALOG
from backend.app.services.player_resolution import ALIASES

_TOKEN = re.compile(r"([^\W_]+(?:['’](?!s\b)[^\W_]+)*)(?:['’]s\b)?", re.I)
_QUANTITY_WORDS = {
    "least", "most", "more", "less", "fewer", "fewest", "minimum", "maximum",
    "exactly", "over", "under", "between", "one", "two", "three", "four", "five",
    "six", "seven", "eight", "nine", "ten", "eleven", "twelve", "thirteen",
    "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen",
    "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety",
    "hundred", "thousand", "million", "half", "point", "zero",
}
_PLAYER_STOP = STOP | _QUANTITY_WORDS | {"i", "phase", "phases", "face", "faze", "showing", "v"}
_METRIC_TERMS = (
    "strike rate", "batting average", "bowling average", "bowling economy",
    "economy", "economy rate", "average", "dot ball percentage", "boundary percentage",
    "runs", "wickets", "balls faced", "balls bowled", "fours", "sixes", "powerplay",
    "power play", "middle overs", "death overs", "stats",
    *(metric.label for metric in CATALOG.values()),
)
_FORMAT_ALIASES = {
    "ODI": ("ODIs", "one-day international", "one-day internationals"),
    "Test": ("Tests", "Test cricket", "Test matches"),
    "T20I": ("T20Is", "T20 I", "T20 Is", "T20 international", "T20 internationals"),
    "T20 domestic": ("domestic T20", "franchise T20"),
    "First-class domestic": ("first-class", "first-class cricket"),
    "The Hundred": (),
}
_BATTING = re.compile(r"\b(?:batting|batter|batsman|batswoman|balls faced|runs scored)\b", re.I)
_BOWLING = re.compile(r"\b(?:bowling|bowler|economy|balls bowled|wickets taken|wickets)\b", re.I)
_BREAKDOWN_TERMS = {name for name in DIMENSIONS if name.isalpha()}
_BREAKDOWN_WORDS = _BREAKDOWN_TERMS | {
    "phases", "overs", "ball", "balls", "match", "matches", "opponent",
    "opposition", "season", "seasons", "handedness", "shot", "shots",
}
_BREAKDOWN_SOUND_ALIKES = {"face": "phase", "faze": "phase"}
_FORMAT_SOUND_ALIKES = {
    ("odies",): "ODIs",
    ("otis",): "ODIs",
    ("oh", "dee", "eyes"): "ODIs",
    ("tee", "twenty", "eyes"): "T20Is",
    ("t20", "eye"): "T20I",
}
_SCOPE_AFTER = {"since", "from", "between", "in", "for", "with", "and", "or", "across"}
_BREAKDOWN_AFTER = {"in", "for", "with", "since", "from", "between"}
_SCOPE_CONNECTORS = {"in", "across"}
_CLAUSE_BREAK = re.compile(r"[.!?;\n]")


def _token(match):
    return match[1].casefold().replace("’", "'")


def _tokens(text):
    return tuple(_token(match) for match in _TOKEN.finditer(text))


def _bigrams(word):
    return {word[index:index + 2] for index in range(len(word) - 1)}


def _spoken_surname(word):
    return re.sub(r"(?<=[aeiou])h$", "", word.replace("oo", "u"))


def _join_initials(phrase):
    if len(phrase) >= 3 and all(len(word) == 1 and word.isalpha() for word in phrase[:2]):
        return ("".join(phrase[:2]), *phrase[2:])
    return phrase


def _single_spelling_edit(heard, expected):
    """Allow one letter insertion, removal, replacement or adjacent swap."""
    if len(heard) > len(expected):
        heard, expected = expected, heard
    if len(expected) - len(heard) == 1:
        return any(expected[:i] + expected[i + 1:] == heard for i in range(len(expected)))
    if len(expected) != len(heard):
        return False
    differences = [i for i, (a, b) in enumerate(zip(heard, expected)) if a != b]
    return len(differences) == 1 or (
        len(differences) == 2
        and differences[1] == differences[0] + 1
        and heard[differences[0]:differences[1] + 1] == expected[differences[0]:differences[1] + 1][::-1]
    )


@dataclass(frozen=True)
class DraftEdit:
    start: int
    end: int
    original: str
    options: tuple[str, ...]
    automatic: bool = False


@dataclass(frozen=True)
class VoiceDraft:
    text: str
    changes: tuple[DraftEdit, ...]
    choices: tuple[DraftEdit, ...]


class TranscriptCatalog:
    def __init__(self, players, competitions, *, aliases=(), participation=None, formats=()):
        # The database supplies (player_id, name) pairs. Plain names can also
        # be used when constructing a small catalog without database IDs.
        player_names = [(name, name) if isinstance(name, str) else name for name in players]
        competitions = tuple(competitions)
        self.participation = participation
        self.player_names = defaultdict(set)
        self.player_index = defaultdict(set)
        self.joined_names = defaultdict(set)
        self.surnames = defaultdict(set)
        self.spoken_surnames = defaultdict(set)
        self.name_words = set()
        self.term_index = defaultdict(set)
        self.exact_players = set()
        self.exact_terms = set()
        self.competition_names = {
            _tokens(name): name for name in competitions if _tokens(name)
        }
        self.competitions = self.competition_names.copy()
        for _, label, name in COMPETITIONS:
            if name in competitions:
                self.competitions[_tokens(label)] = name
        self.formats, format_labels = {}, {}
        for name in formats or _FORMAT_ALIASES:
            for label in (name, *_FORMAT_ALIASES.get(name, ())):
                self.formats[_tokens(label)] = name
                format_labels[_tokens(label)] = label
        self.exact_terms.update(self.competitions)
        self.exact_terms.update(self.formats)
        self.exact_terms.update(_tokens(label) for _, label, _ in COMPETITIONS)
        self.exact_terms.update(
            _tokens(label) for label in ("Big Bash", "women's Big Bash", "T20", "T20s", "Twenty20")
        )
        # Prefer the editor's spelling over a catalog label that differs only
        # in capitalization.
        self.metric_labels = {_tokens(label): label for label in reversed(_METRIC_TERMS)}
        self.metrics = set(self.metric_labels)
        self.exact_terms.update(self.metrics)
        self.exact_terms.update(
            (*phrase[:-1], phrase[-1] + "s")
            for phrase in self.metrics if phrase[-1] in {"rate", "average", "percentage"}
        )
        for phrase, label in {**self.competitions, **format_labels, **self.metric_labels}.items():
            if len(phrase) >= 2:
                for index, word in enumerate(phrase):
                    self.term_index[len(phrase), index, word].add((phrase, label))
        for player_id, label in (*player_names, *aliases):
            matches = list(_TOKEN.finditer(label))
            phrase = tuple(_token(match) for match in matches)
            if not phrase:
                continue
            self.exact_players.add(phrase)
            self.player_names[player_id].add((phrase, label))
            self.name_words.update(phrase)
            if len(phrase) >= 2:
                surname = phrase[-1]
                if len(surname) >= 5 and surname.isalpha():
                    self.spoken_surnames[_spoken_surname(surname)].add(
                        (player_id, surname, matches[-1][1])
                    )
                    for bigram in _bigrams(surname):
                        self.surnames[bigram].add((surname, matches[-1][1]))
                for index, word in enumerate(phrase):
                    for bigram in _bigrams(word):
                        self.player_index[len(phrase), index, bigram].add(player_id)
            if len(phrase) >= 3 and len(phrase[0]) >= 3:
                self.joined_names[phrase[0], "".join(phrase[1:])].add(label)
        self.term_lengths = sorted({key[0] for key in self.term_index}, reverse=True)
        # A given name used elsewhere in the register may be a familiar short
        # form. Protect it when it also matches an exact family name here.
        full_names = [phrase for phrase in self.exact_players if len(phrase) >= 2]
        given_names = {phrase[0] for phrase in full_names}
        self.exact_players.update(
            (name[:length], *surname)
            for name, *surname in full_names
            for length in range(max(3, len(name) - 3), len(name))
            if name[:length] in given_names
        )
        # The original ODI reader recognizes common spellings that differ from
        # the all-format player register. Preserve those spellings in a draft.
        self.exact_players.update(_tokens(name) for name in ALIASES.values())
        self.exact_players.update(_tokens(name) for name in ALIASES if " " in name)
        player_lengths = {key[0] for key in self.player_index}
        self.player_lengths = sorted(player_lengths | {size + 1 for size in player_lengths}, reverse=True)
        self.exact_lengths = sorted(
            {len(phrase) for phrase in self.exact_terms | self.exact_players} | set(self.player_lengths),
            reverse=True,
        )
        self.short_metrics = {
            size: [(phrase, label) for phrase, label in self.metric_labels.items() if len(phrase) == size]
            for size in (1, 2)
        }

    def review(self, transcript: str) -> VoiceDraft:
        edits = self._suggest_edits(transcript)
        changes = tuple(edit for edit in edits if edit.automatic)
        text = transcript
        for edit in reversed(changes):
            text = text[:edit.start] + edit.options[0] + text[edit.end:]
        return VoiceDraft(text, changes, tuple(edit for edit in edits if not edit.automatic))

    def suggestions(self, transcript: str) -> list[tuple[str, list[str]]]:
        return [(edit.original, list(edit.options)) for edit in self._suggest_edits(transcript)]

    def _suggest_edits(self, transcript):
        matches = list(_TOKEN.finditer(transcript))
        tokens = tuple(_token(match) for match in matches)
        protected = set()
        scopes, formats = set(), set()
        metric_starts, metric_ends, exact_name_ends, scope_starts = set(), set(), set(), set()
        for size in self.exact_lengths:
            for start in range(len(tokens) - size + 1):
                phrase = tokens[start:start + size]
                span = range(start, start + size)
                if not protected.intersection(span):
                    if phrase in self.formats:
                        formats.add(self.formats[phrase])
                        scope_starts.add(start)
                    elif phrase in self.competitions:
                        scopes.add(self.competitions[phrase])
                        scope_starts.add(start)
                exact_name = size > 1 and (
                    phrase in self.exact_players or _join_initials(phrase) in self.exact_players
                )
                if phrase in self.exact_terms or exact_name:
                    protected.update(span)
                if phrase in self.metrics and self._continuous(transcript, matches, start, span.stop):
                    metric_starts.add(start)
                    metric_ends.add(span.stop)
                if exact_name:
                    exact_name_ends.add(span.stop)

        exact_metric_ends = metric_ends.copy()
        exact_context = metric_starts | scope_starts
        edits = []
        edited = set()
        # Establish local cricket context before considering formats and breakdowns,
        # including recognized metric suggestions that still require confirmation.
        term_edits = self._term_edits(
            transcript, matches, tokens, protected, exact_metric_ends, exact_name_ends,
            bool(scopes or formats),
        )
        for start, end, options, is_metric in term_edits:
            if edited.intersection(range(start, end)):
                continue
            automatic = len(options) == 1 and self._clear_competition(
                transcript, matches, tokens, start, end, options[0], exact_metric_ends,
            )
            edits.append(self._edit(transcript, matches, start, end, options, automatic, possessive=False))
            if automatic:
                scopes.add(self.competition_names[_tokens(options[0])])
            protected.update(range(start, end))
            edited.update(range(start, end))
            if is_metric:
                metric_starts.add(start)
                metric_ends.add(end)

        scope_anchors = metric_ends | exact_name_ends
        for start, word in enumerate(tokens):
            by = start - (2 if start >= 2 and tokens[start - 1] == "innings" else 1)
            if (
                by in metric_ends and tokens[by] == "by"
                and self._continuous(transcript, matches, by - 1, start + 1)
            ):
                if word in _BREAKDOWN_WORDS:
                    scope_anchors.add(start + 1)
                elif (
                    start not in protected and word.isalpha() and not self._quantity(word)
                    and matches[start].end() == matches[start].end(1)
                    and self._has_tail(transcript, matches, tokens, start + 1, _BREAKDOWN_AFTER)
                ):
                    options, clear = self._breakdown(word)
                    if options:
                        edits.append(self._edit(
                            transcript, matches, start, start + 1, options,
                            clear and by in exact_metric_ends,
                        ))
                        protected.add(start)
                        scope_anchors.add(start + 1)

            if start == 0 or word not in _SCOPE_CONNECTORS:
                continue
            anchor = start if start in scope_anchors else self._venue_anchor(
                transcript, matches, tokens, start, scope_anchors,
            )
            if anchor is None:
                continue
            for phrase, label in _FORMAT_SOUND_ALIKES.items():
                end = start + 1 + len(phrase)
                if (
                    tokens[start + 1:end] != phrase
                    or _tokens(label) not in self.formats
                    or phrase in self.exact_terms or phrase in self.exact_players
                    or not self._continuous(transcript, matches, anchor - 1, end)
                    or any(match.end() != match.end(1) for match in matches[start + 1:end])
                    or edited.intersection(range(start + 1, end))
                    or not self._has_tail(transcript, matches, tokens, end, _SCOPE_AFTER)
                ):
                    continue
                # Only the established, distinctive ODI spelling can be
                # automatic, and only beside an exact metric at clause end.
                automatic = (
                    phrase == ("odies",) and anchor in exact_metric_ends
                    and end == len(tokens) and not formats and not scopes
                )
                edits.append(self._edit(transcript, matches, start + 1, end, (label,), automatic))
                protected.update(range(start + 1, end))
                if automatic:
                    formats.add(self.formats[_tokens(label)])

        role = self._role(transcript)
        players = self._player_candidates(transcript, matches, tokens, protected)
        evidence = None
        if players and self.participation and (scopes or formats or role):
            ids = {player_id for _, _, ranked in players for player_id in ranked}
            evidence = self.participation(ids, formats, scopes)
        # Resolve overlapping guesses by the strength of the spelling, rather
        # than letting a weaker longer guess hide a strong shorter one.
        players.sort(key=lambda item: (-max(entry[0] for entry in item[2].values()), item[0]))
        for start, end, ranked in players:
            span = range(start, end)
            if protected.intersection(span):
                continue
            options, automatic = self._rank_players(
                ranked, evidence, role, tokens[start:end], bool(scopes or formats),
            )
            if not options:
                continue
            automatic = automatic and any(
                not _CLAUSE_BREAK.search(
                    transcript, matches[min(start, i)].end(), matches[max(end - 1, i)].start(),
                )
                for i in exact_context
            )
            if (
                not automatic and end in metric_starts
                and self._continuous(transcript, matches, end - 1, end + 1)
                and all(match.end() == match.end(1) for match in matches[start:end])
            ):
                # An apostrophe may have been lost in transcription. Restore
                # the possessive as an option if the rest of the name is exact.
                options = tuple(
                    option + "'" + tokens[end - 1][-1]
                    if _tokens(option) == (*tokens[start:end - 1], tokens[end - 1][:-1])
                    and tokens[end - 1].endswith("s")
                    else option for option in options
                )
            edits.append(self._edit(transcript, matches, start, end, options, automatic))
            protected.update(span)

        for start, word in enumerate(tokens):
            if start in protected or self._quantity(word) or word in _PLAYER_STOP:
                continue
            end = start + 2
            if (
                end <= len(tokens) and metric_ends
                and start + 1 not in protected
                and self._continuous(transcript, matches, start, end)
            ):
                joined = self.joined_names.get(tokens[start:end], ())
                if joined:
                    options = tuple(sorted(joined, key=lambda label: (label.casefold(), label)))[:3]
                    edits.append(self._edit(transcript, matches, start, end, options, False))
                    protected.update(range(start, end))
                    continue
            if (
                len(word) >= 5 and word.isalpha() and word not in self.name_words
                and start > 0 and start + 1 in exact_context
                and tokens[start - 1] in {"show", "is", "did", "was", "for", "about"}
                and self._continuous(transcript, matches, start, start + 2)
            ):
                spoken = self.spoken_surnames.get(_spoken_surname(word), set())
                restore_possessive = not spoken and word.endswith("s") and matches[start].end() == matches[start].end(1)
                if restore_possessive:
                    spoken = self.spoken_surnames.get(_spoken_surname(word[:-1]), set())
                if len(spoken) == 1:
                    _, _, label = next(iter(spoken))
                    if restore_possessive:
                        label += "'s"
                    edits.append(self._edit(transcript, matches, start, start + 1, (label,), True))
                    protected.add(start)
                    continue
            if (
                len(word) < 5 or not word.isalpha() or word in self.name_words
                or not metric_ends or start == 0
                or (matches[start].end() == matches[start].end(1) and tokens[start - 1] != "did")
            ):
                continue
            surnames = set().union(*(self.surnames.get(bigram, ()) for bigram in _bigrams(word)))
            labels = {
                label for name, label in surnames if _single_spelling_edit(word, name)
            }
            options = tuple(sorted(labels, key=lambda label: (label.casefold(), label)))[:3]
            if options:
                edits.append(self._edit(transcript, matches, start, start + 1, options, False))
                protected.add(start)

        # A displaced possessive can leave a near miss immediately after a name.
        for edit in tuple(edits):
            if not re.search(r"['’]s\s", edit.original, re.I):
                continue
            start = next(i for i, match in enumerate(matches) if match.start() == edit.start)
            index = start + len(_tokens(edit.original))
            if index in protected or index + 1 >= len(tokens) or tokens[index + 1] not in {"in", "for"}:
                continue
            word = tokens[index]
            if (word,) in self.exact_terms or self._quantity(word):
                continue
            options = tuple(sorted(
                term[0] for term in self.metrics
                if len(term) == 1 and SequenceMatcher(None, word, term[0]).ratio() >= 0.88
            ))
            if len(options) == 1:
                edits.append(self._edit(transcript, matches, index, index + 1, options, False))
                protected.add(index)
        return sorted(edits, key=lambda edit: edit.start)

    def _term_edits(self, transcript, matches, tokens, protected, metric_ends, name_ends, has_scope):
        for size in (*self.term_lengths, 1):
            for start in range(len(tokens) - size + 1):
                end = start + size
                phrase = tokens[start:end]
                if (
                    phrase in self.exact_terms or not self._continuous(transcript, matches, start, end, names=True)
                    or all(index in protected for index in range(start, end))
                ):
                    continue
                scoped = start > 0 and tokens[start - 1] in _SCOPE_CONNECTORS | {"the"}
                before_scope = end < len(tokens) and tokens[end] in _SCOPE_CONNECTORS
                after_possessive = start > 0 and matches[start - 1].end() != matches[start - 1].end(1)
                candidates = set().union(*(
                    self.term_index.get((size, i, word), ()) for i, word in enumerate(phrase)
                ))
                if size in self.short_metrics and (
                    has_scope or start in name_ends or metric_ends or before_scope or scoped
                ):
                    candidates.update(self.short_metrics[size])
                ranked = []
                for candidate, label in candidates:
                    differences = [i for i, (a, b) in enumerate(zip(phrase, candidate)) if a != b]
                    is_metric = candidate in self.metrics
                    if (
                        not differences or any(start + i in protected for i in differences)
                        or any(self._quantity(phrase[i]) or self._quantity(candidate[i]) for i in differences)
                        or any(matches[start + i].end() != matches[start + i].end(1) for i in differences)
                        or (candidate in self.formats and not scoped)
                    ):
                        continue
                    scores = [SequenceMatcher(None, phrase[i], candidate[i]).ratio() for i in differences]
                    if len(differences) == 2 and size == 2 and is_metric:
                        if min(scores) >= 0.75 and sum(scores) >= 1.68:
                            ranked.append((sum(scores) / 2, label, True))
                    elif len(differences) == 1:
                        i = differences[0]
                        if size == 1 and not (
                            start in name_ends or after_possessive or before_scope
                        ):
                            continue
                        minimum = 0.70
                        if is_metric and phrase[i][0] == candidate[i][0] and size > 1:
                            minimum = 0.42
                        if size == 1 and scores[0] < 0.80 and not _single_spelling_edit(phrase[i], candidate[i]):
                            continue
                        if scores[0] >= minimum and (
                            not is_metric or scores[0] >= 0.80 or has_scope
                            or metric_ends or start in name_ends or before_scope or after_possessive
                        ):
                            ranked.append((scores[0], label, is_metric))
                if ranked:
                    ranked.sort(key=lambda item: (-item[0], item[1].casefold(), item[1]))
                    options = tuple(dict.fromkeys(
                        label for score, label, _ in ranked if score >= ranked[0][0] - 0.16
                    ))[:3]
                    yield start, end, options, ranked[0][2]

    @classmethod
    def _venue_anchor(cls, transcript, matches, tokens, start, scope_anchors):
        # A short proper name in "at <venue> in <format>" may sit between a
        # metric and its format. Keep the whole phrase inside one clause.
        for at in range(max(1, start - 6), start - 2):
            if at not in scope_anchors or tokens[at] != "at":
                continue
            first = at + 2 if tokens[at + 1] == "the" else at + 1
            venue = matches[first:start]
            if (
                2 <= len(venue) <= 4
                and all(match[1][0].isupper() for match in venue)
                and cls._continuous(transcript, matches, at - 1, start + 1)
            ):
                return at
        return None

    def _clear_competition(self, transcript, matches, tokens, start, end, label, metric_ends):
        candidate = _tokens(label)
        if candidate not in self.competition_names or len(candidate) < 3 or start == 0:
            return False
        connector = start - (2 if tokens[start - 1] == "the" else 1)
        if (
            connector < 0 or tokens[connector] != "in"
            or not self._continuous(transcript, matches, connector, end)
            or not self._has_tail(transcript, matches, tokens, end, _SCOPE_AFTER)
            or not any(
                index <= connector and not _CLAUSE_BREAK.search(
                    transcript, matches[index - 1].end(), matches[connector].start(),
                )
                for index in metric_ends
            )
        ):
            return False
        # Compare whole words here so a missing possessive is counted as a
        # separate change, even though lookup ignores possessive endings.
        heard_words = [match[0].casefold().replace("’", "'") for match in matches[start:end]]
        expected_words = [match[0].casefold().replace("’", "'") for match in _TOKEN.finditer(label)]
        differences = [(left, right) for left, right in zip(heard_words, expected_words) if left != right]
        if len(differences) != 1:
            return False
        heard, expected = differences[0]
        return min(len(heard), len(expected)) >= 5 and heard[0] == expected[0] and _single_spelling_edit(heard, expected)

    @classmethod
    def _has_tail(cls, transcript, matches, tokens, end, allowed):
        return end == len(tokens) or (
            tokens[end] in allowed and cls._continuous(transcript, matches, end - 1, end + 1)
        )

    @staticmethod
    def _breakdown(word):
        if word in _BREAKDOWN_SOUND_ALIKES:
            return (_BREAKDOWN_SOUND_ALIKES[word],), True
        ranked = sorted(
            ((SequenceMatcher(None, word, term).ratio(), term) for term in _BREAKDOWN_TERMS),
            key=lambda pair: (-pair[0], pair[1]),
        )
        best = ranked[0][0]
        options = tuple(term for score, term in ranked if score >= 0.80 and best - score <= 0.10)
        # An adjacent swap is often a typo. Other near matches may be real
        # cricket words, such as "chase", and should stay suggestions.
        clear = len(options) == 1 and any(
            word[:i] + word[i:i + 2][::-1] + word[i + 2:] == options[0]
            for i in range(len(word) - 1)
        )
        return options, clear

    def _player_candidates(self, transcript, matches, tokens, protected):
        spans = []
        for size in self.player_lengths:
            for start in range(len(tokens) - size + 1):
                end = start + size
                if protected.intersection(range(start, end)) or not self._continuous(transcript, matches, start, end, names=True):
                    continue
                phrase = _join_initials(tokens[start:end])
                split_initials = len(phrase) != size
                if any(word in _PLAYER_STOP or self._quantity(word) for word in phrase):
                    continue
                ids = set()
                for index, word in enumerate(phrase):
                    for bigram in _bigrams(word):
                        ids.update(self.player_index.get((len(phrase), index, bigram), ()))
                ranked = {}
                for player_id in ids:
                    for alias, label in self.player_names[player_id]:
                        if len(alias) != len(phrase) or (split_initials and phrase[0] != alias[0]):
                            continue
                        result = self._score_name(phrase, alias)
                        if result is None:
                            continue
                        score, clear = result
                        entry = (score, clear and not split_initials, label)
                        previous = ranked.get(player_id)
                        if previous is None or (-score, not clear, label.casefold(), label) < (
                            -previous[0], not previous[1], previous[2].casefold(), previous[2]
                        ):
                            ranked[player_id] = entry
                if ranked:
                    spans.append((start, end, ranked))
        return spans

    @staticmethod
    def _score_name(heard, alias):
        if (
            len(heard) == 2 and len(alias[0]) == 1 and len(heard[0]) >= 3
            and heard[0].startswith(alias[0]) and len(alias[-1]) >= 5
            and _single_spelling_edit(heard[-1], alias[-1])
        ):
            # The register sometimes supplies only a first initial. That
            # supports a surname suggestion but cannot verify a given name.
            return 0.75, False
        differences = [(a, b) for a, b in zip(heard, alias) if a != b]
        if not differences or any(min(len(a), len(b)) < 3 for a, b in differences):
            return None
        scores = [SequenceMatcher(None, a, b).ratio() for a, b in differences]
        score = (sum(scores) + len(heard) - len(scores)) / len(heard)
        if len(scores) == 1:
            a, b = differences[0]
            if scores[0] >= (0.42 if a[0] == b[0] else 0.70):
                same_sound = a == heard[-1] and b == alias[-1] and (
                    _spoken_surname(a) == _spoken_surname(b)
                    or a.endswith("s") and _spoken_surname(a[:-1]) == _spoken_surname(b)
                )
                clear = (scores[0] >= 0.88 or _single_spelling_edit(a, b) or same_sound) and a != b + "s"
                return score, clear
            if len(heard) == 2 and heard[0] == alias[0] and len(heard[0]) >= 4:
                # Matching a given name alone can offer a scoped choice.
                return 0.49, False
        elif min(scores) >= 0.56 and score >= 0.68:
            return score, (min(scores) >= 0.60 and score >= 0.75)
        return None

    @staticmethod
    def _rank_players(ranked, evidence, role, heard, has_scope):
        best = max(entry[0] for entry in ranked.values())
        nearby = [(player_id, entry) for player_id, entry in ranked.items() if best - entry[0] <= 0.13]
        if evidence is not None:
            scoped = [(player_id, entry) for player_id, entry in nearby if evidence.get(player_id)]
            matching = [item for item in scoped if role in evidence[item[0]]] if role else scoped
            nearby = matching or scoped or nearby
            if not scoped and not any(entry[1] for _, entry in nearby):
                return (), False
        elif best < 0.50:
            return (), False
        nearby.sort(key=lambda item: (-item[1][0], item[1][2].casefold(), item[1][2]))
        if nearby[0][1][0] < 0.50:
            if evidence is None or len(nearby) != 1 or not evidence.get(nearby[0][0]):
                return (), False
        options = tuple(dict.fromkeys(entry[2] for _, entry in nearby))[:3]
        winner_id, (score, clear, label) = nearby[0]
        roles = evidence.get(winner_id, ()) if evidence is not None else ()
        supported = evidence is None or (role in roles if role else bool(roles))
        expected = _tokens(label)
        clear = clear or (
            has_scope and role in roles and len(heard) == len(expected) == 2
            and heard[1] == expected[1] and min(len(heard[0]), len(expected[0])) >= 4
            and heard[0][:2] == expected[0][:2]
            and abs(len(heard[0]) - len(expected[0])) <= 2
        )
        return options, len(nearby) == 1 and clear and supported and best - score <= 0.08

    @staticmethod
    def _role(transcript):
        batting = bool(_BATTING.search(transcript))
        bowling = bool(_BOWLING.search(transcript))
        if batting != bowling:
            return "batting" if batting else "bowling"
        return None

    @staticmethod
    def _quantity(word):
        return word in _QUANTITY_WORDS or any(char.isdigit() for char in word)

    @staticmethod
    def _continuous(transcript, matches, start, end, *, names=False):
        return all(
            re.fullmatch(r"[\s-]+" if names else r"\s+", transcript[left.end():right.start()])
            for left, right in zip(matches[start:end - 1], matches[start + 1:end])
        )

    @staticmethod
    def _edit(transcript, matches, start, end, options, automatic, *, possessive=True):
        first, last = matches[start], matches[end - 1]
        original = transcript[first.start():last.end()]
        if possessive:
            possessives = [
                transcript[match.end(1):match.end()] for match in matches[start:end]
                if match.end() != match.end(1)
            ]
            if possessives:
                options = tuple(option + possessives[-1] for option in options)
        if "’" in original:
            options = tuple(option.replace("'", "’") for option in options)
        return DraftEdit(first.start(), last.end(), original, options, automatic)
