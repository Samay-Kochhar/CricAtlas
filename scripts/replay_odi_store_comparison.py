"""Replay saved ODI chats offline and compare complete answers from compatible stores."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack, contextmanager
from dataclasses import replace
import json
import logging
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import duckdb

from backend.app.config import AppConfig
from scripts import odi_correctness_gate, release_regression
from scripts.compare_odi_stores import DEFAULT_OUTPUT, checked_file, checked_output
from scripts.replay_planner_capture import captured_responses, replay_case


@contextmanager
def replay_session(database: Path, mode: str):
    """Keep the normal chat service and player index warm within one reader mode."""
    open_client = odi_correctness_gate._chat_client
    app_config = AppConfig.from_env
    with TemporaryDirectory() as scratch, patch.dict(os.environ, {
        'MULTIFORMAT_DUCKDB_PATH': str(Path(scratch) / 'unused.duckdb'),
        'UNANSWERED_BACKLOG_PATH': str(Path(scratch) / 'unused.jsonl'),
        'CRICATLAS_ASK_FOR_FORMAT': 'false',
    }), patch('backend.app.config._load_repo_env'), patch.object(
        AppConfig, 'from_env', side_effect=lambda: replace(app_config(), duckdb_path=database)
    ):
        # Enter lazily inside replay_case so it first installs the recorded model client.
        with ExitStack() as stack:
            client = None

            @contextmanager
            def reuse_client(requested_mode: str):
                nonlocal client
                if requested_mode != mode:
                    raise ValueError(f'Unexpected planner mode: {requested_mode}')
                if client is None:
                    client = stack.enter_context(open_client(mode))
                yield client

            with patch.object(odi_correctness_gate, '_chat_client', reuse_client):
                yield


def answer(turn: dict) -> dict:
    evidence = turn['displayed_answer_evidence']
    return {
        'question': turn['user_input'],
        'resolved_question': turn['resolved_input'],
        'conversation_state': turn['conversation_state_output'],
        'plan': turn['compiled_plan'],
        'response': turn['response'],
        'tables': evidence['tables'],
        'summaries': evidence['summaries'],
        'clarification_options': evidence['clarification_options'],
    }


def jobs_for_manifest(root: Path, capture_root: Path, priority_benchmark: Path | None, selected: set[str]):
    skipped = []
    jobs = defaultdict(list)
    for corpus in release_regression.load_yaml(checked_file(root / 'tests/evals/regression/manifest.yaml'))['corpora']:
        if selected and corpus['name'] not in selected:
            continue
        capture = checked_output(root / corpus['capture'])
        if not capture.is_file():
            capture = checked_output(capture_root / corpus['capture'])
            if corpus.get('optional') and not capture.is_file():
                skipped.append(corpus['name'])
                continue
        benchmark = root / corpus['benchmark']
        if benchmark.name == 'odi_next_capabilities_v1.yaml' and priority_benchmark:
            benchmark = priority_benchmark
        cases = odi_correctness_gate.load_benchmark(checked_file(benchmark))['cases']
        records = release_regression.load_records(checked_file(capture))
        for case in cases:
            if case['id'] not in records:
                continue
            mode = case.get('planner_mode', 'development_fallback')
            jobs[mode].append((corpus['name'], case, records[case['id']]))
    return jobs, skipped


def replay(database: Path, jobs: dict, output: Path) -> dict:
    results = {}
    with checked_output(output).open('w', encoding='utf-8') as stream:
        for mode, cases in jobs.items():
            with replay_session(database, mode):
                for corpus, case, record in cases:
                    key = (corpus, case['id'])
                    try:
                        turns = replay_case(case, captured_responses(record))['turns']
                        result = {'turns': [answer(turn) for turn in turns]}
                    except AssertionError as error:
                        if 'uncaptured model call' not in str(error):
                            raise
                        result = {'error': str(error)}
                    results[key] = result
                    stream.write(json.dumps({'corpus': corpus, 'case_id': case['id'], **result}) + '\n')
                    stream.flush()
            print(f'Replayed {len(cases)} saved cases in {mode} from {database.name}', flush=True)
    return results


def compatibility(database: Path) -> str | None:
    with duckdb.connect(str(database), read_only=True) as db:
        columns = db.execute('''
            SELECT count(*) FROM information_schema.columns
            WHERE table_schema = 'analytics' AND table_name = 'deliveries_v1'
        ''').fetchone()[0]
    if not columns:
        return 'The existing chat reader requires analytics.deliveries_v1, which this file lacks.'
    return None


def compare(old: dict, candidate: dict) -> Counter:
    counts = Counter()
    for key, original in old.items():
        proposed = candidate[key]
        if 'error' in original or 'error' in proposed:
            counts['missing_model_reading'] += 1
        elif original == proposed:
            counts['same'] += 1
        elif any(a['response']['status'] == 'supported' and b['response']['status'] != 'supported'
                 for a, b in zip(original['turns'], proposed['turns'], strict=True)):
            counts['answer_lost'] += 1
        else:
            counts['different'] += 1
    return counts


def load_saved_baseline(paths: list[Path], jobs: dict) -> dict:
    expected = {(corpus, case['id']) for cases in jobs.values() for corpus, case, _ in cases}
    baseline = {}
    for path in paths:
        with checked_file(path).open(encoding='utf-8') as stream:
            for line in stream:
                row = json.loads(line)
                key = (row.pop('corpus'), row.pop('case_id'))
                if key not in expected:
                    continue
                if key in baseline:
                    raise ValueError(f'Duplicate baseline answer for {key}')
                baseline[key] = row
    missing = expected - baseline.keys()
    if missing:
        raise ValueError(f'The saved baseline lacks {len(missing)} selected cases')
    return baseline


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    baseline = parser.add_mutually_exclusive_group(required=True)
    baseline.add_argument('--old-db', type=Path)
    baseline.add_argument('--old-results', type=Path, action='append',
                          help='Reuse saved baseline answers for the same cases and app version.')
    parser.add_argument('--candidate-db', type=Path, required=True)
    parser.add_argument('--priority-benchmark', type=Path)
    parser.add_argument('--capture-root', type=Path, help='Fallback checkout for captures listed in the manifest.')
    parser.add_argument('--corpus', action='append', default=[])
    parser.add_argument('--case-id', action='append', default=[], help='Run only these saved cases.')
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    output = checked_output(args.output)
    output.mkdir(parents=True, exist_ok=True)
    candidate = checked_file(args.candidate_db)
    release_regression.disable_network()
    logging.disable(logging.INFO)
    root = Path(__file__).absolute().parents[1]
    jobs, skipped = jobs_for_manifest(root, args.capture_root or root, args.priority_benchmark, set(args.corpus))
    if args.case_id:
        selected = set(args.case_id)
        jobs = {mode: [job for job in entries if job[1]['id'] in selected] for mode, entries in jobs.items()}
        jobs = {mode: entries for mode, entries in jobs.items() if entries}
    if not jobs:
        parser.error('No saved cases match the selected corpora.')
    reason = compatibility(candidate)
    if args.old_results:
        original = load_saved_baseline(args.old_results, jobs)
    else:
        original = replay(checked_file(args.old_db), jobs, output / 'saved-chat-old.jsonl')
    counts = {'old_cases': len(original), 'skipped_optional_corpora': skipped}
    if reason:
        counts['candidate_blocker'] = reason
    else:
        proposed = replay(candidate, jobs, output / 'saved-chat-candidate.jsonl')
        counts['results'] = dict(compare(original, proposed))
    checked_output(output / 'saved-chat-summary.json').write_text(json.dumps(counts, indent=2) + '\n')
    print(json.dumps(counts, indent=2))
    return 1 if reason or counts['results'].get('same', 0) != len(original) else 0


if __name__ == '__main__':
    raise SystemExit(main())
