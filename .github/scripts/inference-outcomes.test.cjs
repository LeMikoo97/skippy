const { test } = require('node:test');
const assert = require('node:assert/strict');
const { mkdtempSync, mkdirSync, writeFileSync } = require('node:fs');
const { tmpdir } = require('node:os');
const { join } = require('node:path');
const { assess, describe, readOutcomes, retry, MAX_ATTEMPTS } = require('./inference-outcomes.cjs');

let nextId = 1;
const job = (name, conclusion, extra = {}) =>
  ({ id: nextId++, name, status: 'completed', conclusion, run_attempt: 1, ...extra });
const leg = (id, conclusion) => job(`qualification (${id})`, conclusion);
const outcomes = entries => new Map(entries.map(([configuration, outcome]) =>
  [configuration, { outcome, reason: `${outcome} fixture` }]));

test('a lab outage is retryable and never a pass', () => {
  const result = assess([job('plan', 'success'), leg('a-standalone', 'success'), leg('b-split', 'failure'),
    job('summary', 'failure')], outcomes([['b-split', 'infrastructure']]), 1);
  assert.equal(result.verdict, 'infrastructure');
  assert.equal(result.retryable, true);
  assert.match(describe(result), /Lab unavailable for 1 leg\(s\); retrying \(attempt 2 of 3\)/);
});

test('one candidate failure makes the run a regression and stops retries', () => {
  const result = assess([leg('a-standalone', 'failure'), leg('b-split', 'failure')],
    outcomes([['a-standalone', 'failed'], ['b-split', 'infrastructure']]), 1);
  assert.equal(result.verdict, 'failed');
  assert.equal(result.retryable, false);
  assert.equal(describe(result), 'Inference failed: a-standalone');
});

test('a leg killed before it recorded an outcome was not judged', () => {
  const result = assess([leg('a-standalone', 'cancelled'), leg('b-split', 'timed_out')], new Map(), 1);
  assert.deepEqual(result.unjudged.map(item => item.id), ['a-standalone', 'b-split']);
  assert.equal(result.retryable, true);
});

test('retries stop after the attempt budget', () => {
  const result = assess([leg('a-standalone', 'failure')], outcomes([['a-standalone', 'infrastructure']]),
    MAX_ATTEMPTS);
  assert.equal(result.retryable, false);
  assert.match(describe(result), /after 3 attempts; candidate unjudged/);
});

test('admission failures are not retried as lab outages', () => {
  const result = assess([job('plan', 'failure'), leg('a-standalone', 'failure')],
    outcomes([['a-standalone', 'infrastructure']]), 1);
  assert.equal(result.verdict, 'blocked');
  assert.equal(result.retryable, false);
});

test('the latest execution of a re-run leg governs', () => {
  const first = leg('a-standalone', 'failure');
  const rerun = { ...leg('a-standalone', 'success'), run_attempt: 2 };
  const result = assess([first, rerun], outcomes([['a-standalone', 'infrastructure']]), 2);
  assert.equal(result.verdict, 'passed');
});

test('fork controller prefixes are recognised', () => {
  const result = assess([job('inference / qualification (a-split)', 'failure'), job('inference / summary', 'failure')],
    outcomes([['a-split', 'infrastructure']]), 1);
  assert.equal(result.verdict, 'infrastructure');
});

test('outcome files are read as data with known values only', () => {
  const root = mkdtempSync(join(tmpdir(), 'outcomes-'));
  const write = (name, value) => {
    mkdirSync(join(root, name));
    writeFileSync(join(root, name, 'outcome.json'), typeof value === 'string' ? value : JSON.stringify(value));
  };
  write('inference-a-1-1', { configuration: 'a', outcome: 'infrastructure', reason: 'x'.repeat(1000) });
  write('inference-b-1-1', { configuration: 'b', outcome: 'passed-anyway' });
  write('inference-c-1-1', '{not json');
  const read = readOutcomes(root);
  assert.deepEqual([...read.keys()], ['a']);
  assert.equal(read.get('a').reason.length, 300);
  assert.equal(readOutcomes(join(root, 'missing')).size, 0);
});

function harness({ jobs, current = {}, runs = [], pulls = [], release = false, main = 'f'.repeat(40) }) {
  const calls = [];
  const summary = { addHeading() { return this; }, addRaw() { return this; }, async write() {} };
  const github = {
    paginate: async () => jobs,
    rest: { actions: {
      listJobsForWorkflowRun: 'jobs',
      getWorkflowRun: async () => ({ data: { status: 'completed', run_attempt: 1, ...current } }),
      listWorkflowRuns: async () => ({ data: { workflow_runs: runs } }),
      reRunWorkflowFailedJobs: async value => calls.push(value),
    }, repos: { listPullRequestsAssociatedWithCommit: async () => ({ data: pulls }) },
    git: { getRef: async () => ({ data: { object: { sha: main } } }) } },
  };
  const run = { id: 10, workflow_id: 7, head_sha: 'f'.repeat(40), event: 'pull_request_target', run_attempt: 1 };
  if (release) Object.assign(run, { name: 'Release', head_branch: 'main', event: 'schedule' });
  const context = { repo: { owner: 'o', repo: 'r' }, payload: { workflow_run: run } };
  const core = { summary, info() {}, setOutput() {} };
  return { calls, args: { github, context, core, directory: null, sleep: async () => {} } };
}

const outage = [leg('a-standalone', 'failure'), job('summary', 'failure')];

test('the controller re-runs failed jobs of a current PR head', async () => {
  const { calls, args } = harness({ jobs: outage,
    pulls: [{ state: 'open', head: { sha: 'f'.repeat(40) } }] });
  const result = await retry(args);
  assert.equal(result.retried, true);
  assert.deepEqual(calls, [{ owner: 'o', repo: 'r', run_id: 10 }]);
});

test('the controller re-runs an unjudged release leg on current main', async () => {
  const jobs = [job('admission', 'success'), job('validation / Full CI gate', 'success'),
    job('inference / qualification (a-split)', 'failure'), job('inference / summary', 'failure'),
    job('verify', 'skipped'), job('publish', 'skipped')];
  const { calls, args } = harness({ jobs, release: true });
  assert.equal((await retry(args)).retried, true);
  assert.deepEqual(calls, [{ owner: 'o', repo: 'r', run_id: 10 }]);

  for (const options of [
    { main: '0'.repeat(40) },
    { runs: [{ id: 11, event: 'workflow_dispatch' }] },
    { jobs: [...jobs, job('validation / Windows GPU smoke', 'failure')] },
    { jobs: [...jobs, job('publish', 'failure')] },
  ]) {
    const { calls, args } = harness({ jobs, release: true, ...options });
    await retry(args);
    assert.deepEqual(calls, []);
  }
});

test('the controller leaves superseded and already re-run runs alone', async () => {
  for (const options of [
    { pulls: [{ state: 'open', head: { sha: '0'.repeat(40) } }] },
    { pulls: [{ state: 'open', head: { sha: 'f'.repeat(40) } }], runs: [{ id: 11, event: 'pull_request_target' }] },
    { pulls: [{ state: 'open', head: { sha: 'f'.repeat(40) } }], current: { run_attempt: 2 } },
  ]) {
    const { calls, args } = harness({ jobs: outage, ...options });
    await retry(args);
    assert.equal(calls.length, 0);
  }
});

test('the controller never re-runs a regression', async () => {
  const root = mkdtempSync(join(tmpdir(), 'outcomes-'));
  mkdirSync(join(root, 'inference-a'));
  writeFileSync(join(root, 'inference-a', 'outcome.json'),
    JSON.stringify({ configuration: 'a-standalone', outcome: 'failed' }));
  const { calls, args } = harness({ jobs: outage, pulls: [{ state: 'open', head: { sha: 'f'.repeat(40) } }] });
  const result = await retry({ ...args, directory: root });
  assert.equal(result.verdict, 'failed');
  assert.equal(calls.length, 0);
});
