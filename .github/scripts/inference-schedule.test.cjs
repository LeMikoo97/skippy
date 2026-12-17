const { test } = require('node:test');
const assert = require('node:assert/strict');
const { readFileSync } = require('node:fs');
const { join } = require('node:path');

const workflow = readFileSync(join(__dirname, '../workflows/inference.yml'), 'utf8');
const github = { event_name: 'schedule', ref: 'refs/heads/main', repository: 'Mesh-LLM/skippy' };
const publication = (profile, event = github) => String(profile === 'nightly' && ['schedule', 'workflow_dispatch'].includes(event.event_name) && event.ref === 'refs/heads/main' && event.repository === 'Mesh-LLM/skippy');
const steps = (profile, event = github) => ({ admission: { outputs: { profile, publication: publication(profile, event) } } });
const needs = (profile, result = 'success', event = github) => ({ plan: { result, outputs: { profile, publication: publication(profile, event) } } });

test('scheduled Release calls do not select nightly smoke expansion or public metrics collection', () => {
  const flags = [...workflow.matchAll(/^ +NIGHTLY_PUBLICATION: \$\{\{ (.+) \}\}$/gm)];
  assert.equal(flags.length, 1);
  assert.match(workflow, /just inference-dispatch .*--backend "\$BACKEND" --collect-metrics/);
  for (const [, expression] of flags) {
    const enabled = new Function('github', 'steps', 'needs', `return (${expression});`);
    assert.equal(enabled(github, steps('release'), needs('release')), 'false');
    assert.equal(enabled(github, steps('nightly'), needs('nightly')), 'true');
    assert.equal(enabled({ ...github, event_name: 'workflow_dispatch' }, steps('nightly', { ...github, event_name: 'workflow_dispatch' }), needs('nightly', 'success', { ...github, event_name: 'workflow_dispatch' })), 'true');
    assert.equal(enabled({ ...github, ref: 'refs/heads/branch' }, steps('nightly', { ...github, ref: 'refs/heads/branch' }), needs('nightly', 'success', { ...github, ref: 'refs/heads/branch' })), 'false');
    assert.equal(enabled({ ...github, repository: 'Elsewhere/skippy' }, steps('nightly', { ...github, repository: 'Elsewhere/skippy' }), needs('nightly', 'success', { ...github, repository: 'Elsewhere/skippy' })), 'false');
  }
});

test('public report publication requires protected nightly admission', () => {
  const section = workflow.split('\n  nightly_publish:\n')[1].split('\n  summary:\n')[0];
  const condition = section.match(/    if: >-\n([\s\S]+?)\n    runs-on:/)[1];
  const publish = new Function('github', 'needs', 'always', 'cancelled', `return (${condition});`);
  assert.equal(publish(github, needs('release'), () => true, () => false), false);
  assert.equal(publish(github, needs('nightly'), () => true, () => false), true);
  assert.equal(publish(github, needs('nightly', 'failure'), () => true, () => false), false);
  assert.equal(publish(github, needs('nightly'), () => true, () => true), false);
});

const summary = workflow.split('\n  summary:\n')[1].split('\n  report:\n')[0];
const script = summary.split('          script: |\n')[1].replace(/^ {12}/gm, '');
const AsyncFunction = Object.getPrototypeOf(async function () {}).constructor;
const evaluate = new AsyncFunction('process', 'context', 'github', 'core', 'require', script);
// github-script resolves `./` against the protected checkout.
const workspaceRequire = path => require(join(__dirname, '../..', path));

async function status(profile, publication, result = 'success', plan = 'success', eventName = 'schedule', route = 'success', required = 'true', metal = result, jobs = []) {
  const statuses = [], failures = [];
  await evaluate({ env: {
    SOURCE_SHA: 'a'.repeat(40), PROFILE: profile, PLAN: plan, RESULT: result, ROUTE: route, REQUIRED: required, METAL: metal,
    COMPARISON: 'success', PUBLICATION_REQUIRED: String(profile === 'nightly'), PUBLICATION: publication, RUN_URL: 'https://example.invalid/run', GITHUB_RUN_ATTEMPT: '1',
  } }, { eventName, runId: 1, job: 'summary', repo: { owner: 'Mesh-LLM', repo: 'skippy' } }, {
    paginate: async () => jobs,
    rest: { actions: { listJobsForWorkflowRun: 'jobs' },
      repos: { createCommitStatus: async value => statuses.push(value) } },
  }, { setFailed: message => failures.push(message),
    summary: { addHeading() { return this; }, addRaw() { return this; }, async write() {} } }, workspaceRequire);
  status.description = statuses[0].description;
  return { state: statuses[0].state, failures };
}

test('scheduled release success does not require nightly publication, while nightly success does', async () => {
  assert.match(summary, /PROFILE: \$\{\{ needs.plan.outputs.profile \}\}/);
  assert.deepEqual(await status('release', 'skipped'), { state: 'success', failures: [] });
  assert.deepEqual(await status('nightly', 'success'), { state: 'success', failures: [] });
  assert.equal((await status('nightly', 'skipped')).state, 'failure');
  assert.equal((await status('release', 'skipped', 'failure')).state, 'failure');
});

test('matching PRs always plan qualification without a label or label-change event', () => {
  const trigger = workflow.split('\n  schedule:\n')[0];
  assert.match(trigger, /types: \[opened, synchronize, reopened, ready_for_review\]/);
  const plan = workflow.split('\n  plan:\n')[1].split('\n  qualification:\n')[0];
  assert.match(plan, /github.event.pull_request.head.repo.id == github.event.repository.id/);
  assert.match(plan, /needs.route.result == 'success' && needs.route.outputs.required == 'true'/);
  assert.doesNotMatch(plan, /qualify|labels/);
  assert.match(plan, /run: just inference-admit/);
  assert.match(plan, /just inference-matrix/);
});

test('PR summary requires successful admission and matrix; skipped plans cannot report qualification', async () => {
  assert.equal((await status('pr', 'skipped', 'success', 'success', 'pull_request_target')).state, 'success');
  for (const result of ['skipped', 'failure', 'cancelled', '']) {
    for (const [plan, matrix] of [[result, 'success'], ['success', result]]) {
      const outcome = await status('pr', 'skipped', matrix, plan, 'pull_request_target');
      assert.equal(outcome.state, 'failure', `${plan}/${matrix}`);
      assert.equal(outcome.failures.length, 1);
    }
  }
});

test('ungated fork target events cannot publish a failing qualification status before approval', () => {
  assert.match(summary, /if: always\(\) && \(github.event_name != 'pull_request_target' \|\| needs.route.result != 'skipped'\)/);
});


test('only a successful full-diff route may report qualification unnecessary', async () => {
  assert.equal((await status('pr', 'skipped', 'skipped', 'skipped', 'pull_request_target', 'success', 'false')).state, 'success');
  for (const route of ['failure', 'cancelled', 'skipped', '']) {
    assert.equal((await status('pr', 'skipped', 'success', 'success', 'pull_request_target', route, 'false')).state, 'failure');
  }
  for (const [plan, matrix] of [['failure', 'skipped'], ['skipped', 'failure'], ['success', 'success']]) {
    assert.equal((await status('pr', 'skipped', matrix, plan, 'pull_request_target', 'success', 'false')).state, 'failure');
  }
  for (const required of ['', 'true']) {
    assert.equal((await status('pr', 'skipped', 'skipped', 'skipped', 'pull_request_target', 'success', required)).state, 'failure');
  }
});


test('required Metal qualification cannot be skipped or fail while CUDA passes', async () => {
  for (const metal of ['skipped', 'failure', 'cancelled', '']) {
    const result = await status('pr', 'skipped', 'success', 'success', 'pull_request_target', 'success', 'true', metal);
    assert.equal(result.state, 'failure', metal);
  }
});

test('a lab outage leaves the status pending for the retry controller, never passing', async () => {
  const legs = [{ id: 1, name: 'plan', status: 'completed', conclusion: 'success' },
    { id: 2, name: 'qualification (a-standalone)', status: 'completed', conclusion: 'success' },
    { id: 3, name: 'qualification (b-split)', status: 'completed', conclusion: 'timed_out' }];
  const outcome = await status('pr', 'skipped', 'failure', 'success', 'pull_request_target', 'success', 'true', 'success', legs);
  assert.equal(outcome.state, 'pending');
  assert.match(status.description, /^Lab unavailable for 1 leg\(s\); retrying/);
  assert.equal(outcome.failures.length, 1);
});
