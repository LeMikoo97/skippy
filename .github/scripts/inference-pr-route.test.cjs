const { test } = require('node:test');
const assert = require('node:assert/strict');
const { readFileSync } = require('node:fs');
const { join } = require('node:path');
const route = require('./inference-pr-route.cjs');
const expected = require('./pr-trigger-paths.cjs');
const sha = 'a'.repeat(40), base = 'b'.repeat(40);
const excluded = Array.from({ length: 300 }, (_, index) =>
  ({ filename: `crates/skippy-runtime/src/test_support/helper-${index}.rs` }));

async function routing(files, options = {}) {
  const pr = { number: 259, state: 'open', changed_files: files.length,
    head: { sha, repo: { id: 42 } }, base: { sha: base, repo: { id: 42 } }, ...options.pr };
  let reads = 0;
  const outputs = {};
  const github = { rest: { pulls: { get: async () => ({ data: ++reads > 1 ? { ...pr, ...options.current } : pr }),
    listFiles: 'files' } }, paginate: async (method, parameters) => {
      assert.equal(method, 'files');
      assert.deepEqual(parameters, { owner: 'Mesh-LLM', repo: 'skippy', pull_number: 259, per_page: 100 });
      if (options.apiError) throw new Error('GitHub API failed');
      return files;
    } };
  const context = { repo: { owner: 'Mesh-LLM', repo: 'skippy' }, eventName: 'pull_request_target',
    payload: { repository: { id: 42 }, pull_request: { number: 259, head: { sha, repo: { id: 42 } } } },
    ...options.context };
  await route({ github, context, core: { setOutput: (name, value) => { outputs[name] = value; }, info() {} } });
  return outputs;
}

test('a runtime change beyond the first 300 excluded paths requires qualification', async () => {
  const files = [...excluded, { filename: 'crates/skippy-serving/src/split_dflash.rs' }];
  assert.equal((await routing(files)).required, 'true');
  assert.equal(expected(files).has('.github/workflows/inference.yml'), true);
  assert.equal(expected(files, false).has('.github/workflows/fork-native.yml'), true);
  const renamed = [...excluded, { filename: 'docs/retired.md', previous_filename: 'crates/skippy-runtime/src/native.rs' }];
  assert.equal((await routing(renamed)).required, 'true');
  assert.equal(expected(renamed).has('.github/workflows/inference.yml'), true);
});

test('complete test-support, report and documentation diffs do not dispatch native jobs', async () => {
  for (const files of [excluded, [{ filename: 'scripts/lib/inference_labels.py' }], [{ filename: 'README.md' }]]) {
    assert.equal((await routing(files)).required, 'false');
    assert.equal(expected(files).has('.github/workflows/inference.yml'), false);
  }
});

test('incomplete or failed file reads and stale PR identities cannot report not required', async () => {
  const files = [{ filename: 'README.md' }];
  await assert.rejects(routing(files, { pr: { changed_files: 301 } }), /Incomplete/);
  await assert.rejects(routing(files, { pr: { changed_files: undefined } }), /Incomplete/);
  await assert.rejects(routing(files, { apiError: true }), /GitHub API failed/);
  await assert.rejects(routing([{}]), /Invalid PR file path/);
  await assert.rejects(routing(files, { pr: { state: 'closed' } }), /identity changed/);
  await assert.rejects(routing(files, { pr: { head: { sha: 'c'.repeat(40), repo: { id: 42 } } } }), /identity changed/);
  for (const current of [{ state: 'closed' }, { changed_files: 2 },
    { head: { sha: 'c'.repeat(40) } }, { base: { sha: 'd'.repeat(40) } }]) {
    await assert.rejects(routing(files, { current }), /changed during/);
  }
  await assert.rejects(routing(files, { context: { eventName: 'pull_request' } }), /same-repository/);
  await assert.rejects(routing(files, { context: { payload: { repository: { id: 42 },
    pull_request: { number: 259, head: { sha, repo: { id: 43 } } } } } }), /same-repository/);
});

const workflow = readFileSync(join(__dirname, '../workflows/inference.yml'), 'utf8');
const plan = workflow.split('\n  plan:\n')[1].split('\n  qualification:\n')[0];
const condition = plan.match(/    if: >-\n([\s\S]+?)\n    #/)[1];
const plans = new Function('github', 'needs', 'always', 'cancelled', `return (${condition});`);

test('unfiltered protected routing gates PR hardware and preserves manual, nightly and fork calls', () => {
  const trigger = workflow.split('\n  schedule:\n')[0];
  assert.doesNotMatch(trigger, /paths(?:-ignore)?:/);
  const routingJob = workflow.split('\n  route:\n')[1].split('\n  plan:\n')[0];
  assert.match(routingJob, /ref: main/);
  assert.match(routingJob, /inference-pr-route.cjs/);
  assert.doesNotMatch(routingJob, /head.sha|JIANYANG|secrets/);
  assert.match(plan, /needs: route/);
  const pr = { event_name: 'pull_request_target', repository: 'Mesh-LLM/skippy',
    event: { repository: { id: 42 }, pull_request: { head: { repo: { id: 42 } } } } };
  const need = (result, required) => ({ route: { result, outputs: { required } } });
  assert.equal(plans(pr, need('success', 'true'), () => true, () => false), true);
  for (const pair of [['success', 'false'], ['failure', 'true'], ['skipped', ''], ['success', '']]) {
    assert.equal(plans(pr, need(...pair), () => true, () => false), false);
  }
  const fork = { ...pr, event: { pull_request: { head: { repo: { id: 43 } } }, repository: { id: 42 } } };
  assert.equal(plans(fork, need('success', 'true'), () => true, () => false), false);
  for (const event_name of ['schedule', 'workflow_dispatch', 'workflow_run', 'workflow_call']) {
    assert.equal(plans({ event_name }, need('skipped', ''), () => true, () => false), true);
    assert.equal(plans({ event_name }, need('skipped', ''), () => true, () => true), false);
  }
});
