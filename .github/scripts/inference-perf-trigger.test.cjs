const { test } = require('node:test');
const assert = require('node:assert/strict');
const { parsePerfCommand, admitPerfTrigger } = require('./inference-perf-trigger.cjs');

test('parsePerfCommand handles bare /perf, /perf metal, overrides, and non-commands', () => {
  assert.deepEqual(parsePerfCommand('please check perf later'), { matched: false });
  assert.deepEqual(parsePerfCommand('/perf-check'), { matched: false });

  assert.deepEqual(parsePerfCommand('/perf'), {
    matched: true,
    config: {
      backend: 'cuda', models: 'qwen35-9b', nodes: 'spark-001272', servers: '',
      rounds: 3, reference: true, trace: false, baseline: 'main',
    },
  });

  assert.deepEqual(parsePerfCommand('/perf metal\nsome follow-up text'), {
    matched: true,
    config: {
      backend: 'metal', models: 'qwen36-35b-a3b', nodes: 'macstudio-2l0352', servers: '',
      rounds: 3, reference: true, trace: false, baseline: 'main',
    },
  });

  assert.deepEqual(
    parsePerfCommand('/perf metal models=qwen35-4b,qwen36-35b-a3b servers=lanes4-sharegpt rounds=2 reference=false trace=true baseline=pr:123'),
    {
      matched: true,
      config: {
        backend: 'metal', models: 'qwen35-4b,qwen36-35b-a3b', nodes: 'macstudio-2l0352',
        servers: 'lanes4-sharegpt', rounds: 2, reference: false, trace: true, baseline: 'pr:123',
      },
    },
  );
});

test('parsePerfCommand rejects unknown keys, invalid rounds, and shell metacharacters', () => {
  for (const bad of [
    '/perf unknown_preset',
    '/perf foo=bar',
    '/perf rounds=0',
    '/perf rounds=10',
    '/perf rounds=3 rounds=2',
    '/perf nodes=$(whoami)',
    '/perf models=qwen35-4b;rm',
    '/perf baseline=branch:bad..ref',
    '/perf reference=yes',
  ]) {
    assert.throws(() => parsePerfCommand(bad), Error, bad);
  }
});

function harness({ permission = 'write', prState = 'open', headRepoId = 1, baseRepoId = 1, body = '/perf', userType = 'User' } = {}) {
  const outputs = {};
  const comments = [];
  const reactions = [];
  const context = {
    repo: { owner: 'Mesh-LLM', repo: 'skippy' },
    serverUrl: 'https://github.com',
    runId: 999,
    payload: {
      repository: { id: 1 },
      issue: { number: 42, pull_request: {} },
      comment: { id: 77, body, user: { login: 'alice', type: userType } },
    },
  };
  const github = {
    rest: {
      repos: { getCollaboratorPermissionLevel: async () => ({ data: { permission } }) },
      pulls: { get: async () => ({ data: { state: prState, head: { repo: { id: headRepoId } }, base: { repo: { id: baseRepoId } } } }) },
      issues: { createComment: async arg => comments.push(arg) },
      reactions: { createForIssueComment: async arg => reactions.push(arg) },
    },
  };
  const core = { setOutput: (k, v) => { outputs[k] = v; } };
  return { context, github, core, outputs, comments, reactions };
}

test('admitPerfTrigger rejects non-collaborators, fork PRs, closed PRs, and invalid syntax safely', async () => {
  for (const opts of [
    { permission: 'read' },
    { headRepoId: 2 },
    { prState: 'closed' },
    { body: '/perf bad=$(echo pwn)' },
  ]) {
    const h = harness(opts);
    await admitPerfTrigger(h);
    assert.equal(h.outputs.run, 'false');
    assert.equal(h.reactions.length, 0);
    assert.equal(h.comments.length, 1);
    assert.ok(!h.comments[0].body.includes('echo pwn'));
  }

  const nonCmd = harness({ body: 'LGTM' });
  await admitPerfTrigger(nonCmd);
  assert.equal(nonCmd.outputs.run, 'false');
  assert.equal(nonCmd.comments.length, 0);
});

test('admitPerfTrigger admits collaborator on open same-repo PR with rocket reaction and outputs', async () => {
  const h = harness({ body: '/perf metal rounds=2' });
  await admitPerfTrigger(h);
  assert.equal(h.outputs.run, 'true');
  assert.equal(h.outputs.candidate, 'pr:42');
  assert.equal(h.outputs.backend, 'metal');
  assert.equal(h.outputs.models, 'qwen36-35b-a3b');
  assert.equal(h.outputs.nodes, 'macstudio-2l0352');
  assert.equal(h.outputs.rounds, '2');
  assert.equal(h.outputs.reference, 'true');
  assert.equal(h.outputs.trace, 'false');
  assert.equal(h.outputs.label, 'pr-42');
  assert.equal(h.reactions.length, 1);
  assert.equal(h.reactions[0].content, 'rocket');
  assert.equal(h.comments.length, 1);
  assert.match(h.comments[0].body, /actions\/runs\/999/);
});
