const { test } = require('node:test');
const assert = require('node:assert/strict');
const { readFileSync } = require('node:fs');
const { join } = require('node:path');

const workflow = readFileSync(join(__dirname, '../workflows/inference-performance-nightly.yml'), 'utf8');
const jobs = workflow.split('\njobs:\n')[1];
const job = name => jobs.split(new RegExp(`(?:^|\\n)  ${name}:\\n`))[1].split(/\n  [a-z_]+:\n/)[0];

test('the nightly runs on a schedule and only from protected main of this repository', () => {
  assert.match(workflow, /\n  schedule:\n(?:    #.*\n)*    - cron: '\d+ \d+ \* \* \*'\n/);
  assert.ok(job('plan').includes("if: github.repository == 'Mesh-LLM/skippy' && github.ref == 'refs/heads/main'"));
  assert.ok(workflow.includes('cancel-in-progress: false'));
});

test('every lane measures the same two commits against llama.cpp and keeps its own evidence', () => {
  const measure = job('measure');
  for (const line of [
    'needs: plan',
    'matrix: ${{ fromJSON(needs.plan.outputs.matrix) }}',
    'uses: ./.github/workflows/inference-performance.yml',
    'candidate: ${{ needs.plan.outputs.candidate }}',
    'baseline: ${{ needs.plan.outputs.baseline }}',
    'reference: true',
    'backend: ${{ matrix.backend }}',
    'nodes: ${{ matrix.node }}',
    'label: ${{ matrix.id }}',
  ]) assert.ok(measure.includes(line), line);
});

test('the report runs after a failed lane, over the evidence of every attempt, and holds no credentials', () => {
  const report = job('report');
  assert.ok(report.includes(
    "if: always() && !cancelled() && needs.plan.result == 'success' && needs.plan.outputs.mode != 'unchanged'"));
  assert.ok(report.includes('pattern: inference-performance-*-${{ github.run_id }}-*'));
  assert.ok(!report.includes('secrets.'));
});

test('only the recording job holds the tracking credentials, in its own environment', () => {
  const record = job('record');
  assert.ok(record.includes('environment: inference-records'));
  assert.ok(record.includes("if: always() && !cancelled() && needs.report.result == 'success'"));
  for (const name of ['TRACKING_URI', 'TRACKING_USERNAME', 'TRACKING_PASSWORD', 'EXPERIMENT']) {
    assert.ok(record.includes(`secrets.SKIPPY_MLFLOW_${name}`), name);
  }
  assert.ok(record.includes('::add-mask::'));
  assert.ok(!record.includes('JIANYANG_INFERENCE_SSH_KEY'));
  for (const name of ['plan', 'measure', 'report', 'publish', 'verdict']) {
    assert.ok(!job(name).includes('MLFLOW'), name);
  }
});

test('only the publication job holds the Hugging Face token and publishes from verified report evidence', () => {
  const publish = job('publish');
  assert.ok(publish.includes("if: always() && !cancelled() && needs.report.result == 'success'"));
  assert.ok(publish.includes('secrets.HF_TOKEN'));
  assert.ok(publish.includes('just inference-performance-publish'));
  assert.ok(!publish.includes('JIANYANG_INFERENCE_SSH_KEY'));
  for (const name of ['plan', 'measure', 'report', 'record', 'verdict']) {
    assert.ok(!job(name).includes('HF_TOKEN'), name);
  }
});

test('the verdict runs after a failed lane and reads every job it depends on', () => {
  const verdict = job('verdict');
  assert.ok(verdict.includes("if: always() && needs.plan.result != 'skipped'"));
  const needs = verdict.match(/needs: \[([a-z_, ]+)\]/)[1].split(', ');
  for (const name of needs) assert.ok(verdict.includes(`needs.${name}.result`), name);
});
