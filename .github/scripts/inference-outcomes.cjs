const { existsSync, readdirSync, readFileSync } = require('node:fs');
const { join } = require('node:path');

// A qualification run is retried only when every leg that did not pass was
// stopped by the lab rather than judged. The candidate's own failures are
// never retried, and a retried leg still has to pass to count.
const MAX_ATTEMPTS = 3;
const BACKOFF_MINUTES = [5, 15];
const LEG = /^(?:.* \/ )?qualification \((.+)\)$/;
const CONSEQUENTIAL = new Set(['summary', 'report', 'Publish nightly qualification']);
const BAD = new Set(['failure', 'cancelled', 'timed_out']);

function latestJobs(jobs) {
  const latest = new Map();
  for (const job of jobs) {
    if (!latest.has(job.name) || latest.get(job.name).id < job.id) latest.set(job.name, job);
  }
  return [...latest.values()];
}

// Read each leg's outcome.json from downloaded `inference-<id>-<run>-<attempt>`
// artifacts. Artifact contents are data: only the outcome field is trusted,
// and only from the three known values.
function readOutcomes(directory) {
  const outcomes = new Map();
  if (!directory || !existsSync(directory)) return outcomes;
  for (const entry of readdirSync(directory, { withFileTypes: true })) {
    const file = join(directory, entry.name, 'outcome.json');
    if (!entry.isDirectory() || !existsSync(file)) continue;
    try {
      const { configuration, outcome, reason } = JSON.parse(readFileSync(file, 'utf8'));
      if (typeof configuration === 'string' && ['passed', 'failed', 'infrastructure'].includes(outcome)) {
        outcomes.set(configuration, { outcome, reason: typeof reason === 'string' ? reason.slice(0, 300) : '' });
      }
    } catch { /* An unreadable outcome counts as missing. */ }
  }
  return outcomes;
}

// Classify one run attempt. A leg that failed without recording an outcome
// (killed by its job timeout, runner lost) was not judged either.
function assess(jobs, outcomes, attempt) {
  const legs = [], blockers = [];
  for (const job of latestJobs(jobs)) {
    const match = LEG.exec(job.name);
    if (match) {
      const recorded = outcomes.get(match[1]);
      const outcome = job.conclusion === 'success' ? 'passed'
        : job.conclusion === 'skipped' ? 'skipped'
        : recorded?.outcome === 'failed' ? 'failed'
        : BAD.has(job.conclusion) || job.status !== 'completed' ? 'infrastructure' : 'failed';
      legs.push({ id: match[1], conclusion: job.conclusion, outcome, reason: recorded?.reason || '' });
    } else if (BAD.has(job.conclusion) && !CONSEQUENTIAL.has(job.name.replace(/^.* \/ /, ''))) {
      blockers.push(job.name);
    }
  }
  const failed = legs.filter(leg => leg.outcome === 'failed');
  const unjudged = legs.filter(leg => leg.outcome === 'infrastructure');
  const verdict = failed.length ? 'failed'
    : blockers.length ? 'blocked'
    : unjudged.length ? 'infrastructure'
    : 'passed';
  return { legs, failed, unjudged, blockers, verdict, attempt,
    retryable: verdict === 'infrastructure' && attempt < MAX_ATTEMPTS };
}

function describe(result) {
  const names = legs => legs.map(leg => leg.id).join(', ');
  if (result.verdict === 'failed') return `Inference failed: ${names(result.failed)}`;
  if (result.verdict === 'blocked') return `Qualification did not run: ${result.blockers.join(', ')}`;
  if (result.verdict === 'infrastructure') {
    return result.retryable
      ? `Lab unavailable for ${result.unjudged.length} leg(s); retrying (attempt ${result.attempt + 1} of ${MAX_ATTEMPTS})`
      : `Lab unavailable for ${result.unjudged.length} leg(s) after ${result.attempt} attempts; candidate unjudged`;
  }
  return 'Native Spark lab qualification';
}

function table(result) {
  const rows = result.legs.map(leg =>
    `| ${leg.id} | ${leg.outcome} | ${leg.conclusion} | ${leg.reason.replace(/[|\r\n`]/g, ' ')} |`);
  return ['| Configuration | Outcome | Job | Reason |', '| --- | --- | --- | --- |', ...rows].join('\n');
}

async function runJobs(github, repo, run) {
  const jobs = await github.paginate(github.rest.actions.listJobsForWorkflowRun,
    { ...repo, run_id: run.id, filter: 'all', per_page: 100 });
  return jobs.filter(job => (job.run_attempt ?? run.run_attempt) <= run.run_attempt);
}

// Whether a newer run or PR head has already superseded this run's source.
async function superseded(github, repo, run) {
  const release = run.name === 'Release';
  if (release) {
    const { data: main } = await github.rest.git.getRef({ ...repo, ref: 'heads/main' });
    if (main.object.sha !== run.head_sha) return 'protected main advanced';
  }
  const { data: { workflow_runs: runs } } = await github.rest.actions.listWorkflowRuns({
    ...repo, workflow_id: run.workflow_id, head_sha: run.head_sha, per_page: 20 });
  if (runs.some(other => other.id > run.id && (release || other.event === run.event))) return 'a newer run exists';
  if (run.event !== 'pull_request_target') return '';
  const { data: pulls } = await github.rest.repos.listPullRequestsAssociatedWithCommit({
    ...repo, commit_sha: run.head_sha });
  return pulls.some(pull => pull.state === 'open' && pull.head.sha === run.head_sha)
    ? '' : 'the PR head moved or the PR closed';
}

// Protected-main retry controller for completed qualification runs.
async function retry({ github, context, core, directory, sleep = ms => new Promise(r => setTimeout(r, ms)) }) {
  const repo = context.repo;
  const run = context.payload.workflow_run;
  const result = assess(await runJobs(github, repo, run), readOutcomes(directory), run.run_attempt);
  await core.summary.addHeading(`Qualification attempt ${run.run_attempt}: ${result.verdict}`)
    .addRaw(`${describe(result)}\n\n${table(result)}\n`).write();
  core.setOutput('verdict', result.verdict);
  if (!result.retryable) {
    core.info(`Not retrying: ${describe(result)}`);
    return result;
  }
  const minutes = BACKOFF_MINUTES[Math.min(run.run_attempt, BACKOFF_MINUTES.length) - 1];
  core.info(`Retrying ${result.unjudged.map(leg => leg.id).join(', ')} in ${minutes} minutes`);
  await sleep(minutes * 60_000);
  const { data: current } = await github.rest.actions.getWorkflowRun({ ...repo, run_id: run.id });
  if (current.status !== 'completed' || current.run_attempt !== run.run_attempt) {
    core.info('The run was already re-run; leaving it alone.');
    return result;
  }
  const reason = await superseded(github, repo, run);
  if (reason) {
    core.info(`Not retrying: ${reason}.`);
    return result;
  }
  await github.rest.actions.reRunWorkflowFailedJobs({ ...repo, run_id: run.id });
  return { ...result, retried: true };
}

module.exports = { MAX_ATTEMPTS, assess, describe, readOutcomes, retry, table };
