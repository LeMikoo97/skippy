// Protected-main controller. It reads candidate metadata but never executes it.
const expectedWorkflows = require('./pr-trigger-paths.cjs');
const forkRuns = require('./pr-fork-runs.cjs');
const validateAcceptance = require('./pr-acceptance.cjs');
const { isDependabot } = require('./native-pr-author.cjs');
const requireInferenceJobs = require('./pr-inference-checks.cjs');
const { MAX_ATTEMPTS } = require('./inference-outcomes.cjs');
const workflowPath = run => run.path?.split('@')[0];
const producerKey = run => `${run.workflow_id}:${run.event}`;
const automaticPR = run => ['pull_request', 'pull_request_target'].includes(run.event);
const accepted = new Set(['success', 'skipped', 'neutral']);
const controllerName = 'Evaluate aggregate PR checks';

module.exports = async function aggregate({ github, context, core, depot = false }) {
  const repo = context.repo;
  const trigger = context.payload.workflow_run;
  const source = forkRuns.source(trigger) || context.payload.pull_request?.head.sha || trigger?.head_sha ||
    context.payload.check_run?.head_sha || context.payload.sha;
  if (!/^[a-f0-9]{40}$/i.test(source || '')) throw new Error('Invalid PR source SHA');
  let candidates = context.payload.pull_request ? [context.payload.pull_request] :
    trigger?.pull_requests || context.payload.check_run?.pull_requests;
  if (!candidates?.length) {
    candidates = await github.paginate(github.rest.pulls.list,
      { ...repo, state: 'open', per_page: 100 });
    candidates = candidates.filter(pr => pr.head.sha === source);
  }
  for (const candidate of candidates) {
    const { data: pr } = await github.rest.pulls.get({ ...repo, pull_number: candidate.number });
    if (pr.state !== 'open' || pr.head.sha !== source) {
      core.info('Ignoring a closed PR or superseded source');
      continue;
    }
    // An approved fork's native jobs run under main, so the PR page does not list them: link the status to that run.
    let forkRun;
    const status = (state, description) => github.rest.repos.createCommitStatus({
      ...repo, sha: source, context: 'PR checks', state, description,
      target_url: `https://github.com/${repo.owner}/${repo.repo}/actions/runs/${forkRun?.id || context.runId}`
    });
    try {
      await status('pending', 'Checking all applicable PR workflows');
      if (!isDependabot(pr)) validateAcceptance(pr.body);
      const files = await github.paginate(github.rest.pulls.listFiles,
        { ...repo, pull_number: pr.number, per_page: 100 });
      if (files.length < pr.changed_files) {
        throw new Error('GitHub returned an incomplete PR file list');
      }
      const sameRepositoryPR = pr.head.repo?.id != null &&
        pr.head.repo.id === pr.base.repo?.id;
      const expected = expectedWorkflows(files, sameRepositoryPR, depot);
      const runs = await github.paginate(github.rest.actions.listWorkflowRunsForRepo,
        { ...repo, head_sha: source, per_page: 100 });
      if (!sameRepositoryPR && expected.has('.github/workflows/fork-native.yml')) {
        const forks = await github.paginate(github.rest.actions.listWorkflowRuns, {
          ...repo, workflow_id: 'fork-native.yml', event: 'workflow_run', per_page: 100,
          ...(pr.created_at ? { created: `>=${pr.created_at}` } : {}),
        });
        runs.push(...forks.filter(run => forkRuns.source(run) === source));
      }
      const statuses = await github.paginate(github.rest.repos.listCommitStatusesForRef,
        { ...repo, ref: source, per_page: 100 });
      const inferenceStatus = statuses.find(check => check.context === 'Inference qualification');
      const trustedInferenceStatus = inferenceStatus?.creator?.login === 'github-actions[bot]' ? inferenceStatus : null;
      const latest = new Map();
      const producersBySuite = new Map();
      let inferenceStatusProducer;
      for (const run of runs) {
        if ((forkRuns.source(run) || run.head_sha) !== source || (!automaticPR(run) && !forkRuns.source(run)) ||
            workflowPath(run) === '.github/workflows/pr-checks.yml' ||
            (run.pull_requests?.length && !run.pull_requests.some(p => p.number === pr.number))) continue;
        if (run.check_suite_id != null) producersBySuite.set(run.check_suite_id, run);
        if (workflowPath(run) === '.github/workflows/inference.yml' && run.html_url &&
            trustedInferenceStatus?.target_url === run.html_url) inferenceStatusProducer = run;
        const key = producerKey(run);
        if (!latest.has(key) || latest.get(key).id < run.id) latest.set(key, run);
      }
      const superseded = run => latest.get(producerKey(run)).id !== run.id;
      let pendingInferenceRun;
      let pending = false, awaitingApproval = false;
      for (const run of latest.values()) {
        const path = workflowPath(run);
        const requiredFork = path === '.github/workflows/fork-native.yml' && expected.get(path) === run.event;
        const requiredInference = path === '.github/workflows/inference.yml' && expected.get(path) === run.event;
        if (expected.get(path) === run.event) expected.delete(path);
        if (requiredFork) forkRun = run;
        const awaitingRetry = requiredInference && run.conclusion === 'failure' &&
          run.run_attempt < MAX_ATTEMPTS && inferenceStatusProducer === run &&
          trustedInferenceStatus.state === 'pending' &&
          Date.parse(trustedInferenceStatus.created_at) >= Date.parse(run.run_started_at);
        if (run.status !== 'completed' || awaitingRetry) {
          pending = true;
          if (requiredInference) pendingInferenceRun = run;
        }
        // GitHub completes a fork run it is holding for maintainer approval; nothing has run or failed yet.
        else if (!sameRepositoryPR && run.event === 'pull_request' && run.conclusion === 'action_required') awaitingApproval = true;
        else if (!accepted.has(run.conclusion)) throw new Error(`${run.name}: ${run.conclusion || 'incomplete'}`);
        else if (requiredInference) await requireInferenceJobs(github, repo, run);
        else if (requiredFork) await forkRuns.requireForkJobs(github, repo, run, files);
      }
      // Include checks from other providers, and independent commit statuses.
      const checks = await github.paginate(github.rest.checks.listForRef,
        { ...repo, ref: source, filter: 'latest', per_page: 100 });
      const latestChecks = new Map();
      for (const check of checks) {
        // GitHub can retain a cancelled check whose job is absent from the replacement run.
        // Use the producer's run identity before grouping surviving checks by name.
        if (check.app?.slug === 'github-actions') {
          const producer = producersBySuite.get(check.check_suite?.id);
          if (producer && (superseded(producer) || producer === pendingInferenceRun)) continue;
        }
        const key = `${check.app?.id || check.app?.slug || ''}:${check.name}`;
        if (!latestChecks.has(key) || latestChecks.get(key).id < check.id) latestChecks.set(key, check);
      }
      for (const check of latestChecks.values()) {
        if (check.name === controllerName && check.app?.slug === 'github-actions') continue;
        if (check.status !== 'completed') pending = true;
        else if (!accepted.has(check.conclusion)) throw new Error(`${check.name}: ${check.conclusion || 'incomplete'}`);
      }
      const seen = new Set(['PR checks']);
      for (const check of statuses) {
        if (seen.has(check.context)) continue;
        seen.add(check.context); // API returns newest status first for each context.
        if (check === trustedInferenceStatus && inferenceStatusProducer &&
            (superseded(inferenceStatusProducer) || inferenceStatusProducer === pendingInferenceRun)) continue;
        if (check.state === 'pending') pending = true;
        else if (check.state !== 'success') throw new Error(`${check.context}: ${check.state}`);
      }
      // Re-read immediately before publishing: neither an old head nor body can green the PR.
      const { data: current } = await github.rest.pulls.get({ ...repo, pull_number: pr.number });
      if (current.state !== 'open' || current.head.sha !== source) continue;
      if (!isDependabot(current)) validateAcceptance(current.body);
      if (awaitingApproval) {
        await status('pending', 'Waiting for a maintainer to approve workflows');
      } else if (forkRun && forkRun.status !== 'completed') {
        const jobs = await github.paginate(github.rest.actions.listJobsForWorkflowRun,
          { ...repo, run_id: forkRun.id, filter: 'latest', per_page: 100 });
        const waiting = jobs.filter(job => job.status !== 'completed').map(job => job.name).join(', ');
        await status('pending', `Approved fork CI: waiting for ${waiting || 'jobs to start'}`.slice(0, 140));
      } else if (pending || expected.size) {
        await status('pending', 'Waiting for applicable PR checks to finish');
      } else {
        await status('success', 'All applicable PR checks passed or were intentionally skipped');
      }
    } catch (error) {
      await status('failure', String(error.message).slice(0, 140));
      core.setFailed(error.message);
    }
  }
};
