// Metadata-only routing from protected main; never check out candidate code.
const { routes } = require('./pr-trigger-paths.cjs');

module.exports = async function route({ github, context, core }) {
  const event = context.payload.pull_request;
  const repository = context.payload.repository;
  if (context.eventName !== 'pull_request_target' || !event ||
      !Number.isInteger(event.number) || event.number <= 0 ||
      !/^[a-f0-9]{40}$/.test(event.head?.sha || '') ||
      event.head.repo?.id !== repository?.id) {
    throw new Error('Inference routing requires a same-repository PR target event');
  }
  const parameters = { ...context.repo, pull_number: event.number };
  const { data: pr } = await github.rest.pulls.get(parameters);
  if (pr.state !== 'open' || pr.head.sha !== event.head.sha ||
      pr.head.repo?.id !== repository.id || pr.base.repo?.id !== repository.id) {
    throw new Error('PR identity changed before inference routing');
  }
  const files = await github.paginate(github.rest.pulls.listFiles, { ...parameters, per_page: 100 });
  if (!Number.isInteger(pr.changed_files) || pr.changed_files < 0 || files.length !== pr.changed_files) {
    throw new Error('Incomplete PR file list for inference routing');
  }
  if (files.some(file => typeof file.filename !== 'string' || !file.filename ||
      (file.previous_filename !== undefined && typeof file.previous_filename !== 'string'))) {
    throw new Error('Invalid PR file path for inference routing');
  }
  const { data: current } = await github.rest.pulls.get(parameters);
  if (current.state !== 'open' || current.head.sha !== pr.head.sha ||
      current.base.sha !== pr.base.sha || current.changed_files !== pr.changed_files) {
    throw new Error('PR changed during inference routing');
  }
  const required = routes(files).inference;
  core.setOutput('required', String(required));
  core.info(`Complete PR diff: ${files.length} files; inference required: ${required}`);
};
