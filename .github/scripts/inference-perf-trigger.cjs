const BACKENDS = new Set(['metal', 'cuda', 'cuda-x86', 'rocm']);
const ALLOWED_KEYS = new Set(['backend', 'models', 'nodes', 'servers', 'rounds', 'reference', 'trace', 'baseline']);
const PRESETS = {
  cuda: { backend: 'cuda', models: 'qwen35-9b', nodes: 'spark-001272', servers: '', rounds: 3, reference: true, trace: false, baseline: 'main' },
  metal: { backend: 'metal', models: 'qwen36-35b-a3b', nodes: 'macstudio-2l0352', servers: '', rounds: 3, reference: true, trace: false, baseline: 'main' },
};

const MODEL_RE = /^[a-z0-9][a-z0-9_-]{0,63}$/;
const NODE_RE = /^[A-Za-z0-9._-]{1,64}$/;
const SERVER_RE = /^[a-z0-9][a-z0-9_-]{0,63}$/;
const SHA_RE = /^[0-9a-f]{40}$/;
const PR_REF_RE = /^pr:[1-9][0-9]{0,6}$/;
const BRANCH_REF_RE = /^branch:[A-Za-z0-9._/-]{1,200}$/;

function validateCsv(value, re, label, { allowEmpty = false } = {}) {
  if (value === '') {
    if (allowEmpty) return '';
    throw new Error(`${label} cannot be empty`);
  }
  const items = value.split(',');
  if (items.some(item => !re.test(item))) {
    throw new Error(`invalid ${label} list`);
  }
  return items.join(',');
}

function validateOption(key, value) {
  switch (key) {
    case 'backend':
      if (!BACKENDS.has(value)) throw new Error('unsupported backend');
      return value;
    case 'models':
      return validateCsv(value, MODEL_RE, 'models');
    case 'nodes':
      return validateCsv(value, NODE_RE, 'nodes', { allowEmpty: true });
    case 'servers':
      return validateCsv(value, SERVER_RE, 'servers', { allowEmpty: true });
    case 'rounds': {
      if (!/^[1-9]$/.test(value)) throw new Error('rounds must be an integer 1..9');
      return Number(value);
    }
    case 'reference':
    case 'trace':
      if (value !== 'true' && value !== 'false') throw new Error(`${key} must be true or false`);
      return value === 'true';
    case 'baseline':
      if (value === 'main' || SHA_RE.test(value) || PR_REF_RE.test(value) ||
          (BRANCH_REF_RE.test(value) && !value.includes('..'))) {
        return value;
      }
      throw new Error('invalid baseline ref');
    default:
      throw new Error('unsupported option key');
  }
}

function parsePerfCommand(body) {
  const firstLine = String(body || '').split(/\r?\n/).map(line => line.trim()).find(Boolean) || '';
  if (!/^\/perf(?:\s|$)/.test(firstLine)) {
    return { matched: false };
  }
  const tokens = firstLine.split(/\s+/).slice(1);
  let preset = 'cuda';
  if (tokens.length > 0 && !tokens[0].includes('=')) {
    const word = tokens.shift();
    if (!Object.hasOwn(PRESETS, word)) {
      throw new Error('unknown preset; use /perf, /perf cuda, or /perf metal');
    }
    preset = word;
  }
  const config = { ...PRESETS[preset] };
  const seen = new Set();
  for (const token of tokens) {
    const eq = token.indexOf('=');
    if (eq <= 0) {
      throw new Error('options must use key=value syntax');
    }
    const key = token.slice(0, eq);
    const value = token.slice(eq + 1);
    if (!ALLOWED_KEYS.has(key)) {
      throw new Error(`unsupported option key: ${key}`);
    }
    if (seen.has(key)) {
      throw new Error(`duplicate option: ${key}`);
    }
    seen.add(key);
    config[key] = validateOption(key, value);
  }
  return { matched: true, config };
}

async function reply(github, context, issueNumber, body) {
  await github.rest.issues.createComment({ ...context.repo, issue_number: issueNumber, body });
}

async function admitPerfTrigger({ github, context, core }) {
  const { issue, comment, repository } = context.payload;
  if (!issue?.pull_request || context.repo.owner !== 'Mesh-LLM' || context.repo.repo !== 'skippy') {
    core.setOutput('run', 'false');
    return;
  }

  let parsed;
  let parseError = null;
  try {
    parsed = parsePerfCommand(comment?.body);
  } catch (error) {
    parsed = { matched: true };
    parseError = error;
  }
  if (!parsed.matched) {
    core.setOutput('run', 'false');
    return;
  }

  if (comment?.user?.type === 'Bot' || !comment?.user?.login) {
    core.setOutput('run', 'false');
    return;
  }
  const { data: perm } = await github.rest.repos.getCollaboratorPermissionLevel({
    ...context.repo, username: comment.user.login,
  });
  if (!['write', 'maintain', 'admin'].includes(perm.permission)) {
    await reply(github, context, issue.number, 'Controlled `/perf` runs require repository write access.');
    core.setOutput('run', 'false');
    return;
  }

  const { data: pr } = await github.rest.pulls.get({ ...context.repo, pull_number: issue.number });
  if (pr.state !== 'open' || pr.head?.repo?.id !== repository.id || pr.base?.repo?.id !== repository.id) {
    await reply(github, context, issue.number, 'Controlled `/perf` runs require an open same-repository pull request.');
    core.setOutput('run', 'false');
    return;
  }

  if (parseError) {
    await reply(
      github, context, issue.number,
      `Invalid \`/perf\` command (${parseError.message}). Usage: \`/perf\` (Spark CUDA), \`/perf metal\` (Mac Studio Metal), or add \`backend=...\`, \`models=...\`, \`nodes=...\`, \`servers=...\`, \`rounds=1..9\`, \`reference=true|false\`, \`trace=true|false\`, \`baseline=main|SHA|pr:N|branch:NAME\`.`,
    );
    core.setOutput('run', 'false');
    return;
  }

  const { config } = parsed;
  const runUrl = `${context.serverUrl}/${context.repo.owner}/${context.repo.repo}/actions/runs/${context.runId}`;
  await github.rest.reactions.createForIssueComment({
    ...context.repo, comment_id: comment.id, content: 'rocket',
  });
  await reply(
    github, context, issue.number,
    `Starting controlled A/B perf run for PR #${issue.number} ([workflow run](${runUrl})): \`backend=${config.backend}\`, \`models=${config.models}\`, \`nodes=${config.nodes || 'any'}\`, \`servers=${config.servers || 'default'}\`, \`rounds=${config.rounds}\`, \`reference=${config.reference}\`, \`trace=${config.trace}\`, \`baseline=${config.baseline}\`.`,
  );

  core.setOutput('run', 'true');
  core.setOutput('candidate', `pr:${issue.number}`);
  core.setOutput('baseline', config.baseline);
  core.setOutput('reference', String(config.reference));
  core.setOutput('backend', config.backend);
  core.setOutput('models', config.models);
  core.setOutput('nodes', config.nodes);
  core.setOutput('servers', config.servers);
  core.setOutput('rounds', String(config.rounds));
  core.setOutput('trace', String(config.trace));
  core.setOutput('label', `pr-${issue.number}`);
}

module.exports = { parsePerfCommand, admitPerfTrigger };
