// Protected callers admit collaborators and the repository's configured upgrade App.
module.exports = async function ({ github, context, publisherBotId }) {
  const { pull_request: pr, repository } = context.payload;
  if (pr.base.repo?.id !== repository.id || pr.head.repo?.id !== repository.id ||
      !/^[a-f0-9]{40}$/.test(pr.head.sha)) {
    throw new Error('Native CI requires a same-repository PR and an immutable source');
  }
  if (pr.user.type === 'Bot') {
    const match = /^([A-Za-z0-9-]+)\[bot\]$/.exec(pr.user.login);
    if (!match || !/^[1-9][0-9]*$/.test(publisherBotId || '') ||
        String(pr.user.id) !== publisherBotId || pr.base.ref !== 'main' ||
        !/^automation\/llama-[a-f0-9]{12}$/.test(pr.head.ref)) {
      throw new Error('Native CI requires the configured upgrade publisher App');
    }
    return;
  }
  const { data } = await github.rest.repos.getCollaboratorPermissionLevel({
    ...context.repo, username: pr.user.login,
  });
  if (!['write', 'maintain', 'admin'].includes(data.permission)) {
    throw new Error('Native CI requires a trusted PR author with repository write access');
  }
};
