#!/usr/bin/env bash
set -euo pipefail

if [[ "${1:-}" == '--verify-author' ]]; then
    [[ "${SKIPPY_UPGRADE_APP_BOT_ID:-}" =~ ^[1-9][0-9]*$ ]]
    [[ "${SKIPPY_UPGRADE_APP_SLUG:-}" =~ ^[A-Za-z0-9-]+$ ]]
    actual=$(gh api "/users/${SKIPPY_UPGRADE_APP_SLUG}[bot]" --jq .id)
    if [[ "$actual" != "$SKIPPY_UPGRADE_APP_BOT_ID" ]]; then
        echo '::error::Configured publisher bot ID does not match the authenticated App.' >&2
        exit 1
    fi
    echo 'Publisher bot identity matches the authenticated App.'
    exit 0
fi

# The caller supplies only whether the private-key secret exists, never its value.
missing=0
if [[ -z "${SKIPPY_UPGRADE_APP_ID:-}" ]]; then
    echo '::error::Configure the SKIPPY_UPGRADE_APP_ID Actions variable before starting a changed-pin llama upgrade.' >&2
    missing=1
fi
if [[ ! "${SKIPPY_UPGRADE_APP_BOT_ID:-}" =~ ^[1-9][0-9]*$ ]]; then
    echo '::error::Configure the numeric SKIPPY_UPGRADE_APP_BOT_ID Actions variable before starting a changed-pin llama upgrade.' >&2
    missing=1
fi
if [[ "${SKIPPY_UPGRADE_APP_KEY_CONFIGURED:-false}" != 'true' ]]; then
    echo '::error::Configure the SKIPPY_UPGRADE_APP_PRIVATE_KEY Actions secret before starting a changed-pin llama upgrade.' >&2
    missing=1
fi
if [[ "$missing" == 1 ]]; then
    echo 'Upgrade publication is not configured; candidate preparation has not started.' >&2
    exit 1
fi
printf '%s\n' 'Upgrade publisher credential settings are present; verifying App access next.'
