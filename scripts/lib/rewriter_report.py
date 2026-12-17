"""Admit generator reports for initial transformation and idempotence."""

import json

VERDICTS = {"already_transformed", "transformable", "unsupported_shape", "error",
            "supported_auxiliary", "supported_whole_model"}


def load(path, idempotence=False):
    with path.open("rb") as stream:
        raw = stream.read(16 * 1024 * 1024 + 1)
    if len(raw) > 16 * 1024 * 1024:
        raise ValueError("report exceeds 16 MiB")
    report = json.loads(raw)
    builders = report["builders"]
    if not isinstance(builders, list) or not builders:
        raise ValueError("rewriter emitted no builder records")
    refused, inherited, remaining = [], [], []
    for builder in builders:
        verdict = builder["verdict"]
        filename = builder.get("file") or "<unknown>"
        if verdict not in VERDICTS:
            raise ValueError(f"unknown generator verdict: {verdict}")
        if verdict == "already_transformed":
            inherited.append(filename)
        elif verdict == "transformable":
            remaining.append(filename)
        elif verdict in {"unsupported_shape", "error"}:
            refused.append(f"{filename}: {builder.get('unsupported_reason') or verdict}")
        elif verdict == "supported_whole_model":
            # A whole-model verdict is a claim that the builder genuinely
            # cannot be partitioned, proved by its sequential layer domains.
            # Without that proof the verdict is indistinguishable from a
            # generator that quietly gave up, so require the evidence. The
            # rewriter must prove it: no exemption file admits a builder the
            # rewriter could not, because a builder shipped without the block
            # boundaries it needs fails silently at run time.
            proof = builder.get("proof")
            evidence = proof.get("scope_evidence") if isinstance(proof, dict) else None
            if (not isinstance(proof, dict)
                    or proof.get("execution_scope") != "multiple_sequential_layer_domains"
                    or not isinstance(evidence, list)
                    or not any(isinstance(item, str) and item.strip() for item in evidence)):
                raise ValueError(
                    f"whole-model verdict without sequential-domain proof: {filename}")
    if refused:
        # An unproven builder is a hole in both passes: the second pass runs
        # on the transformed tree, where a refusal is exactly the builder the
        # shipped shard left without block boundaries.
        raise ValueError("rewriter refused decoder builders: " + ", ".join(refused))
    if idempotence:
        if remaining:
            raise ValueError("second rewriter pass still has edits: " + ", ".join(remaining))
    elif inherited:
        raise ValueError(
            "first rewriter pass received transformed model builders: "
            + ", ".join(inherited))
    counts = {key: value for key, value in report.get("summary", {}).items()
              if key in VERDICTS and value is not None}
    if any(type(value) is not int or not 0 <= value < 2**63 for value in counts.values()):
        raise ValueError("invalid rewriter summary count")
    return counts
