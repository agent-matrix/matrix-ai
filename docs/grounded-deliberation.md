# Grounded catalog reads

The pilot is opt-in. An operator can add `matrixhub.read_profiles` to the
service settings YAML. Each entry describes one independently reviewed,
low-risk read that requires no other steps. Review the verifier and the
specific proof against the capability before configuring a profile. Example
fixture for a disposable environment only, with no live releases enrolled:

```yaml
matrixhub:
  base_url: https://catalog.invalid
  read_profiles:
    - term: voice
      capability: voice.read
      release:
        publisher: io.example
        product_id: voice
        version: "1.0.0"
        transport: stdio
        artifact_digest: "sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
      runtime: python-3.12
      proof_ref: proof:voice
      verifier: independent-reader
      criterion: Exact response
```

The Hub must support the LM-014 evidence projection. Only the configured
term is sent to its keyword search. The top five are filtered by the full
release identity, proof reference, time window, runtime and capability.
A profile alone cannot produce a recommendation. Term matching uses whole
tokens. A single supported term selects this path in v1 chat, including
streaming. Ambiguous requests need clarification. A catalog question with
no match or no current evidence returns no sources. General chat retains
the existing provider path, limits and response format.

For `POST /v2/deliberate`, include the requested capability in
`capabilities`. This pilot accepts optional context entries of the form
`{"note":"..."}`. Other prerequisites need separate handling. MatrixLLM
chooses among eligible IDs. The service builds the read step from approved
fields, checks the Hub again and returns
`evidence_by_plan[plan_id][step_id]` alongside the original PlanIR fields.
The immutable revision here is the artifact digest. It does not identify a
repository commit. Consumers must revalidate before use. Selection provides
no authorization or funding.

Unsupported requests, missing evidence and invalid proposals return 422
with a machine-readable `detail.code`. Catalog and model outages return
503. There is no model fallback within this profile. Set `read_profiles: []`
to stop selection. Removing the key entirely restores legacy deliberation,
including its ungrounded fallback. Restart the service after changing settings.

## Replay

Run `python -m pytest -q tests/test_grounded_deliberation.py` with the
project dependencies. To include the real HttpMatrixAI and schema check,
also install jsonschema and put the reviewed matrix-os checkout
(`02880eb2e4d20caffa37be8c1275608104854a6e`) on PYTHONPATH.
The fixture uses the actual routes with local catalog and model doubles.
No service endpoint, paid model or external credential is needed.
