# ACU idle learning release handoff

## Lifecycle and authorization

Router schedules learning for the existing acu-mem lifecycle. A request needs the verified caller capsule to arm a job. The Console binds the grant to the original consumption record, account and Token. PlugMem resolves that account through its current Router tenant map and uses the tenant's existing `router` graph and configured embedding backend. The original account and Token fund model calls through the existing Console ledger. `Frank_1998` and `wzr0012026` are acceptance accounts.

A successful terminal text response starts the deadline when downstream delivery finishes. Router rounds up to the next Unix second and adds six hours. Genuine continuation and compact cancel the pending job under the same user lock used by the scheduler. Incomplete responses and requests that leave tools active cannot arm a job. Compact keeps its immediate write path. Idle selects uncovered events from the session's first eligible activity after activation. A shared trajectory claim prevents compact and idle from learning the same events. The job contains identifiers, a payload digest and a restricted grant encrypted using a key derived from the existing private lifecycle key. Router discards the grant from the job at terminal state.

PlugMem rechecks the current tenant mapping and obtains Console preflight for the exact operation, graph and payload before inference. Console rechecks current authorization and quota at every model step. The model step key is deterministic within the operation. PlugMem binds the operation to the grant and preserves its receipt across application restarts. A crash after Router claims a job and before PlugMem accepts it can leave a terminal `unavailable` claim. Once Router commits a claim, ambiguous results trigger receipt reads for the same operation. An abrupt process loss can also leave a session's activity ambiguous and suppress new idle scheduling in that session.

## Release sequence

1. Re-read the canonical `deploy-acu` skill and its service, blue/green, repository and release-unit runbooks. Use the authoritative environment and record the current release manifests, route generations and rollback images.
2. Release the Console grant implementation through its normal frontend blue/green unit. Keep the existing Console worker handoff and restricted acceptance behavior for that release. Apply the canonical private proxy update using the existing reviewed `render-acu-mem-transition`, `apply-acu-mem-transition`, and `finish-acu-mem-transition` procedure. The route closes on absent upstream and the public Console proxy returns 404 on the entire private prefix. Verify routes for both slot generations. This proxy change uses an independent reviewed transition, including when the reviewed environment is byte-for-byte unchanged.
3. Deploy PlugMem with its existing service procedure and retain the same Chroma path, tenant map, embedding configuration and SQLite ledger. Apply `deploy/acu-api-direct-idle-learning.patch` to the HTTPS `acu-api-direct` vhost through the reviewed procedure in `deploy/router-operation-receipt.md`. Check that the original health, retrieve, compact write and receipt routes still work. Confirm the three new locations reject missing credentials or wrong method/path, with no paid call.
4. Independently apply and verify Router migration `0045_acu_mem_idle` via `release-unit.py prepare-supplier-migration` and the existing migration launcher. The route guard consumes the exact completed migration receipt at Router prepare. The previous Router slot can continue against the additive schema. Release Router through its canonical blue/green unit after both private hops are available and the Console slot supports the grant. The existing Router lifecycle configuration enables scheduling in the new image.
5. Keep the standard release probe and restricted-token drain. The manifest's `expectLearning` check assumes each ordinary terminal creates an immediate learning claim. For the new Router image, use the supported `expectLearning: false` setting for the standard terminal probes. Check immediate compact separately with a real compact root and the existing `scripts/acu-mem-acceptance-drain.py --request-root ... --learning-root ...` evidence query for that scoped acceptance credential. Keep normal token drain and revocation procedures. Schedule the later read-only check from Router manifest `switchedAt`.

If rollback is needed, route traffic to the retained Router slot through the normal release workflow and let the failed generation drain. Retain the additive migration, PlugMem checkpoints and Console billing records. Run the existing separate reverse transitions for either proxy if needed. Router rechecks later activity and existing claim coverage when deciding whether an already armed job is still eligible.

## Verification at cutover and after expiry

- Use the existing restricted synthetic probe credentials for the two acceptance accounts. Capture terminal protocol events and consumption acknowledgment. For a normal final with the live caller capsule, use its root request ID to check that the idle job reaches `due` with a six-hour deadline. Send a genuine synthetic continuation in the same session and confirm the first operation becomes `cancelled` and the final new activity gets its own deadline.
- Send the approved compact/recall probe using synthetic text in a fresh acceptance thread. Record compact's learning claim and completion, and the model receipt and final bill under the same caller. Recall the synthetic marker through the current graph using the standard five-second recall path. Correlate by request and operation IDs. The normal billing drain and revocation can cancel future execution for short-lived acceptance credentials, so their due jobs do not provide evidence of successful natural execution.
- At the observation check, read job counts grouped by user and state since the cutover. Check overdue `due`, expired `claimed`, stale `arming`, and `unavailable` counts alongside `completed` and `cancelled`. Read only identifiers, timestamps, hashes, counts and states. An isolated result covers the expiry behavior required for release. Production follow-up reads actual natural expirations as they become available.

Example Router query using a bound `:cutover` value and a read-only transaction:

```sql
SELECT sessions.user_id, jobs.state, count(*) AS jobs,
       count(*) FILTER (WHERE jobs.due_at <= now()) AS reached_deadline
FROM acu_mem_idle_jobs jobs
JOIN acu_mem_idle_sessions sessions USING (session_id)
WHERE jobs.due_at >= :'cutover'::timestamptz + interval '6 hours'
GROUP BY sessions.user_id, jobs.state
ORDER BY sessions.user_id, jobs.state;
```

For an approved operation ID, read PlugMem SQLite `operations.result IS NOT NULL` and its `model_steps.step` and `call_key`, scoped to the mapped tenant. Match those keys to Console `acu_mem_calls` scoped to the original user and Token. For paid embeddings confirm the original-account consumption log and for chat confirm `acu_usage_finalizes.status = 'finalized'`. Review mismatches against the existing receipt and accounting records before taking corrective action.

## Isolated evidence

- Router tests use disposable PostgreSQL 16.16 and a synthetic Console handoff, gateway, provider and PlugMem. The fixture asserts the six-hour production calculation, advances only the disposable due row, and runs two schedulers against the same database. It verifies tool handling, retry, same-session continuation, immediate compact coverage, and one deferred submission.
- PlugMem fixtures cover standard and E5 private model calls, exact-body preflight, credential/tenant denial, deterministic step IDs and checkpoint replay. The existing Nginx HTTPS test applies and reverses both PlugMem route patches against a disposable service.
- `test/fixtures/acu-mem-idle-console-proxy_test.go` in Router runs real Console authorization and billing fixtures with local Nginx configured by the canonical renderers. A issues the grant, B validates and bills the original user/Token, then A serves the same receipt and rejects repeated inference. The public proxy rejects both grant paths. See the Router PR for the fixture invocation and revisions.
