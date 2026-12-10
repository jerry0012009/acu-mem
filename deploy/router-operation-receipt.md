# Router operation receipt rollout

The patch applies only to the `acu-api-direct` HTTPS vhost. It adds one GET
location before the internal Router deny rule: the account is 1–18 decimal
digits without a leading zero and the operation is an exact lowercase UUIDv4.
The proxy rejects noncanonical paths, queries and other methods, does not send a
request body, and does not cache or retry. PlugMem checks the existing Router
key, mapped tenant and original Token against the unchanged checkpoint ledger.
The receipt does not return the saved result or verify live Console token
status; it is not an inference or settlement endpoint.

## Staged publication and rollback

1. Deploy PlugMem with the receipt handler before adding the HTTPS location.
   Preserve the prior revision, authoritative environment, and the exact
   existing Chroma and SQLite ledger. Verify the original Router health and
   route behavior without issuing paid requests. Do not snapshot-restore over
   newer claims when reverting code.
2. Treat Nginx as a separately reviewed change. Resolve the live vhost symlink,
   record the target and baseline SHA-256, and preserve its original bytes,
   ownership and mode. Apply `acu-api-direct-operation-receipt.patch` to a
   staged copy using `patch --forward --fuzz=0 STAGED_VHOST PATCH`; inspect the
   single hunk and verify the live baseline still matches before installation.
   Validate the full configuration, atomically replace the target (not the
   symlink), and use the normal graceful Nginx reload. If validation or reload
   fails, restore the saved bytes and validate/reload that baseline. Do not
   restart Nginx or change existing location ordering, upstreams or timeouts.
3. Check authenticated Router health and receipt denial with absent or wrong
   credentials. If a previously authorized sample already exists, use only
   `GET` with its original Token and operation ID; do not create a real model
   call to obtain a sample. Then release Router through its canonical blue/green
   workflow, with any paid acceptance separately scoped and authorized.

Roll Router back first if necessary, retaining its peer until normal drain.
To undo ingress exposure, restore the saved vhost (or verify the installed
candidate checksum and reverse the exact patch), validate/reload, and confirm
the receipt returns 404 again while the existing locations remain. Revert
PlugMem code last if needed, keeping all persisted operations and memories.
If receipt confirmation is interrupted or unavailable, leave the original
claim and bill untouched; reconcile against the same key, never replay a paid
POST as a fallback.

## Isolated verification

`python -m pytest -q tests/test_router_receipt_nginx.py tests/test_acu_billing.py tests/test_acu_ab_acceptance.py`

The HTTPS test runs a private Nginx master with a disposable certificate and
all five temp paths isolated, plus real PlugMem and SQLite with a loopback
model stub. It applies/reverses the patch, checks authentication and path/method
boundaries, and reuses the original saved learning result without additional
model calls. On the release host, `ACU_MEM_NGINX_BASELINE` may point to the
read-only live vhost to assert that its relevant baseline matches the fixture.
