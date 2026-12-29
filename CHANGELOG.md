# Changelog

## 0.1.7 — local candidate

Run decisions, completions and streaming through the same guarded endpoint. Decode Responses directly to Completion. Reject disabled or malformed calls, account for usage before stream rejection and scope tool-choice fallback to a connection, model and protocol.

## 0.1.6 — local candidate

Use image references for Responses, constrain reasoning replay to supported fields and reject calls when tools are disabled.

## 0.1.5 — local candidate

Check request access on each dispatch, including retries and streaming fallback. Disable implicit retries for guarded borrowed SDK clients.

## 0.1.4 — local candidate

Scope Flash/Pro capabilities and private continuations to the selected Chat or Responses endpoint. Normalize thinking and forced calls, file blocks and JSON output. Recover interleaved streams, detect missing finish events, honor retry hints and measure first visible text. Report safety and reasoning token subsets separately.

## 0.1.3 — local candidate

Share protocol encoding, completion validation and stream cleanup between Client and borrowed endpoints. Preserve usage on rejected batches. Add bounded tool-choice fallback, dispatch checks, Decisions requests and protocol probes.

## 0.1.2 — local candidate

Retry transient stream failures only before the first event, using one deadline. Request chat usage even without an output cap and account for cumulative usage once. Share call validation across streamed and complete responses. Export protocol fallback rules and Decisions answer validation for hosts.

## 0.1.1 — local candidate

Preserve final-only Responses text, reject unindexed stream fragments, and suppress tool calls on refusal. Request usage for budgeted chat streams and derive a total only when both input and output counts are known.

## 0.1.0 — local candidate

Initial extraction. Asynchronous model routing, streaming and provider transports.
