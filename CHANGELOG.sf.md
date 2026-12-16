# Changelog

All notable changes to the StreamingFast Firehose fork of morph-l2/morph-reth are documented here.

This changelog covers Firehose-specific changes only. For upstream changes, see the
[morph-l2/morph-reth repository](https://github.com/morph-l2/morph-reth).

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/).

## morph-reth-v1.6.0-fh3.1

### Added

* Add Firehose v3.1 tracing on Reth `v2.12.1`, on top of upstream morph-reth `v1.6.0` ([#1](https://github.com/streamingfast/morph-reth/pull/1)). Every block the node
  executes is written to stdout as a `FIRE BLOCK` line for a `fireeth reader-node` to consume.
  Firehose is enabled by default; pass `--no-firehose` to turn it off.
* Add the StreamingFast release workflow: the `ghcr.io/streamingfast/morph-reth` image bundles `fireeth` and
  `morph-reth`, and the `morph-reth` binary is attached to each GitHub release.

### Changed

* Set `ReceiptData.wrapped_main_call_index` (same value as `MorphTrxOutput.main_call_index`) for token-fee `MorphTx` using the wrapper layout, so the Firehose tracer no longer depends on the Morph transaction type to find the main call. It is left unset for every other transaction.
* Use the published `firehose-tracer` / `firehose-tracer-test` 5.8.1 and the `morph-reth-v2.12.1-fh3.1` tag of `streamingfast/reth`, replacing the pinned PR commits.
