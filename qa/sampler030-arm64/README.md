# Pure sampler source-slice evidence: official Blood 0.0.30

**Scope:** standalone numerical sampler tests using the existing synthetic logits and existing assertions. No model, weights, inference pipeline, GPU execution, live/provider input, private cache, full application build, or publication.

## Exact input boundary

- Fork source: [`75d3988981936a141144d25f2130d9523bdf4f5e`](https://github.com/JukeNews/llama.blood/tree/75d3988981936a141144d25f2130d9523bdf4f5e) (13 original owner tests).
- Upstream reference: [`7accbc030a445b399b7f8cfc548fdd378aa971d1`](https://github.com/Heman10x-NGU/llama.blood/tree/7accbc030a445b399b7f8cfc548fdd378aa971d1) (14 original upstream tests). The pinned upstream fixture files have identical Git blobs to that reference's sampler, sampler tests and error type source.
- The runner compiles the two independent isolated sources; exactly the sampler, its original tests, a package/workspace wrapper, and the extracted `namespace bcpp; pub struct GpuError { pub message: str }` type. The extracted type SHA-256 is `08f1f2aafb2ce3114668be7d4503aca9cb649ba38e112c688386f4b32d647eb3`. No GPU implementation is compiled.
- Owner sampler SHA-256 `aec7d39901871e57e6ad6ff6a4af6bfe16d7dea93722be37e75a853e659cb226`; tests `9824733ba75255d13124630bb17959b25ecda47d9fc75bf3ce900ad2488a96cc`. Upstream sampler fixture `e2cd43a7e1573d4451d2686d33b43521933e58afddb818fb8eb1c7eb55e72d29`; tests `f1d8f4a5937784648d7f65c6f4aed4b0133efb2bbff036feb08ca9eacb5379a7`. All source pins checked before and after execution.

## Verified native RELEASE-mode comparison

Every row uses the pinned official [Blood v0.0.30](https://github.com/anomalyco/blood/releases/tag/v0.0.30) distribution, store vintage `#0a10e4f8`, and `blood test --engine native --release --offline`.

| Native host | Compiler | Actual tests | Evidence |
| --- | --- | --- | --- |
| Windows x64 (AMD64 process) | `#29ac5249` | Owner 13/13; upstream 14/14 | [CI 53091260972](https://github.com/JukeNews/llama.blood/actions/runs/53091260972), [proof b95bb3a4](https://github.com/JukeNews/llama.blood/commit/b95bb3a42d9cb32bb66e7b87ef759bc93ad80163) |
| Linux ARM64 (aarch64 native ELF) | `#a0f93d20` | Owner 13/13; upstream 14/14 | [CI 53101764812](https://github.com/JukeNews/llama.blood/actions/runs/53101764812), Linux job 164436119560, [proof 18831d6a](https://github.com/JukeNews/llama.blood/commit/18831d6a4a847b5f82c7a10eb53570449fa25c23) |
| macOS ARM64 (thin official compiler, no Rosetta) | `#76630ce8` | Owner 13/13; upstream 14/14 | [CI 53101764812](https://github.com/JukeNews/llama.blood/actions/runs/53101764812), Mac job 164436119811, [proof 18831d6a](https://github.com/JukeNews/llama.blood/commit/18831d6a4a847b5f82c7a10eb53570449fa25c23) |

Compiler and standard-store verification used exact per-platform archive and file profiles. Windows archive SHA-256 `cd2afe5aeeb4a63d72cf7800b27bb349a99b069ddbae7592852778dbf9fddbec` with 31-store-file fingerprint `d38ca5365b9f53000c72fba54d249bae3fe527cb021a64beb2f229758f86518e`. Linux ARM archive `db755c912a1de54152ba1cb7bebcc0cf7266356416df4f29e650df3bae96a387` with 39-store-file fingerprint `07907a13f59d6c757905e263680cfd702aa2190943c924c059077da155757414`. Mac ARM archive `302e8fa1c7cdf15822870f8c4577eb7fd1f4796f06beedba6f545f2ac55007ed` with 39-store-file fingerprint `200a672d7c351b09bdfee10c856b131f05e7f9937d4a1aa6e0e0f8a2844b9024`. All three are release-mode component results only. No interpreter/whole application release, binaries, or package delivery is implied.

## Additional local Linux x86_64 RELEASE-mode evidence (not hosted CI)

Earlier isolated native x86_64 executions of the same owner and upstream source slices passed **13/13 and 14/14**, respectively. Their retained native-release logs independently read:
- Owner log SHA-256: `bbdb95133112deb98dcf922e7a848ea38dc47d185c287d2b90356c74fd551ae9`.
- Upstream log SHA-256: `5e1fcb4fb2473c0bf8e9babe84b46b0038789ac3ee33abbb1489430daf364f05`.

The retained sampler, original test, provenance/error-type files exactly match the source hashes above. Both local slices additionally match the current canonical workspace SHA-256 `f43b460a9d5ca2fe8439bd15eea2edab03ed4c41909af71fce51329715d75c49` (toolchain 0.0.30) and package wrapper SHA-256 `2e9b2e45971b6488c575477c2ed0b562e13aa61ac1c50c8ed0473e536e159dd2`. The existing official native x86_64 compiler reports Blood `0.0.30 #b47e811c` / store vintage `#0a10e4f8`, executable SHA-256 `40aa10632fa7fbcbbbd40fef9c830db6f9e4e7b67546ec5d76a7f82db5a077d4`; retained corresponding store fingerprint SHA-256 `e6657a0e5b77dba530ffdf8f9d1b78b20ab1b35e53756336047e828738f2e9a5`. The execution logs contain test counts rather than an embedded compiler banner; this is separately retained local proof, not a new hosted Linux x64 CI receipt.

The local owner VM run likewise passed 10/13 and refused the same three original tests with `step_budget_exceeded` (log SHA-256 `2a42a8b9c6d433e7cf20c86245604742c8f8c1ba80273353f8056719923c8b83`). It is not a green VM result. No new tests were run merely to repeat these already retained identical native-release cases.

## Additional modes: preserved limitations

The independent default-mode [diagnostic CI 53101545455](https://github.com/JukeNews/llama.blood/actions/runs/53101545455) was not green. Mac owner release and native dev each passed 13/13; the owner dev VM passed 10/13 but refused three cases with `step_budget_exceeded`:
- a banned token is never drawn among 32000 equal winners;
- sampler same seed same tokens;
- sampler top k zero full vocab.

Linux ARM owner release passed 13/13; owner native dev passed 12/13, with the single 32,000 equal-winners test timed out at the default 30 seconds. Both hosts stopped before the upstream additional modes. These were bounded execution-limit observations, not proof of a numerical assertion failure or a successful whole development suite. No undocumented VM step-budget control was changed.

### One named Linux ARM64 native-dev timeout diagnostic

The compiler recommended a 60-second allowance for the exact test `bcpp.a banned token is never drawn among 32000 equal winners`. The first proposed CLI invocation [CI 53102034662](https://github.com/JukeNews/llama.blood/actions/runs/53102034662) was rejected by the CLI parser because `--exact` requires a `-k` filter. It did not execute a test.

In the corrected [CI 53102188014](https://github.com/JukeNews/llama.blood/actions/runs/53102188014), [proof df776ae6](https://github.com/JukeNews/llama.blood/commit/df776ae61acebe52752a3b5ba8e3c8ca43defb1c), the original compiler-recommended positional selector first listed exactly one test. The exact original test then ran once in native dev with:

```
blood test 'bcpp.a banned token is never drawn among 32000 equal winners' --engine native --dev --offline --timeout='bcpp.a banned token is never drawn among 32000 equal winners=60' --slowest 1
```

It passed (1/1; exit 0; zero failed/skipped/refused). The compiler reported **46,164 ms** for that test; total command wall time including compilation was **48.836 s**. No source or assertion was changed. The 60-second test-specific allowance is sufficient for this measured single case, and the 30-second default timeout remains documented. This does not claim the full native-dev suite now passes at the default timeout, or that the VM refusals are fixed.

Prior separate C FP16-bridge and large-file mapping investigations are not represented by this sampler evidence. No upstream PR or production branch, tag, release or deployment was changed.
