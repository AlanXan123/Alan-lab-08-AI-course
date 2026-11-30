# Design notes

## 1. What the program remembers, and what it recomputes

| Information | Saved or recomputed? | Why |
| --- | --- | --- |
| Q table | Saved | Learned estimates are needed for the next update; rebuilding them would replay earlier days. |
| State-action visit counts | Saved | The step size uses the number of previous visits to this pair, not just elapsed days. |
| Fee and seed | Saved | Resume validates the required command arguments against the run's identity. |
| Alpha, half-life and epsilon | Saved | Omitted resume settings inherit them; explicit settings must match. |
| Total days trained | Saved | Reports total experience and validates visit counts and the episode position. |
| Agent random-generator state | Saved | Continues the exploration stream after exactly the draws already consumed. |
| Environment stock, episode day and demand random-generator state | Saved through the supplied `get_state()` | The next reward depends on current inventory and the next demand draw; the episode position controls reset timing. |
| Observation | Reconstructed from saved environment stock | It is the same stock, so an additional saved copy could disagree. |
| Discount factor, format marker and version | Saved and checked against this implementation | Prevents loading a checkpoint with incompatible semantics. |
| Legal-action mask and shop parameters | Recomputed from the saved fee and supplied shop | They are deterministic and do not require experience. |
| Greedy policy | Recomputed from Q using the supplied `greedy_policy` | Avoids storing a redundant policy; ties choose the smaller order. |
| Policy score, value-iteration optimum and regret | Recomputed on evaluate | These are evaluation results, not inputs to continued learning. |
| Q hash | Recomputed from contiguous little-endian float64 bytes | Fingerprints the table for comparison, including illegal negative-infinity entries. |
| Checksum | Stored with the payload and verified on load | Detects accidental edits or corruption before restoring state. |

The loop preserves the supplied driver's independent seed streams, update order, visit-dependent step size and reset behaviour. At a calendar cutoff, the update still bootstraps from the observed next stock; only then is the environment reset. Saving happens after these operations, so checkpointing at an episode boundary does not cause an extra or skipped reset.

Saving only the seed, fee and total days would allow replay for a fixed implementation and environment, but that violates the continuation requirement. Replay cost would grow with all earlier experience instead of only the newly requested days, and changes to random draws, code or dependencies could change the reconstructed state. The tests count new environment steps directly and compare full table bytes, visits and both generator states.

The documented local command-line example stopped after 57 days, resumed for 300 more and matched a single 357-day run. Both evaluations printed Q hash `56a770287ee4cacef33fb9c98f6669e6fce94a412c38b8822e88e989898a871b`. The tests additionally exercise stops before, at and after episode boundaries and multi-session continuation in separate Python processes.

## 2. Tools and storage

| Area | Choice | Alternative considered | Reason |
| --- | --- | --- | --- |
| Checkpoint format | Versioned JSON envelope with a SHA-256 payload checksum | Pickle or an NPZ array archive | JSON is inspectable and handles the supplied environment state directly without executable object deserialization. NPZ is compact for arrays but would still need metadata. This small tabular state does not need a storage framework. |
| Array encoding | Finite JSON numbers for legal Q entries; null for illegal entries; a string for infinite half-life | Nonstandard JSON Infinity values | Strict JSON is portable. Python's float round trip preserves the finite binary64 values used by the loop. Load validation reconstructs illegal entries explicitly. |
| File replacement | Sibling temporary file, flush, fsync and `os.replace` | Overwrite the destination directly | Writing directly could destroy an existing checkpoint during an interrupted write. A failed replacement leaves the old destination intact; tests simulate that failure. |
| Command line | Standard-library argparse with a short error handler | Click | Subcommands, types, help and required arguments are sufficient here; another dependency adds no needed capability. |
| Numerical operations | NumPy, as used by the supplied shop and Lab 07 functions | Reimplement the tables with lists | Preserves the supplied interfaces, array layouts and numerical operation order. |
| Testing | Standard-library unittest, subprocess and mock | pytest | The required assertions, temporary files, subtests and process isolation are available without a test dependency. |
| Dependency pinning | Exact NumPy pin in requirements.txt and a virtual environment | uv with a lock file | The pip route is explicitly supported by the contract and works from the repository root. The standard-library tools need no extra package pins. |
| CI | GitHub Actions on Windows and Ubuntu with Python 3.12 | Local-only tests or another hosted CI service | It runs the documented command on every push and pull request, including a clean dependency installation. Both operating systems exercise path and file-replacement behaviour. |

Storage is intentionally coupled to this version of the shop and learning semantics. Same-version, same-dependency continuation is tested; compatibility with arbitrary future NumPy versions is not claimed. The payload checksum detects accidental damage, not malicious modifications by someone who can recompute it.

## 3. Failure behaviour

| Failure | Behaviour | Covering test |
| --- | --- | --- |
| Missing checkpoint | Short error, nonzero status and no output file | `test_missing_damaged_and_wrong_version_checkpoint` |
| Truncated or invalid JSON, invalid encoding, unsupported version | Reject before training or evaluation; no traceback | `test_missing_damaged_and_wrong_version_checkpoint` |
| Edited valid JSON with a stale checksum | Reject with a checksum error | `test_checksum_detects_valid_json_edit` |
| Invalid table shape, illegal entries, visits, settings or environment state | Reject even if the payload checksum has been recomputed | `test_invalid_state_even_with_recomputed_checksum` |
| Missing or out-of-range argument, NaN or disallowed infinity | Short argument/settings error, output untouched | `test_invalid_arguments_leave_output_untouched` |
| Resume setting mismatch | Name the mismatched setting and preserve the original checkpoint | `test_resume_mismatch_preserves_original_file` |
| Unavailable output directory | Short filesystem error | `test_output_parent_missing_is_short_error` |
| File replacement fails | Preserve previous destination and clean up temporary file | `test_failed_atomic_replace_preserves_existing_checkpoint` |
| An implementation accidentally replays earlier days | Regression test fails on the new-step count | `test_saved_resume_at_and_between_episode_boundaries` |
| RNG or visit state is lost at a session boundary | Table/state equality test fails, including separate processes | `test_saved_resume_at_and_between_episode_boundaries`, `test_resume_in_later_processes_including_same_file` |

Checkpoint parsing and argument validation finish before the output can be written. Expected user and filesystem errors are handled at the command boundary. Evaluation and comparison emit exactly one JSON object on standard output; diagnostics go to standard error. Wall-clock fields from comparison are intentionally excluded from deterministic-statistics assertions.

One unhandled failure is concurrent training processes writing to the same destination. Atomic replacement prevents a partly written JSON file, but the last successful writer can replace another valid result. Supporting concurrent writers would require a locking or compare-and-swap protocol and conflict tests. A hard process or power failure may also leave a temporary file; parent-directory durability and recovery from hardware failure are not guaranteed.

## 4. AI-use declaration

I used OpenAI Codex to help implement and test this assignment. Codex transferred the learner functions from Lab 07 and produced the training, checkpoint and command-line modules, regression tests, dependency file and CI workflow. The supplied `lab08_core.py` was kept unchanged.

Codex prepared initial drafts of the documentation. I reviewed and edited them to ensure that they accurately describe the submitted program and that I understand its design decisions.

The program was tested locally, from a fresh clone, and through GitHub Actions on Windows and Ubuntu. The numerical example in the README came from an actual program execution.
