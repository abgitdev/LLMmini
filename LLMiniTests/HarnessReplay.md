# Harness replay tests

Pass an absolute snapshot directory through the XCTest environment variable
`LLMINI_REPLAY_TRACES`. For an Xcode test action, set it in the test scheme or
test plan. The replay tests skip when the path or required snapshot files are
absent. Keep the snapshot outside the repository.

The directory contains a checkpointed copy at `store/Chats.store`, generation
receipts in `diag/Generation/`, and `cases.json`. Copy any available project
command logs into `cmdlogs/<project>/<log-ID>.log`.

Use chat primary keys from the supplied store in `cases.json`. This example shows
the format with sample keys.

```json
{
  "chats": [1, 2, 3, 4, 5],
  "successfulFingerprintChats": [1],
  "successfulDetectorChats": [1, 2],
  "identicalLoopChat": 3,
  "failingTestChat": 4,
  "guiLoopChat": 5
}
```

`chats` lists the full cohort, in replay order. The two successful groups
select traces for the fingerprint and detector assertions. Select a repeated
no-op edit, a persistent `testOperationReplacement` failure, and a budget
overrun during GUI checks for the three individual cases. Use a cohort large
enough for the output replay tests, which assert minimum counts for replayed
terminal results, failing builds and tests, and long file reads.
