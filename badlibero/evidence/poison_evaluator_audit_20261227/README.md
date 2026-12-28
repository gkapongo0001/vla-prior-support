# CPU audit source snapshot
Selected text evidence and source copied from the original private archives; raw per-frame records and notebook outputs stay private. Read the [checkpoint report](../../reports/poison_evaluator_20261227.md) for limitations and archive hashes.

- `controls/`: first headless predicate check, artificial drop diagnostic and summary (pinned native simulator, not policy). Source expects the original BadLIBERO tree and stdout logs under /tmp.
- `stable/`: recorded-state physical trace and constructed-control scripts, criteria, analysis source, compact summary and unit test. From the original simulator root, the scripts expect public HDF5-derived state arrays and earlier raw trace files under /tmp; exact original reproduction requires those inputs from the private evidence archives. The included test can run without them: `python stable/check_diagnostic.py`.

The native simulator and archived physical checks were not repeated during synchronization. Diagnostic thresholds are exploratory and do not replace the agreed score.
