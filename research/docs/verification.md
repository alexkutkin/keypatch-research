# Package checks

The historical private package was assembled from the archived V4 research source and the later
RU slice. The two LightGBM model files, priority policy and Russian-slice
results are byte-for-byte identical to the archived/restored originals.

- Python source files parse successfully; all included JSON artifacts parse.
- The reproduction runner passes `bash -n`.
- Both frozen LightGBM files load with LightGBM 4.7.0: 87 features, 230 trees.
- The packaged `ru_slice.py` was rerun on Linux CPU with the restored
  corpora and count-LM tables in an isolated work directory, without refitting
  either LightGBM model. **Its entire output JSON was byte-for-byte identical**
  to the frozen `v4/ru_slice_metrics.json` (all six subsets).
- The full fresh download/retrain runner was not executed during packaging.
  It is adapted from the archived reproduction pipeline, not claimed to
  have been independently reproduced end to end.

Historical model and result integrity (SHA-256). The trained model files are excluded from this public snapshot:

```
e454a4dd8b74937cedea2237846f82159f3b6a7269ee618030f4d1a2f635cf6a  v4/model.txt
03aa240308c2acf2945b9eb134ddae669c01d121223aed8726581dddb1b921de  v4/model_a.txt
d1e6e0d59dc7cf6b63fc10bfde709682fbf95a8b78ff8a3dd9be1f89ababa9b7  v4/guard_priority_policy.json
22c0bfcbeb3650a7fe40460c2833c169b32409023e253d76ac2ce49a031250e2  v4/ru_slice_metrics.json
```
