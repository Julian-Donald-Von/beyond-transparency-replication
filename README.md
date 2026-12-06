# Beyond Transparency — Computational Replication Materials

Replication materials for **Beyond Transparency: Rethinking the Epistemic Foundations of Legal Attribution in AI Systems**, by Feng Dongle, Independent Researcher.

## Download

[Download the complete replication release](https://github.com/Julian-Donald-Von/beyond-transparency-replication/releases/tag/v2026.12.06).

The release provides the complete ordinary ZIP archive, `Beyond_Transparency_Replication_Materials.zip`, and its SHA256 checksum. The same 422 files are available in the `Supplementary_Materials` directory for browsing or cloning.

ZIP SHA256: `40be79ef827f417033e84ebfa9915a35c6af68b2c45af93ed55fbc62320635a8`

## Contents

- Exact source inputs and the reviewed data loaders and encoders.
- All 15 final fitted models, accepted-restart weights, and saved predictions.
- All 117 explanation runs, 81 saved last-query coalition designs, and paired-bootstrap draws.
- Five complete CSV result tables and three constructed controls.
- Fitting and explanation-generation programs, protocols, environment records, and independent reconstruction programs.

The fitted-model results use the final weights accepted on 1 December 2026. The numerical tables and controls accompany the December 2026 working manuscript.

## Reconstruct the archived results

After extracting the release ZIP, or from the repository root:

```sh
python Supplementary_Materials/Code/reproduce_saved_results.py
python Supplementary_Materials/Code/verify_source_results.py
```

The first command requires Python and NumPy and reconstructs the saved-array analyses. The second uses the recorded scientific environment to independently reconstruct designs, training objectives, predictions, and explanations from the supplied source inputs. These commands use the saved final weights and do not refit models.

The delivery verification covered 15 models, 117 explanation runs, 81 independent SVD problems, and 438 saved-array comparisons. Both reconstruction programs passed. Full refitting and explanation-generation instructions are in `Supplementary_Materials/Code/Fitting/README.txt`; the protocols distinguish new optimization runs from reconstruction of the archived results.

## Documentation and provenance

- [Archive guide](Supplementary_Materials/README.txt)
- [Full fitting and explanation instructions](Supplementary_Materials/Code/Fitting/README.txt)
- [Recorded environment](Supplementary_Materials/Evidence/ENVIRONMENT.json)
- [Dataset sources and attribution](Supplementary_Materials/DATA_SOURCES.txt)
- [Complete per-file checksum manifest](Supplementary_Materials/SHA256SUMS.txt)

The supplied datasets retain their source attribution. Original absolute paths in provenance records identify the source used in the study; the supplied programs resolve the included files through relative paths. The archive's existing files are preserved byte for byte.
