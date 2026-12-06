Fitting and explanation source code

Source_Data contains the exact input files and reviewed encoder/loader used by the final experiment. The dataset files are attributed in DATA_SOURCES.txt and in the article. The NIJ file contains the public challenge data; load_official_train selects the official training side before the declared internal split. Its official test side is excluded from fitting and reported analysis.

The only computational-file portability edit is run_experiments.py BASE: it resolves the supplied Source_Data tree rather than the original sibling project tree. Numerical functions and optimization settings are unchanged. File hashes record this edit separately from the original source hash.

To verify final saved weights and explanations against these inputs without fitting, run Code/verify_source_results.py from the archive root or any other working directory. It reconstructs the designs, training objectives and restart predictions and solves the saved last-query coalition regressions. Use the recorded dependency versions in Evidence/ENVIRONMENT.json.

To refit in a fresh copy of the Fitting directory with its sibling Source_Data directory, run run_adam.py, stabilize_models.py, and, for any exhausted fit, stabilize_retry.py. Then run run_final_domain.py --domain credit, --domain adult, and --domain nij, followed by final_verify_results.py. These commands create new outputs in that copy of Fitting. No saved result is silently substituted. Nonconvex optimization can follow a different path across numerical environments; exact reconstruction of this paper uses the supplied final weights and arrays. Optimizer and explanation repeats have the roles stated in Appendix A.
