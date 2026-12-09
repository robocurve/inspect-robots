**Core:** `inspect-robots plugin init NAME --kind policy|embodiment` scaffolds
a pip-installable plugin package with entry-point registration, a NumPy-only
template adapter, and registration, conformance, and smoke-rollout tests. The
conformance kit gains `check_plugin`/`assert_plugin_conformant`, a one-line
check that a registered component's registration, metadata, and interface
conform (embodiments also get the declaration and evaluation-interface
checks).