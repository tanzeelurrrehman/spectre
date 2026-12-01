# SPECTRE knowledge v2.3

The local MCP server indexes `corpus/*.json` on startup. `apex.json` retains the prior factual/epistemic corpus (with the irrelevant patch-history entry removed); `coaching.json` contains the founder's 54 conditional coaching records, including 28 legend upgrade preferences; `upgrade_catalog.json` contains 28 unconfirmed upgrade candidate lists from the prior worksheet. See `manifest.json` for source scope and limitations. `user_policy.json` contains a small global doctrine summary, not the whole database.

The server still uses BM25, corpus-trained LSA dense vectors and entity matching. In model mode, SPECTRE performs separate category-filtered searches for evidence rules, tactics, relevant macro/equipment contexts and legends. The merged retrieval has a finite context budget, preserves returned IDs and logs each HTTP call. This prevents generic HUD rules from occupying the entire retrieval allocation. The fixture replay path deliberately retains the original single-query behavior for comparison with PA3's previous tests.

Use `--patch cipher-2026-11` only if the recording is from an applicable build. If unknown, omit the patch option; the runtime retrieves patch-independent rules/doctrine only. The current upgrade candidate catalog is not an independently verified active tree. Author preferences are not universal facts. Do not infer specific perks, ammo, inventory or abilities from unseen footage. Unconfirmed screenshot-only weapon/optic identities were not guessed.

Rebuild with `python -m spectre.knowledge.retrieval` and restart the MCP server after editing corpus files. Run `python -m spectre.tests.evaluate` and `python -m spectre.tests.coaching_v2`. No additional embedding model or internet access is required at inference time.

Scenario extension: `coaching_scenarios.json` adds 12 founder-derived terrain, movement, recovery, pursuit, team and rotation heuristics. Existing 178 chunks retained. Rebuild and restart MCP after applying.

Mechanics extension: `coaching_mechanics.json` adds eight founder-derived conditional heuristics. The previous 190 records are unchanged. Global author policy clarifies the conditions on healing, holstering, utility and disengagement. Restart MCP after installation.

Melee extension: one author-approved conditional finisher heuristic in `coaching_mechanics.json` and one global policy clarification. All previous 198 records are retained; total 199. No exact melee damage, timing or enemy HP assumptions.
