# Evaluation protocol and provenance

This is a public summary of the internal design record dated 12 December 2026. It describes the locked comparisons and their sampling units. The repository does not provide an independent registration timestamp.

* [Run registry](registered_runs.csv.gz) contains the 41,387 distinct combinations of stream, layout, planner, controller, checkpoint and operating parameters. A shared run may serve multiple suites. The check uses all 14 registry columns, including suite membership.
* [Families](statistical_families.json) defines the six families of 22, 14, 66, 30, 20 and 12 contrasts. T1, T3 and T4 use 20 streams, T2 and T6 use 15, and T5 uses 15 or 20 depending on the planner. The two timing-cadence checks are outside the families. All comparisons take candidate minus comparator.
* Each seed contributes once after averaging checkpoints within a policy and, for pooled short scenarios, giving each scenario equal weight. Test all sign assignments for the two-sided paired mean statistic and use two-sided Wilcoxon signed ranks. Apply Holm adjustment to each test separately over the complete family. A favorable result requires a negative mean and both adjusted probabilities below 0.05. Use 10,000 BCa draws with seed 20261212 for pointwise intervals.
* Include all arrivals in the service denominator. Check completion through the reporting limit of 12,000 ticks for the two priority planners and 8,000 for RHCR-PP. An incomplete order would require a lower bound and preclude a complete-cohort mean. Active-window throughput and utilization cover ticks from 200 to the end of demand, excluding the latter. Delivery times include the drain.
* The sensitivity suites use separate seed blocks starting at 90000. Within each concentration setting compare the same orders across policies. The base cost uses mean delivery time plus the reassignment fraction times a price between 0 and 400. The original-group and order-level decompositions, conditional waiting calculations, nominal-limit comparison, post-cutoff areas, expected costs, penalty examples and paired resampling of price intervals are post hoc. They add no hypotheses or runs to these six families.

## Identifying the files

The [original statistical receipt](../locked/stats_summary.json) records SHA-256 `9a01a01d46855989bec2f33f3fbcddb42e377fe8e6b6a98df0f4c5b9ce674c27` for the internal family file. The distributed JSON has a public title and different Unicode escaping. Its bytes are identified in [SHA256SUMS](../../SHA256SUMS).

The two parsed documents are identical after removing the top-level display title. Both yield SHA-256 `59c19fc2615627696f1c5cf111d09a26ca8c79d9d67f6d68c67d1bdc57d3a8e2` when serialized by Python with sorted keys, ASCII escaping and compact separators. [The verifier](../../scripts/verify_archive.py) checks this digest, including the status, definitions and all 164 hypotheses.
