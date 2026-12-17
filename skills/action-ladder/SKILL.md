---
name: action-ladder
description: Choose reversible ablations by cost and evidence, including communication and host stalls.
scope: generic
---
# Choosing an intervention

Start with the measured critical path. Change one mechanism at a time against the selected parent.
Use the lowest-cost reversible experiment that separates competing explanations.
Layer names in the task context describe the change. They impose no ordering or quota.

- For idle gaps, align enqueue, transfer and device busy intervals. Test the smallest independent change.
- For a missing fast path, compare actual call counts or kernel traces, active shapes and data types.
- For communication delays, compare rank arrival times, collective share and host stalls. Check topology when observable.
- For input stalls, measure loader wait separately. Keep cached or synthetic diagnostic data out of formal timing.
- For compilation, separate first-use costs from steady execution, and report graph breaks and shape churn.

State the expected change, which observation would refute it, and how to undo it. A skipped path or a missing counter is not evidence of a speedup.
