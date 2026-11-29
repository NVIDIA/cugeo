<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Take a validated change through review

Compare the tested revision with the current head. If it changed, [check the new revision](check-a-change-before-review.md) before asking for a review.

Give a reviewer the issue, the base and head commits, the checks you ran, and any outstanding validation. Start a fresh review session. Use a different harness and model provider when available. For the full workflow, see [Agent workflow](../../agent-workflow.md).

If the checkout uses the Markdown tracker, record the head under review and append the review result there. Set `issue` to the numeric item ID and put the report in `review.md`.

```bash
head=$(git rev-parse HEAD)
python3 tools/markdown_issues.py update "$issue" --review "$head" --apply
python3 tools/markdown_issues.py note "$issue" --body-file review.md \
  --author reviewer --kind review --commit "$head" --apply
```

Resolve confirmed findings and rerun affected checks on the updated head. Hand the maintainer the final commit, test outcomes and review notes.
