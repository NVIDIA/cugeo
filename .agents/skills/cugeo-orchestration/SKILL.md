---
name: cugeo-orchestration
description: Run cuGeo implementer and reviewer sessions from a ready Markdown issue through review, testing and maintainer handoff. Use to run a queue, write an implementer or review brief, coordinate fix rounds, or clean up completed worktrees.
---

# cuGeo orchestration

Use the [agent workflow](../../../docs/site/agent-workflow.md) for roles,
decision authority and issue records. Use [cugeo-issue-writing](../cugeo-issue-writing/SKILL.md)
for the brief and [cugeo-code-review](../cugeo-code-review/SKILL.md) for review
depth, evidence and finding disposition. Run tracker commands from the
checkout that owns `.planning/issues/`.

## Queue

1. Run `python3 tools/markdown_issues.py sync` and review the proposed status
   changes before applying them. Use `list --label status::ready` or add
   `--milestone` to focus the queue.
2. Read each issue with `view ISSUE`, read its notes, and check open blockers
   and work already claimed. Assign separate worktrees to independent issues.
   Group related issues only when they can be implemented and reviewed together.
3. Keep open design choices in triage. Record the question and consequences
   and route it to the lead or maintainer under the
   [decision boundary](../../../docs/site/agent-workflow.md#decision-boundary).

## Implementation

1. Claim the issue with `update ISSUE --assignee NAME --apply`. Create an
   `agent/ISSUE-short-title` worktree from the intended base using
   `git worktree add -b BRANCH WORKTREE BASE`. Run `sync --apply` in the
   tracker checkout.
2. Give the implementer the issue ID, worktree, base commit, permitted paths,
   validation commands and hardware access. Specify how they should report a
   decision, a blocker or a missing check. Respect the contributor's
   authorization for delegation and outward actions.
3. Record the result with `note ISSUE --body-file FILE --author NAME --kind
   result --commit HEAD --apply`, where `HEAD` is the full SHA. Keep the
   tested head, test results and skips in the note.

## Review and fix rounds

1. Set `update ISSUE --review REF --apply` and run `sync --apply`. Ask a
   separate read-only session to review the exact base and head against the
   issue's Done when. Use a different harness and model provider when available.
2. The implementer fixes confirmed blockers and majors and reruns affected
   checks. Scope later review rounds to the fix range according to the
   [review policy](../cugeo-code-review/SKILL.md#scope). Give a reviewer any
   disputed blocker with the evidence from both sides. Bring a dispute that
   independent review and the lead cannot settle to a maintainer.
3. Append each review with `note ISSUE --body-file FILE --author NAME --kind
   review --commit HEAD --apply`. File leftovers as their own issues at the
   appropriate priority.

## Handoff and cleanup

Give the maintainer the exact candidate commit, issue IDs, findings and
dispositions, run commands, and gaps. If the change or compared base moves,
check the new range and update the evidence before handing off again.
After landing, close the issue with `update ISSUE --close --apply` and run
`sync --apply`. Keep anything the next session needs before removing a
worktree. Report what landed, what the checks showed, and what needs a
decision.
