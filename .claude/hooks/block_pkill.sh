#!/bin/bash
# PreToolUse hook (Bash): refuse pattern-based kills (user rule, 2026-11-24).
# `pkill -f X` / `pgrep -f X` / `killall` match the command line of the very shell that runs
# them whenever that command line also contains X (it nearly always does: the same command
# launches, greps or names X), so they kill their own shell (exit 144) or a launcher by accident.
# This bit half a dozen times a day. Kill by pid instead.
cmd=$(jq -r '.tool_input.command // ""')
if printf '%s' "$cmd" | grep -Eq '(^|[^[:alnum:]_.-])pkill([[:space:]]|$)|(^|[^[:alnum:]_.-])pgrep([[:space:]]+-[^[:space:]]+)*[[:space:]]+(-[[:alnum:]]*f[[:alnum:]]*|--full)([[:space:]]|$)|(^|[^[:alnum:]_.-])killall([[:space:]]|$)'; then
  jq -n '{
    hookSpecificOutput: {
      hookEventName: "PreToolUse",
      permissionDecision: "deny",
      permissionDecisionReason: "Blocked by project rule (CLAUDE.md, Shell rules): no pkill (any form), pgrep -f, or killall. Pattern kills match the shell running this very command and kill it (exit 144). Kill by pid: read a pid file (kill $(cat build/X.pid)), or list pids with ps -eo pid,args | grep \"[p]attern\" | awk '"'"'{print $1}'"'"' in a command that does not also contain the plain pattern, then kill those pids."
    }
  }'
fi
exit 0
