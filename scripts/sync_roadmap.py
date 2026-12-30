# scripts/sync_roadmap.py
import re
import subprocess
from pathlib import Path

roadmap = Path("ROADMAP.md").read_text(encoding="utf-8")
current_milestone = None

for line in roadmap.splitlines():
  # Detect milestone headings: "## Milestone 0: ..."
  m_match = re.match(r"^##\s+(Milestone\s+\d+:.+)", line)
  if m_match:
    current_milestone = m_match.group(1).strip()
    print(f"Creating milestone: {current_milestone}")
    subprocess.run(
        [
            "gh",
            "api",
            "repos/:owner/:repo/milestones",
            "-f",
            f"title={current_milestone}",
        ],
        check=False,
        stdout=subprocess.DEVNULL,
    )
    continue

  # Detect task checkboxes: "- [ ] ..."
  t_match = re.match(r"^-\s+\[\s\]\s+(.+)", line)
  if t_match and current_milestone:
    task = t_match.group(1).strip()
    # Strip markdown bold/links for cleaner issue titles
    clean_title = re.sub(r"\*\*(.+?)\*\*", r"\1", task)
    print(f"  Creating issue: {clean_title}")
    subprocess.run(
        [
            "gh",
            "issue",
            "create",
            "--title",
            clean_title,
            "--body",
            f"Task from `{current_milestone}` in `ROADMAP.md`.",
            "--milestone",
            current_milestone,
        ],
        check=False,
    )