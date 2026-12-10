"""Open one GitHub issue per new monitoring alarm.

Reads the alarms written by `monitor.py report --alarms-json` and creates an issue,
labelled "monitoring", for each alarm that has no issue yet (open or closed: closing an
issue means "seen and handled", so it is not reopened). There is no limit per run:
every alarm is reported (monitor.py raises at most one per alarm type and flight date).

Uses only the standard library and the token GitHub Actions provides:
    GITHUB_TOKEN=... GITHUB_REPOSITORY=owner/repo python src/monitoring/notify.py alarms.json
    python src/monitoring/notify.py alarms.json --dry-run    # print, create nothing
"""
import argparse
import json
import os
import urllib.error
import urllib.request

LABEL = "monitoring"


def issue_title(alarm):
    return f"[monitoring] {alarm['alarm']}: {alarm['subject']}"


def issue_body(alarm, run_url=None):
    lines = [
        f"**Alarm:** {alarm['alarm']}",
        f"**Concerns:** {alarm['fl_date']}",
        f"**Detail:** {alarm['detail']}",
    ]
    if alarm.get("could_fire_at"):
        lines.append(f"**Detectable since:** {alarm['could_fire_at']} (UTC)")
    if run_url:
        lines.append(f"**Monitoring run:** {run_url}")
    lines.append("\nOpened automatically by the monitoring workflow. Close the issue once it has been handled.")
    return "\n".join(lines)


def plan_issues(alarms, existing_titles):
    """The alarms that need a new issue: no issue with the same title yet, one per title."""
    seen, new = set(existing_titles), []
    for alarm in alarms:
        title = issue_title(alarm)
        if title not in seen:
            seen.add(title)
            new.append(alarm)
    return new


class GitHub:
    def __init__(self, repo, token, api="https://api.github.com"):
        self.repo, self.token, self.api = repo, token, api.rstrip("/")

    def call(self, method, path, body=None):
        request = urllib.request.Request(
            f"{self.api}/repos/{self.repo}{path}", method=method,
            data=None if body is None else json.dumps(body).encode(),
            headers={"Authorization": f"Bearer {self.token}", "Accept": "application/vnd.github+json",
                     "X-GitHub-Api-Version": "2022-11-28", "Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=30) as response:
            return json.loads(response.read() or b"null")

    def ensure_label(self):
        try:
            self.call("POST", "/labels", {"name": LABEL, "color": "d93f0b",
                                          "description": "Opened by the monitoring workflow"})
        except urllib.error.HTTPError as err:
            if err.code != 422:  # 422 = the label already exists
                raise

    def monitoring_titles(self):
        titles, page = [], 1
        while True:
            issues = self.call("GET", f"/issues?state=all&labels={LABEL}&per_page=100&page={page}")
            titles += [issue["title"] for issue in issues]
            if len(issues) < 100:
                return titles
            page += 1

    def create_issue(self, title, body):
        return self.call("POST", "/issues", {"title": title, "body": body, "labels": [LABEL]})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("alarms_json")
    parser.add_argument("--dry-run", action="store_true", help="print the issues instead of creating them")
    args = parser.parse_args(argv)

    with open(args.alarms_json) as f:
        alarms = json.load(f)
    run_url = None
    if os.getenv("GITHUB_RUN_ID"):
        run_url = f"{os.getenv('GITHUB_SERVER_URL', 'https://github.com')}/{os.getenv('GITHUB_REPOSITORY')}" \
                  f"/actions/runs/{os.getenv('GITHUB_RUN_ID')}"

    if args.dry_run:
        for alarm in plan_issues(alarms, []):
            print(f"would open: {issue_title(alarm)}")
        return

    github = GitHub(os.environ["GITHUB_REPOSITORY"], os.environ["GITHUB_TOKEN"],
                    os.getenv("GITHUB_API_URL", "https://api.github.com"))
    github.ensure_label()
    new = plan_issues(alarms, github.monitoring_titles())
    for alarm in new:
        issue = github.create_issue(issue_title(alarm), issue_body(alarm, run_url))
        print(f"opened #{issue['number']}: {issue_title(alarm)}")
    print(f"{len(alarms)} alarms, {len(new)} new issues")


if __name__ == "__main__":
    main()
