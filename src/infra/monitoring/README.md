# Monitoring stack (VM2 → Grafana Cloud)

```
workflow 5 (hourly, on VM2)
  monitor.py ──► GitHub issues (alarms)
       └──────► metrics file ──► Pushgateway ──► Prometheus ──remote write──► Grafana Cloud (dashboard)
```

The ports of the VMs cannot be reached from outside except 8080 (the API), so the dashboard
lives in Grafana Cloud: VM2 only sends data out, and anyone with access to the Grafana Cloud
stack can open the dashboard from anywhere.

| File | Purpose |
|---|---|
| `docker-compose.yml` | Pushgateway and Prometheus, both bound to `127.0.0.1` |
| `prometheus.yml` | Scrapes the Pushgateway, forwards the `flight_monitor_*` series to Grafana Cloud |
| `grafana-dashboard.json` | The dashboard, imported once into Grafana Cloud |
| `secrets/grafana-cloud-token` | The Grafana Cloud access token. **Git-ignored, never committed** |

## One-time setup on VM2

The stack runs from its own folder (`~/monitoring`), not from the GitHub Actions runner's
checkout: the runner cleans its checkout on every job, which would delete the token file.

1. Copy this folder to VM2 and put the Grafana Cloud token (scope `set:alloy-data-write`) in
   the secrets file, readable by the Prometheus container:
   ```bash
   # on your laptop, from the repo root
   scp -r src/infra/monitoring admin@10.17.0.216:~/monitoring
   # on VM2
   cd ~/monitoring
   mkdir -p secrets
   printf '%s' 'PASTE_THE_TOKEN_HERE' > secrets/grafana-cloud-token
   chmod 644 secrets/grafana-cloud-token
   ```
2. Start the stack (it restarts by itself after a reboot):
   ```bash
   docker compose up -d
   docker compose ps
   ```
3. Check that Prometheus sends data without errors:
   ```bash
   docker logs prometheus 2>&1 | grep -iE "remote|error" | tail
   ```

## Hourly trigger (cron on VM2)

Workflow 5 has `schedule: cron "17 * * * *"`, but GitHub never started those scheduled runs
for this repository (none in 9+ hours). So VM2 starts the workflow itself every hour through
GitHub's `workflow_dispatch` API, the same as clicking "Run workflow".

1. Store a GitHub token that may start workflows on this repository (fine-grained: "Actions:
   Read and write" on this repository; or classic: scope `repo`), without it appearing on screen
   or in the shell history. Paste the token after pressing Enter:
   ```bash
   read -rs TOKEN && printf '%s' "$TOKEN" > ~/monitoring/secrets/github-dispatch-token && unset TOKEN
   chmod 600 ~/monitoring/secrets/github-dispatch-token
   ```
2. Test it once. `204` means GitHub accepted it, and a new run of workflow 5 appears:
   ```bash
   curl -s -o /dev/null -w '%{http_code}\n' -X POST \
     -H "Authorization: Bearer $(cat ~/monitoring/secrets/github-dispatch-token)" \
     -H "Accept: application/vnd.github+json" \
     https://api.github.com/repos/Leossilva099/mlops_flight_project/actions/workflows/5_monitoring.yml/dispatches \
     -d '{"ref":"main"}'
   ```
3. `crontab -e`, and add this line (`\%` because a plain `%` means "new line" in a crontab):
   ```
   17 * * * * curl -s -X POST -H "Authorization: Bearer $(cat /home/admin/monitoring/secrets/github-dispatch-token)" -H "Accept: application/vnd.github+json" https://api.github.com/repos/Leossilva099/mlops_flight_project/actions/workflows/5_monitoring.yml/dispatches -d '{"ref":"main"}' -w '\%{http_code} \%{time_total}s\n' -o /dev/null >> /home/admin/monitoring/dispatch.log 2>&1
   ```
   Every hour adds one line to `~/monitoring/dispatch.log`: `204` is a success, `401` means the
   token expired (create a new one and repeat step 1).

Runs started this way show as "Manually run" by the token's owner on GitHub.

## One-time setup in Grafana Cloud

Dashboards → New → Import → upload `grafana-dashboard.json` → pick the Grafana Cloud
Prometheus data source (`grafanacloud-<stack>-prom`) → Import.

## Metrics

All series start with `flight_monitor_` and are produced by
`src/monitoring/monitor.py report --metrics-out`: macro-F1 (the main metric, with always-on_time's
macro-F1 as the floor) and accuracy (the leaderboard's metric) per flight date and for the latest
labelled date; predicted and real delay share; PSI per input; macro-F1 and accuracy per model
version; the 10 weakest airlines and origin airports; and one series per raised alarm.

## Alarms

Three, each opened as one GitHub issue (title: alarm type and flight date), never twice:

| Alarm | Fires when |
|---|---|
| performance | macro-F1 below always-on_time's, or more than 0.05 below its median over the previous days, on 2 fully labelled days in a row |
| input drift | an input's PSI is above 0.25 on a finished day |
| prediction mix | the share predicted as delayed moves more than 0.10 away from its median over the previous days |

Airlines and airports are shown on the dashboard only, without alarms.
