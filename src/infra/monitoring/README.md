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

## One-time setup in Grafana Cloud

Dashboards → New → Import → upload `grafana-dashboard.json` → pick the Grafana Cloud
Prometheus data source (`grafanacloud-<stack>-prom`) → Import.

## Metrics

All series start with `flight_monitor_` and are produced by
`src/monitoring/monitor.py report --metrics-out`: accuracy and always-on_time per flight date
and for the latest labelled date, predicted and real delay share, PSI per input, accuracy per
model version, the 10 weakest airlines and origin airports, and one series per raised alarm.
