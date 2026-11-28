# Evidently drift monitor. Build from the repo root:
#   docker build -f drift_monitor/Dockerfile -t drift-monitor .
FROM python:3.11-slim

WORKDIR /app

COPY drift_monitor/requirements.txt drift_monitor/requirements.txt
RUN pip install --no-cache-dir -r drift_monitor/requirements.txt

COPY drift_monitor/ drift_monitor/
COPY tests/data/hotel_bookings_sample.csv data/hotel_bookings_sample.csv

ENV REFERENCE_PATH=data/hotel_bookings_sample.csv \
    REPORT_DIR=/app/reports

# Runs a check every 60 seconds. Override with e.g. `--once` to run a single check.
ENTRYPOINT ["python", "-m", "drift_monitor.monitor"]
CMD ["--interval", "60"]
