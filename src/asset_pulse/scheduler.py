from apscheduler.schedulers.background import BackgroundScheduler

from asset_pulse.forecast import refresh_forecast


scheduler = BackgroundScheduler(
    timezone="UTC",
)

scheduler.add_job(
    refresh_forecast,
    trigger="cron",
    day_of_week="mon-fri",
    hour=22,
    minute=0,
    id="daily_gold_forecast",
    replace_existing=True,
    max_instances=1,
    coalesce=True,
    misfire_grace_time=3600,
)