from apscheduler.schedulers.background import BackgroundScheduler

from asset_pulse.data_fetcher import update_gold_data

scheduler = BackgroundScheduler(
    timezone="UTC",
)

scheduler.add_job(
    update_gold_data,
    trigger="cron",
    day_of_week="mon-fri",
    hour=22,
    minute=0,
    id="daily_gold_update",
    replace_existing=True,
)