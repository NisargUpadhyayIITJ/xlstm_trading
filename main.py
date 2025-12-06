from data_prep import DEFAULT_SAMPLE_INTERVAL
from optim_eval import backtest_and_evaluate, evaluate_strategy  
from logging_utils import setup_logging
from train import train_model

logger = setup_logging()


def run_pipeline():
    logger.info("Launching training and evaluation pipeline")
    interval = DEFAULT_SAMPLE_INTERVAL
    model, features = train_model(
        '/data/quant14/EBX',
        '/data/quant14/EBY',
        sample_interval=interval,
    )  # EBX train, EBY fine-tune

    comp, paper, trades = backtest_and_evaluate(
        model,
        '/data/quant14/EBX',
        features,
        evaluate_strategy_func=evaluate_strategy,
        sample_interval=interval,
    )

    logger.info(f"Competition Metrics: {comp}")
    logger.info(f"Paper Metrics: {paper}")
    trades_path = f"trades_{interval}.csv"
    trades.to_csv(trades_path, index=False)
    logger.success(f"Saved trades to {trades_path}")


if __name__ == "__main__":
    run_pipeline()
