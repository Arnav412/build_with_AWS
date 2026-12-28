"""Trading bot CLI: print today's signals and portfolios. It places no orders."""
import argparse

from lambda_fn.handler import format_message, recommend, score_stocks
from lambda_fn.portfolio import PROFILES


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--risk", choices=list(PROFILES), help="only show this profile")
    args = parser.parse_args()

    print(f"{'Ticker':<7}{'Signal':<7}{'P(Buy)':>7}{'P(Hold)':>8}{'P(Sell)':>8}{'Close':>10}")
    for s in sorted(score_stocks(), key=lambda s: -s["p_buy"]):
        print(f"{s['ticker']:<7}{s['signal']:<7}{s['p_buy']:>7.2f}{s['p_hold']:>8.2f}"
              f"{s['p_sell']:>8.2f}{s['close']:>10.2f}")
    for profile in [args.risk] if args.risk else PROFILES:
        print("\n" + format_message(recommend(profile)))


if __name__ == "__main__":
    main()
