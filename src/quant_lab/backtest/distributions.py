"""Cash distributions and bonus shares for daily, long-only backtests."""

from decimal import ROUND_HALF_UP, Decimal

import pandas as pd


class DistributionBook:
    """Events use the prior session's closing position. Pay dates settle at close."""

    def __init__(self, events, sessions):
        prior = dict(zip(sessions[1:], sessions[:-1]))
        self.events = {}
        self.locked = {}
        self.due = {}
        self.receivable = 0.0
        self.log = []
        for e in events.itertuples(index=False):
            if e.ex_date not in prior:
                continue
            if e.record_date != prior[e.ex_date]:
                raise ValueError(f"Record date mismatch: {e}")
            if not (0 <= e.dividend < float("inf") and 0 <= e.bonus < float("inf")):
                raise ValueError(f"Invalid payment: {e}")
            for value, date in [(e.dividend, e.pay_date), (e.bonus, e.list_date)]:
                if value and (
                    pd.isna(date)
                    or date < e.ex_date
                    or (date <= sessions[-1] and date not in sessions)
                ):
                    raise ValueError(f"Missing settlement: {e}")
            day = self.events.setdefault(e.ex_date, {})
            if e.symbol in day:
                raise ValueError(f"Duplicate entitlement: {e}")
            day[e.symbol] = e

    def open(self, date, shares):
        self.locked = {s: item for s, item in self.locked.items() if item[0] > date}
        for symbol, event in self.events.get(date, {}).items():
            n = shares.get(symbol, 0)
            if not n:
                continue
            cash = float(
                (Decimal(str(event.dividend)) * n).quantize(
                    Decimal("0.01"), rounding=ROUND_HALF_UP
                )
            )
            bonus = int(
                (Decimal(str(event.bonus)) * n).to_integral_value(
                    rounding=ROUND_HALF_UP
                )
            )
            if cash:
                self.receivable += cash
                self.due[event.pay_date] = self.due.get(event.pay_date, 0.0) + cash
            if bonus:
                shares[symbol] += bonus
                if event.list_date > date:
                    if symbol in self.locked:
                        raise ValueError("Overlapping bonus lockups")
                    self.locked[symbol] = (event.list_date, bonus)
            self.log.append(
                {
                    "symbol": symbol,
                    "record_date": event.record_date,
                    "ex_date": date,
                    "pay_date": event.pay_date,
                    "list_date": event.list_date,
                    "prior_shares": n,
                    "cash_delta": cash,
                    "share_delta": bonus,
                }
            )

    def close(self, date):
        paid = self.due.pop(date, 0.0)
        self.receivable -= paid
        return paid
