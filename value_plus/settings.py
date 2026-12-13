from dataclasses import dataclass

@dataclass(frozen=True)
class Settings:
    start: int = 20160101
    end: int = 20251231
    n: int = 30
    fee: float = .001
    pe_window: int = 250
    pe_min: int = 125
    momentum_window: int = 252
    momentum_skip: int = 21
    momentum_keep: float = .8
    momentum_min: float = .6
    min_list_days: int = 60
    min_domain: int = 30
    ridge: float = 30.0
    min_sample: int = 150
    validation: int = 20200101
    review: int = 20230101
    publication: int = 20231121
    avp_kappa: float = 50.
    avp_lookback: int = 52
    avp_redundancy: float = .15
    avp_smoothing: float = .20
    avp_trap: float = .15
    avp_stock_cap: float = .05
    avp_industry_cap: float = .20
    avp_vol_power: float = .5
