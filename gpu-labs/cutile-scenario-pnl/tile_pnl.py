"""Each output tile contains scenario-by-portfolio P&L in dollars."""
import cuda.tile as ct


@ct.kernel
def scenario_pnl(shocks, exposures, pnl):
    scenario_block = ct.bid(0)
    portfolio_block = ct.bid(1)
    acc = ct.full((32, 64), 0, dtype=ct.float32)
    for k in range(ct.cdiv(shocks.shape[1], 32)):
        shock_tile = ct.load(shocks, (scenario_block, k), (32, 32),
                             padding_mode=ct.PaddingMode.ZERO)
        exposure_tile = ct.load(exposures, (k, portfolio_block), (32, 64),
                                padding_mode=ct.PaddingMode.ZERO)
        acc = ct.mma(shock_tile, exposure_tile, acc)
    ct.store(pnl, (scenario_block, portfolio_block), acc)
