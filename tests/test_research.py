import unittest
import numpy as np
import pandas as pd

from value_plus.backtest import rebalance, simulate
from value_plus.adaptive_valuation import shrink_domains
from value_plus.avp import circular_interval
from value_plus.dynamic_weights import weights_from_history
from value_plus.financial import single_quarter, valid_growth, normalize, financial_features
from value_plus.market import amplitude_momentum
from value_plus.pipeline import validation_choice
from value_plus.portfolio_opt import capped_weights, risk_rebalance
from value_plus.research import adaptive
from value_plus.settings import Settings
from value_plus.valuation import pools


class FinancialTests(unittest.TestCase):
    def test_financial_revision_and_latest_actual_announcement(self):
        sample=pd.DataFrame({"ts_code":["A"]*3,"end_date":[20230630]*3,"report_type":[1,1,2],
                             "ann_date":[20230720,20230801,20230715],
                             "f_ann_date":[20230728,20230801,20230715],"profit":[22,34,5]})
        normal=normalize(sample,["profit"])
        self.assertEqual(normal.profit.iloc[0],22)
        self.assertEqual(normal.seen.iloc[0],20230728)

    def test_quarter_gap_does_not_shift_by_rows(self):
        idx=pd.MultiIndex.from_tuples([("A",8092),("A",8093),("A",8095)])
        x=pd.DataFrame({"profit":[10.,24.,100.],"seen":[20230430.,20230731.,20240430.]},index=idx)
        got=single_quarter(x)
        self.assertEqual(got.profit.iloc[0],10)
        self.assertEqual(got.profit.iloc[1],14)
        self.assertTrue(np.isnan(got.profit.iloc[2]))

    def test_previous_cumulative_is_required_and_dates_propagate(self):
        idx=pd.MultiIndex.from_tuples([("A",8092),("A",8093)])
        x=pd.DataFrame({"profit":[10.,25.],"seen":[20230801.,20230730.]},index=idx)
        got=single_quarter(x)
        self.assertEqual(got.profit.iloc[1],15)
        self.assertEqual(got.seen.iloc[1],20230801)

    def test_signed_growth_negative_base(self):
        new=np.array([100.,-200.,-50.,3.])
        old=np.array([-100.,-100.,-100.,0.])
        np.testing.assert_allclose(valid_growth(new,old,True),[2,-1,.5,np.nan],equal_nan=True)

    def test_ttm_requires_all_calendar_quarters(self):
        q=[8088,8089,8090,8091,8092,8093,8095]
        idx=pd.MultiIndex.from_tuples([("A",k) for k in q])
        inc=pd.DataFrame({"profit":[10,20,30,40,20,40,80],"seen":np.arange(7)+20220101},index=idx)
        bs=pd.DataFrame({"assets":100.,"equity":50.,"seen":np.arange(7)+20220101},index=idx)
        val=financial_features(inc,bs)
        self.assertTrue(np.isnan(val["ttm_current"][0][-1]))
        self.assertTrue(np.isnan(val["ttm_yoy"][0][-1]))


class StrategyTests(unittest.TestCase):
    def test_shrinkage_uses_group_size_and_keeps_small_groups_pooled(self):
        n=40
        roe=np.linspace(-2,2,n+2)
        base=np.ones(len(roe))
        independent=np.zeros(len(roe))
        categories=pd.Series(["big"]*n+["small"]*2)
        blend,_,weight,count=shrink_domains(3*roe,roe,categories,base,independent,30,50)
        np.testing.assert_allclose(weight[:n],40/90)
        np.testing.assert_allclose(blend[:n],50/90)
        np.testing.assert_allclose(blend[n:],1)
        np.testing.assert_allclose(count[n:],2)

    def test_dynamic_weight_prohibits_same_day_label_and_respects_box(self):
        history=[(i,np.array([.08,-.04,.01,.02]) + (i%3-1)*.01,np.eye(4)) for i in range(30)]
        known,_=weights_from_history(history,26,list(range(4)),26,np.full(4,.25),.15,.2)
        revised=history.copy()
        revised[26]=(26,np.ones(4)*100,np.eye(4))
        same,_=weights_from_history(revised,26,list(range(4)),26,np.full(4,.25),.15,.2)
        np.testing.assert_allclose(known,same)
        self.assertAlmostEqual(known.sum(),1)
        self.assertTrue(np.all((known>=.05-1e-8)&(known<=.5+1e-8)))

    def test_capped_allocation_leaves_cash_when_sector_binds(self):
        w=capped_weights(np.array([1.,2.,1.]),np.array([.1,.1,.1]),np.array(["X","X","Y"]),
                         {"X":.15,"Y":.15},1)
        self.assertTrue((w<=.1+1e-9).all())
        self.assertAlmostEqual(w[:2].sum(),.15)
        self.assertAlmostEqual(w.sum(),.25)

    def test_locked_sector_cannot_receive_new_risk_cap_allocation(self):
        attrs=pd.DataFrame({"industry":["X","X","Y"],"vol60":[.015,.02,.03]})
        target=risk_rebalance({0:.21},[0,1,2],np.ones(3,dtype=bool),np.array([False,True,True]),
                              30,attrs,{0:"X"},(.05,.20,.5))
        self.assertEqual(target[0],.21)
        self.assertNotIn(1,target)
        self.assertLessEqual(target[2],.05)

    def test_bootstrap_is_reproducible_and_annualized(self):
        np.testing.assert_allclose(circular_interval(np.full(52,.001)),[.052,.052])

    def test_static_selection_reads_model_index_and_applies_risk_gates(self):
        rows=pd.DataFrame(
            [("common_M0",.20,1.,-.20),("common_R0",.24,1.1,-.21),("common_R6",.29,1.2,-.24),
             ("common_R3",.38,1.3,-.31),("common_R8",.41,1.5,-.15)],
            columns=["model","cagr","sharpe","max_drawdown"]).assign(suite="common",window="validation")
        self.assertEqual(validation_choice(rows),"common_R6")
        rows=rows.loc[rows.model.isin(["common_M0","common_R3"])]
        self.assertEqual(validation_choice(rows),"common_R0")

    def test_low_pool_is_top_signed_half_and_no_missing_quadrants(self):
        x=pd.DataFrame({"F5":[-3.,-1.,2.,7.],"roe_yoy":[0.,1.,2.,np.nan],"dv_ttm":[1.,1.,0.,1.]})
        low,quad=pools(x)
        self.assertEqual(low.tolist(),[False,False,True,True])
        self.assertEqual(quad.iloc[2],1)
        self.assertTrue(pd.isna(quad.iloc[3]))

    def test_momentum_counts_calendar_slots_and_cuts_high_amplitude(self):
        cfg=Settings(momentum_window=4,momentum_keep=.75,momentum_min=.75)
        ret=np.array([.01,.02,.50,.03,.10])
        amp=np.array([.03,.02,.99,.04,.09])
        values=amplitude_momentum(ret,amp,np.array([-1,0,1]),cfg)
        self.assertTrue(np.isnan(values[0]))
        self.assertAlmostEqual(values[1],1.01*1.02*1.03-1,places=6)

    def test_blocked_positions_and_cash(self):
        target,turnover=rebalance({0:.5,1:.5},[2,3],np.array([True,True,True,False]),
                                  np.array([False,True,True,True]),2)
        self.assertEqual(target,{0:.5,2:.5})
        self.assertAlmostEqual(turnover,.5)

    def test_blocked_buy_can_leave_an_existing_position(self):
        target,turnover=rebalance({0:.4,1:.6},[0,1],np.array([False,True]),
                                  np.array([True,True]),2)
        self.assertEqual(target,{0:.4,1:.5})
        self.assertAlmostEqual(turnover,.1)

    def test_lower_frequency_records_every_week(self):
        marks=np.array([[10,10],[11,10],[12.1,10],[12.1,11.]])
        tradable=np.ones(marks.shape,dtype=bool)
        runs=simulate([np.array([0]),np.array([1]),np.array([1])],
                      [1,2,3,4],[2,3,4,5],marks,tradable,tradable,1,0,gap=2)
        np.testing.assert_allclose(runs.net,[.1,.1,.1])
        self.assertEqual(runs.index.tolist(),[3,4,5])

    def test_delay_reuses_previous_signal_only(self):
        marks=np.array([[10,10],[11,10],[12.1,10],[12.1,11.]])
        tradable=np.ones(marks.shape,dtype=bool)
        runs=simulate([np.array([0]),np.array([1]),np.array([0])],
                      [1,2,3,4],[2,3,4,5],marks,tradable,tradable,1,0,lag=1)
        np.testing.assert_allclose(runs.net,[.1,.1])
        self.assertEqual(runs.index.tolist(),[4,5])

    def test_missing_shock_is_not_charged_twice_for_one_suspension(self):
        marks=np.full((4,1),10.)
        tradable=np.array([[True],[False],[False],[True]])
        runs=simulate([np.array([0])]*3,[1,2,3,4],[2,3,4,5],marks,tradable,tradable,1,0,
                      missing_shock=-.30)
        np.testing.assert_allclose(runs.net,[-.30,0,0])

    def test_weights_ignore_unrealized_week(self):
        past=[{"return_date":i,"profit_signed":(i%3-1)/1000,"momentum":.01+(i%3)/1000}
              for i in range(52)]
        future=past+[{"return_date":52,"profit_signed":100.,"momentum":-100.}]
        pd.testing.assert_series_equal(adaptive(past,52),adaptive(future,52))


if __name__=="__main__":
    unittest.main()
