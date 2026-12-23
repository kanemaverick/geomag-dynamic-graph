"""Synthetic boundary fixtures, solely to verify arithmetic and indexing."""
import numpy as np
from protocol import (BLIND,GRID,SEEDS,MODELS,evaluate_alerts,classify,crossed,centered_moments,stamps)
from score import bootstrap,draws


def main():
    assert len(GRID)==17544 and len(SEEDS)==3 and len(MODELS)==8
    assert stamps(59)=="2023-01-03T11:00Z" and stamps(len(GRID)-4,4)=="2025-01-01T00:00Z"
    ix=np.arange(59,100)
    for threshold in (-50.,-100.):
        target=threshold
        x=np.zeros(103)
        x[[0,65,89,102]]=threshold
        events,ready,left=classify(target,x,np.zeros(24),ix)
        np.testing.assert_array_equal(events,[0,65])
        np.testing.assert_array_equal(left,[0])
        assert ready[0] and (ready.all() if BLIND else set(ix[ready])==set(range(59,66)))
        previous=np.zeros(24)
        previous[23]=threshold
        np.testing.assert_array_equal(classify(target,x,previous,ix)[0],[65])
        forecasts=np.full((len(ix),3),threshold)
        yes=crossed(target,forecasts)
        assert yes.all()
        if BLIND:
            yes[1:3]=False
        row,ledger=evaluate_alerts(threshold,ix,ready,yes,events,"example","fixed")
        assert row["alerts"]==(2 if BLIND else 3) and row["hits"]==1
        assert row["false_alarms"]==(1 if BLIND else 2)
        assert row["mean_lead_end_h"]==3 and row["mean_lead_start_h"]==2
        assert row["events_unforecastable"]==1 and row["pod_all"]==0.5 and row["pod_eligible"]==1
        assert row["late_false_alarms"]==(0 if BLIND else 1)
        row,_=evaluate_alerts(threshold,ix,ready,np.zeros_like(yes),np.empty(0,int),"example","fixed")
        assert row["csi_all"]==row["far"]==row["pod_eligible"]=="NA"
    err=np.arange(15).reshape(5,1,1,3)
    ix=np.array([59,60,167,170,340])
    r,n=bootstrap(err,ix,np.array([[1.,1.,1.],[2.,0.,1.]]))
    np.testing.assert_array_equal(n,[3,1,1])
    for i,positions in enumerate([np.arange(5),[0,1,2,0,1,2,4]]):
        h=np.sqrt(np.mean(err[positions]**2,axis=0))
        np.testing.assert_allclose(r[i,:,:,:3],h)
        np.testing.assert_allclose(r[i,:,:,3],h.mean(-1))
    obs=np.arange(27).reshape(9,3)
    forecast=obs[::-1]+np.sin(obs)
    yy,ye,stored_ee,direct,_,_=centered_moments(obs,forecast)
    ee=(forecast-obs).var(0)*len(obs)
    np.testing.assert_allclose(ee,stored_ee)
    np.testing.assert_allclose((yy+ye)/np.sqrt(yy*(yy+ee+2*ye)),direct)
    print("Boundary tests passed")


if __name__=="__main__":
    main()
