'''Analytic probability check independent of the model CDF implementation.'''
import math
import hashlib
from unittest import TestCase
import numpy as np
from conditional_alert.inputs import ARMS, Visible, Invalid
from conditional_alert.predict import predict, MASS
from conditional_alert import features as st
from conditional_alert import policy as pol


def require(flag, label):
    if not flag:
        raise AssertionError(label)


def reference():
    arms={'W/W':('W','W'),'00':('M','M'),'10':('S','M'),'01':('M','S'),'11':('S','S')}
    require(ARMS==arms,'arms')
    rng=np.random.default_rng(9981)
    n=21
    m=np.linspace(-1.,1.,n)
    station=rng.uniform(-1.6,1.6,n)
    d=np.full(n,-40.)
    x=st.assemble(np.zeros((n,29)),np.column_stack((m,np.zeros((n,5)))),
                  np.column_stack((station,np.zeros((n,13)))))
    v=Visible(x,d,np.zeros((n,3)))
    altered=x.copy()
    altered[:,25]*=-1.
    v2=Visible(altered,d,np.zeros((n,3)))
    modified_m=x.copy()
    modified_m[:,43]*=-1.
    vm=Visible(modified_m,d,np.zeros((n,3)))
    a=np.zeros(54)
    a[0],a[1+25],a[1+43],a[50]=-1.,.4,-.2,math.log(math.expm1(.45))
    b=np.zeros(21)
    b[0],b[5+8],b[5+5]=-1.,.9,.25
    def coeff(view):
        return dict(view=view,student=dict(name='student',status='ok',params=a.tolist()),
                    hazard=dict(name='hazard',status='ok',params=b.tolist(),center=[0.,0.],scale=[1.,1.]))
    def dist(view1,view2,frame,points=32):
        return predict(coeff(view1),coeff(view2),frame,points=points)
    def matrix(q):
        return np.column_stack([q[k] for k in MASS])
    errors=[]
    checkrows={}
    for arm,(first,second) in arms.items():
        loc=-50.+4.*station*(first=='S')-2.*m*(first!='W')
        # Integrate t5 pdf via x=sqrt(5)*tan(theta). No special-function cdf in the reference.
        theta=np.arctan(((-50.-loc)/5.)/math.sqrt(5.))
        prob=.5+(theta+(2./3.)*np.sin(2*theta)+np.sin(4*theta)/12.)/np.pi
        h=1./(1.+np.exp(1.-.9*station*(second=='S')-.25*m*(second!='W')))
        target=np.column_stack([prob]+[(1.-prob)*(1.-h)**j*h for j in range(5)]+[(1.-prob)*(1.-h)**5])
        for points in (1,32,64):
            q=dist(first,second,v,points)
            err=np.max(abs(matrix(q)-target))
            errors.append(float(err))
            require(err<1e-12 and np.allclose(q['scale'],5.,atol=1e-13,rtol=0),arm+' analytic')
        q=dist(first,second,v)
        z=dist(first,second,v2)
        delta_r=max(abs(q['R']-z['R']))
        delta_h=max(abs(q['p0']/(1.-q['R'])-z['p0']/(1.-z['R'])))
        require((delta_r>1e-8)==(first=='S') and (delta_h>1e-8)==(second=='S'),arm+' stage leak')
        delta_m=np.max(abs(matrix(q)-matrix(dist(first,second,vm))))
        require((delta_m>1e-8)==(arm!='W/W'),arm+' coverage leak')
        checkrows[arm]=dict(station_changes_R=bool(delta_r>1e-8),
                            station_changes_conditional_h0=bool(delta_h>1e-8),
                            coverage_changes_output=bool(delta_m>1e-8))
    # A future-stage negative control must preserve W and M and cannot alter R.
    neg=predict(coeff('S'),coeff('S'),v,risk_visible=v2)
    require(np.array_equal(neg['R'],q['R']) and np.max(np.abs(neg['E']-q['E']))>1e-4,'S/N')
    try:
        predict(coeff('S'),coeff('S'),v,risk_visible=vm)
    except Invalid:
        pass
    else:
        raise ValueError('control allowed to change M')
    # Check that the policy consumes unconditioned mass, not the conditional h.
    clock=pol.Clock(2013,n+63,np.ones(n,bool),synthetic=True)
    source=pol.Source(2013,'forward',2012,*[hashlib.sha256(bytes([i])).hexdigest() for i in range(4)])
    f=pol.Forecast(clock,source,matrix(q),np.column_stack((d,np.zeros((n,3)))))
    exact_E=target[:,2]+target[:,3]
    exact_U=exact_E+.75*(target[:,1]+exact_E)-.5
    require(np.max(abs(f.E-exact_E))<1e-12 and np.max(abs(f.U-exact_U))<1e-12,'policy E/U')
    require(np.array_equal(f.features()[:,:6],matrix(q)[:,:6]),'policy mass order')
    return len(errors), max(errors), checkrows


class AnalyticTest(TestCase):
    def test_closed_form_and_stage_isolation(self):
        count, err, checks=reference()
        self.assertEqual(count, 15)
        self.assertLess(err, 1e-12)
        self.assertEqual(len(checks), 5)


if __name__ == '__main__':
    count, err, checks=reference()
    print(f'{count} combinations, maximum absolute probability error {err:.4g}')
    for arm, flags in checks.items():
        print(arm, flags)
